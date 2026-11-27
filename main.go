package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

type Proxy struct {
	mu           sync.RWMutex
	cfg          Config
	envPath      string
	envModTime   time.Time
	keytermsMu   sync.Mutex
	lastKeyterms string
	client       *http.Client
	toWAV        func(ctx context.Context, ffmpegPath string, audioBytes []byte, inputFormat string) ([]byte, error)
}

type transcriptionRequest struct {
	model          string
	audioBytes     []byte
	filename       string
	contentType    string
	keyterms       []string
	responseFormat string
	temperature    string
}

type transcriptionResult struct {
	text         string
	languageCode string
	words        any
}

func newProxy(cfg Config, transport http.RoundTripper) *Proxy {
	client := &http.Client{
		Timeout:   defaultUpstreamTimeout,
		Transport: transport,
		// Fixed upstream STT endpoints never legitimately redirect; refusing redirects
		// prevents leaking xi-api-key / Authorization or audio payloads to another host.
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return errors.New("upstream redirect refused")
		},
	}
	return &Proxy{cfg: cfg, client: client, toWAV: transcodeToWAV}
}

func newProxyWithEnvFile(envPath string, transport http.RoundTripper) *Proxy {
	p := newProxy(loadConfigWithDotEnv(envPath), transport)
	p.envPath = envPath
	if envPath != "" {
		if info, err := os.Stat(envPath); err == nil {
			p.envModTime = info.ModTime()
		}
	}
	return p
}

func (p *Proxy) currentConfig() Config {
	p.mu.RLock()
	envPath := p.envPath
	lastMod := p.envModTime
	cfg := p.cfg
	p.mu.RUnlock()

	if envPath == "" {
		return cfg
	}
	info, err := os.Stat(envPath)
	if err != nil || info.ModTime().Equal(lastMod) {
		return cfg
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if info, err := os.Stat(envPath); err == nil && !info.ModTime().Equal(p.envModTime) {
		p.cfg = loadConfigWithDotEnv(envPath)
		p.envModTime = info.ModTime()
		log.Printf("Reloaded config from %s", envPath)
	}
	return p.cfg
}

func (p *Proxy) logKeytermsIfChanged(keyterms []string) {
	sig := strings.Join(keyterms, "\x00")
	p.keytermsMu.Lock()
	if sig == p.lastKeyterms {
		p.keytermsMu.Unlock()
		return
	}
	p.lastKeyterms = sig
	p.keytermsMu.Unlock()

	log.Printf("Keyterms updated (%d): [%s]", len(keyterms), strings.Join(keyterms, ", "))
}

func (p *Proxy) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", p.handleHealth)
	mux.HandleFunc("GET /models", p.handleModels)
	mux.HandleFunc("GET /v1/models", p.handleModels)
	mux.HandleFunc("POST /audio/transcriptions", p.handleTranscribe)
	mux.HandleFunc("POST /v1/audio/transcriptions", p.handleTranscribe)
	return mux
}

func (p *Proxy) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (p *Proxy) handleModels(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]string{
			{"id": "scribe_v3", "object": "model", "owned_by": "elevenlabs"},
			{"id": "scribe_v2", "object": "model", "owned_by": "elevenlabs"},
			{"id": "mai", "object": "model", "owned_by": "openrouter"},
			{"id": "microsoft/mai-transcribe-2", "object": "model", "owned_by": "openrouter"},
		},
	})
}

func (p *Proxy) handleTranscribe(w http.ResponseWriter, r *http.Request) {
	if err := r.ParseMultipartForm(defaultMaxUploadMemory); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, fmt.Sprintf("Invalid multipart form: %v", err))
		return
	}
	if r.MultipartForm != nil {
		defer r.MultipartForm.RemoveAll()
	}

	// OpenWhispr probes custom endpoints by sending POST with only `model` and no `file`,
	// expecting HTTP 400 or 422 to confirm the address accepts transcription requests.
	file, fileHeader, err := r.FormFile("file")
	if err != nil {
		if errors.Is(err, http.ErrMissingFile) {
			writeOpenAIError(w, http.StatusBadRequest, "Missing required audio file.")
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, fmt.Sprintf("Failed to read audio file: %v", err))
		return
	}
	defer file.Close()

	audioBytes, err := io.ReadAll(file)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, fmt.Sprintf("Failed to read audio bytes: %v", err))
		return
	}

	cfg := p.currentConfig()

	rawModel := strings.TrimSpace(r.FormValue("model"))
	if rawModel == "" {
		rawModel = cfg.ElevenLabsDefaultModel
	}
	model := resolveModelAlias(rawModel)

	reqKey := extractBearerOrHeaderKey(r)
	provider := selectProvider(model)
	apiKey := resolveAPIKey(provider, reqKey, cfg)
	if apiKey == "" {
		writeOpenAIError(w, http.StatusUnauthorized, fmt.Sprintf("Missing API key for provider %s.", provider))
		return
	}

	filename := fileHeader.Filename
	if filename == "" {
		filename = "audio.webm"
	}
	contentType := fileHeader.Header.Get("Content-Type")
	if contentType == "" {
		contentType = "audio/webm"
	}

	var extraKeywords []string
	if r.MultipartForm != nil {
		extraKeywords = r.MultipartForm.Value["keywords[]"]
	}
	maxTerms := cfg.ElevenLabsMaxKeyterms
	if provider == "openrouter" && !strings.HasPrefix(strings.ToLower(model), "elevenlabs/") {
		maxTerms = defaultOpenRouterMaxTerms
	}
	keyterms := parsePromptToKeyterms(r.FormValue("prompt"), extraKeywords, maxTerms)

	responseFormat := strings.TrimSpace(r.FormValue("response_format"))
	if responseFormat == "" {
		responseFormat = "json"
	}

	req := transcriptionRequest{
		model:          model,
		audioBytes:     audioBytes,
		filename:       filename,
		contentType:    contentType,
		keyterms:       keyterms,
		responseFormat: responseFormat,
		temperature:    strings.TrimSpace(r.FormValue("temperature")),
	}

	log.Printf(
		"POST %s | provider=%s | model=%s | audio=%d bytes (%s) | keyterms=%d",
		r.URL.Path, provider, model, len(audioBytes), contentType, len(keyterms),
	)
	p.logKeytermsIfChanged(keyterms)

	started := time.Now()
	var (
		res         transcriptionResult
		upstreamSC  int
		upstreamErr string
	)
	if provider == "openrouter" {
		res, upstreamSC, upstreamErr, err = p.forwardOpenRouter(r, cfg, apiKey, req)
	} else {
		res, upstreamSC, upstreamErr, err = p.forwardElevenLabs(r, cfg, apiKey, req)
	}

	elapsedMs := time.Since(started).Milliseconds()
	if err != nil {
		log.Printf("ERROR upstream (%s) after %dms: %v", provider, elapsedMs, err)
		writeOpenAIError(w, http.StatusBadGateway, fmt.Sprintf("Upstream %s error: %v", provider, err))
		return
	}
	if upstreamSC != http.StatusOK {
		snippet := upstreamErr
		if len(snippet) > 500 {
			snippet = snippet[:500]
		}
		log.Printf("WARN upstream (%s) HTTP %d in %dms: %s", provider, upstreamSC, elapsedMs, snippet)
		writeOpenAIError(w, upstreamSC, upstreamErr)
		return
	}

	log.Printf(
		"OK 200 (%s) in %dms | detected_lang=%s | text_len=%d",
		provider, elapsedMs, res.languageCode, utf8.RuneCountInString(res.text),
	)

	writeTranscriptionResponse(w, responseFormat, res)
}

func (p *Proxy) doUpstreamJSON(upReq *http.Request) (transcriptionResult, int, string, error) {
	resp, err := p.client.Do(upReq)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	if resp.StatusCode != http.StatusOK {
		return transcriptionResult{}, resp.StatusCode, string(respBytes), nil
	}

	var parsed struct {
		Text         string `json:"text"`
		LanguageCode string `json:"language_code"`
		Language     string `json:"language"`
		Words        any    `json:"words"`
	}
	if err := json.Unmarshal(respBytes, &parsed); err != nil {
		return transcriptionResult{}, 0, "", fmt.Errorf("decode upstream JSON: %w", err)
	}
	lang := parsed.LanguageCode
	if lang == "" {
		lang = parsed.Language
	}
	return transcriptionResult{
		text:         parsed.Text,
		languageCode: lang,
		words:        parsed.Words,
	}, http.StatusOK, "", nil
}

func extractBearerOrHeaderKey(r *http.Request) string {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if auth != "" {
		if len(auth) >= 7 && strings.EqualFold(auth[:7], "bearer ") {
			if token := strings.TrimSpace(auth[7:]); token != "" {
				return token
			}
		} else {
			return auth
		}
	}
	return strings.TrimSpace(r.Header.Get("xi-api-key"))
}

func selectProvider(model string) string {
	if strings.Contains(model, "/") {
		return "openrouter"
	}
	return "elevenlabs"
}

func resolveAPIKey(provider, reqKey string, cfg Config) string {
	switch provider {
	case "openrouter":
		if cfg.OpenRouterAPIKey != "" {
			return cfg.OpenRouterAPIKey
		}
		return reqKey
	default: // elevenlabs
		if cfg.ElevenLabsAPIKey != "" {
			return cfg.ElevenLabsAPIKey
		}
		return reqKey
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeOpenAIError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{"message": msg},
	})
}

func writeTranscriptionResponse(w http.ResponseWriter, responseFormat string, res transcriptionResult) {
	switch responseFormat {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, res.text)
	case "verbose_json":
		writeJSON(w, http.StatusOK, map[string]any{
			"text":     res.text,
			"language": res.languageCode,
			"words":    res.words,
		})
	default:
		writeJSON(w, http.StatusOK, map[string]string{"text": res.text})
	}
}

func boolStr(v bool) string {
	if v {
		return "true"
	}
	return "false"
}

func escapeQuotes(s string) string {
	return strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(s)
}

func main() {
	envPath := findEnvFile()
	proxy := newProxyWithEnvFile(envPath, nil)
	cfg := proxy.currentConfig()

	log.Printf(
		"openwhispr-stt-proxy listening on http://%s (env=%q, elevenlabs_key=%v, openrouter_key=%v, numbers_format=%s, no_verbatim=%v, tag_audio_events=%v, max_keyterms=%d, mai_style=%s)",
		cfg.ListenAddr,
		envPath,
		cfg.ElevenLabsAPIKey != "",
		cfg.OpenRouterAPIKey != "",
		cfg.ElevenLabsNumbersFormat,
		cfg.ElevenLabsNoVerbatim,
		cfg.ElevenLabsTagAudioEvents,
		cfg.ElevenLabsMaxKeyterms,
		cfg.MAITranscribeStyle,
	)

	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           proxy.routes(),
		ReadHeaderTimeout: 15 * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("server error: %v", err)
	}
}
