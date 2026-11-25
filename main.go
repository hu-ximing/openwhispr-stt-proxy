package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	defaultListenAddr       = "127.0.0.1:8765"
	defaultElevenLabsURL    = "https://api.elevenlabs.io/v1/speech-to-text"
	defaultElevenLabsModel  = "scribe_v3"
	defaultOpenRouterURL    = "https://openrouter.ai/api/v1/audio/transcriptions"
	defaultMaxUploadMemory  = 64 << 20 // 64 MiB
	maxKeyterms             = 1000
	maxKeytermRunes         = 50
	maxKeytermWords         = 5
	defaultUpstreamTimeout  = 120 * time.Second
)

var (
	// OpenWhispr Whisper Chinese script bias prefixes (from src/utils/chineseScript.js).
	whisperBiasPrefixes = []string{
		"以下是简体中文。语言、学习、软件、网络。",
		"以下是繁體中文。語言、學習、軟體、網路。",
	}
	forbiddenKeytermCharsRe = regexp.MustCompile(`[<>{}\[\]\\]`)
	promptSplitRe           = regexp.MustCompile(`[,，\r\n]+`)
	modelAliases            = map[string]string{
		"mai": "microsoft/mai-transcribe-2",
	}
)

func resolveModelAlias(model string) string {
	trimmed := strings.TrimSpace(model)
	if target, ok := modelAliases[strings.ToLower(trimmed)]; ok {
		return target
	}
	return trimmed
}

type Config struct {
	ListenAddr               string
	ElevenLabsSTTURL         string
	ElevenLabsAPIKey         string
	ElevenLabsDefaultModel   string
	ElevenLabsNumbersFormat  string
	ElevenLabsNoVerbatim     bool
	ElevenLabsTagAudioEvents bool
	ElevenLabsLanguageCode   string
	ElevenLabsSecondaryLangs []string

	OpenRouterSTTURL   string
	OpenRouterAPIKey   string
	MAITranscribeStyle string
	FFmpegPath         string
}

func findEnvFile() string {
	if explicit := strings.TrimSpace(os.Getenv("ENV_FILE")); explicit != "" {
		return explicit
	}
	if _, err := os.Stat(".env"); err == nil {
		return ".env"
	}
	if exe, err := os.Executable(); err == nil {
		candidate := filepath.Join(filepath.Dir(exe), ".env")
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}
	return ""
}

func parseDotEnvFile(path string) (map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	values := make(map[string]string)
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") {
			line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if len(v) >= 2 && ((v[0] == '"' && v[len(v)-1] == '"') || (v[0] == '\'' && v[len(v)-1] == '\'')) {
			v = v[1 : len(v)-1]
		}
		if k != "" {
			values[k] = v
		}
	}
	return values, scanner.Err()
}

func loadConfigWithDotEnv(envPath string) Config {
	fileVals := map[string]string{}
	if envPath != "" {
		if parsed, err := parseDotEnvFile(envPath); err == nil {
			fileVals = parsed
		} else if !errors.Is(err, os.ErrNotExist) {
			log.Printf("WARN failed to read %s: %v", envPath, err)
		}
	}

	lookup := func(key string) (string, bool) {
		if val, ok := os.LookupEnv(key); ok {
			return strings.TrimSpace(val), true
		}
		if val, ok := fileVals[key]; ok {
			return strings.TrimSpace(val), true
		}
		return "", false
	}

	strOrDefault := func(key, fallback string) string {
		if val, ok := lookup(key); ok {
			return val
		}
		return fallback
	}

	boolOrDefault := func(key string, fallback bool) bool {
		val, ok := lookup(key)
		if !ok || val == "" {
			return fallback
		}
		switch strings.ToLower(val) {
		case "1", "true", "yes", "on":
			return true
		case "0", "false", "no", "off":
			return false
		default:
			return fallback
		}
	}

	var secondaryLangs []string
	if rawSec, ok := lookup("ELEVENLABS_SECONDARY_LANGUAGE_CODES"); ok {
		for _, code := range strings.Split(rawSec, ",") {
			if trimmed := strings.TrimSpace(code); trimmed != "" {
				secondaryLangs = append(secondaryLangs, trimmed)
			}
		}
	}

	return Config{
		ListenAddr:               strOrDefault("LISTEN_ADDR", defaultListenAddr),
		ElevenLabsSTTURL:         strOrDefault("ELEVENLABS_STT_URL", defaultElevenLabsURL),
		ElevenLabsAPIKey:         strOrDefault("ELEVENLABS_API_KEY", ""),
		ElevenLabsDefaultModel:   strOrDefault("ELEVENLABS_DEFAULT_MODEL", defaultElevenLabsModel),
		ElevenLabsNumbersFormat:  strOrDefault("ELEVENLABS_NUMBERS_FORMAT", "digits"),
		ElevenLabsNoVerbatim:     boolOrDefault("ELEVENLABS_NO_VERBATIM", true),
		ElevenLabsTagAudioEvents: boolOrDefault("ELEVENLABS_TAG_AUDIO_EVENTS", false),
		ElevenLabsLanguageCode:   strOrDefault("ELEVENLABS_LANGUAGE_CODE", ""),
		ElevenLabsSecondaryLangs: secondaryLangs,

		OpenRouterSTTURL:   strOrDefault("OPENROUTER_STT_URL", defaultOpenRouterURL),
		OpenRouterAPIKey:   strOrDefault("OPENROUTER_API_KEY", ""),
		MAITranscribeStyle: strOrDefault("MAI_TRANSCRIBE_STYLE", "clean"),
		FFmpegPath:         strOrDefault("FFMPEG_PATH", ""),
	}
}

func loadConfig() Config {
	return loadConfigWithDotEnv(findEnvFile())
}

// parsePromptToKeyterms converts OpenWhispr's Whisper `prompt` (plus optional `keywords[]`)
// into deduplicated, sanitized keyterms compatible with ElevenLabs Scribe v3 and Azure phraseList.
func parsePromptToKeyterms(prompt string, extraKeywords []string) []string {
	var rawTerms []string
	rawTerms = append(rawTerms, extraKeywords...)

	cleaned := strings.TrimSpace(prompt)
	for _, prefix := range whisperBiasPrefixes {
		if strings.HasPrefix(cleaned, prefix) {
			cleaned = strings.TrimSpace(strings.TrimPrefix(cleaned, prefix))
		}
	}
	if cleaned != "" {
		rawTerms = append(rawTerms, promptSplitRe.Split(cleaned, -1)...)
	}

	seen := make(map[string]struct{}, len(rawTerms))
	keyterms := make([]string, 0, len(rawTerms))
	for _, raw := range rawTerms {
		term := strings.TrimSpace(forbiddenKeytermCharsRe.ReplaceAllString(raw, ""))
		if term == "" {
			continue
		}
		if utf8.RuneCountInString(term) > maxKeytermRunes {
			continue
		}
		if len(strings.Fields(term)) > maxKeytermWords {
			continue
		}
		dedupeKey := strings.ToLower(term)
		if _, exists := seen[dedupeKey]; exists {
			continue
		}
		seen[dedupeKey] = struct{}{}
		keyterms = append(keyterms, term)
		if len(keyterms) >= maxKeyterms {
			break
		}
	}
	return keyterms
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

func selectProvider(model, reqKey string) string {
	if strings.Contains(model, "/") {
		return "openrouter"
	}
	if strings.HasPrefix(reqKey, "sk-or-") {
		return "openrouter"
	}
	return "elevenlabs"
}

func resolveAPIKey(provider, reqKey string, cfg Config) string {
	switch provider {
	case "openrouter":
		if strings.HasPrefix(reqKey, "sk-or-") {
			return reqKey
		}
		if cfg.OpenRouterAPIKey != "" {
			return cfg.OpenRouterAPIKey
		}
		return reqKey
	default: // elevenlabs
		if reqKey != "" && !strings.HasPrefix(reqKey, "sk-or-") {
			return reqKey
		}
		if cfg.ElevenLabsAPIKey != "" {
			return cfg.ElevenLabsAPIKey
		}
		return reqKey
	}
}

func detectAudioFormat(filename, contentType string) string {
	ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(filename)), ".")
	switch ext {
	case "wav", "mp3", "m4a", "webm", "ogg", "flac", "aac", "mp4":
		return ext
	}
	ct := strings.ToLower(strings.Split(contentType, ";")[0])
	switch strings.TrimSpace(ct) {
	case "audio/wav", "audio/x-wav", "audio/wave":
		return "wav"
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/mp4", "audio/m4a", "audio/x-m4a":
		return "m4a"
	case "audio/ogg", "application/ogg":
		return "ogg"
	case "audio/flac", "audio/x-flac":
		return "flac"
	case "audio/aac":
		return "aac"
	case "audio/webm", "video/webm":
		return "webm"
	default:
		return "webm"
	}
}

func resolveFFmpegPath(configured string) string {
	if configured != "" {
		return configured
	}
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		return p
	}
	// macOS launchd runs with a minimal PATH that excludes Homebrew directories.
	for _, candidate := range []string{"/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"} {
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return candidate
		}
	}
	return ""
}

func transcodeToWAV(ctx context.Context, ffmpegPath string, audioBytes []byte, inputFormat string) ([]byte, error) {
	bin := resolveFFmpegPath(ffmpegPath)
	if bin == "" {
		return nil, errors.New("ffmpeg binary not found")
	}

	tmpDir, err := os.MkdirTemp("", "openwhispr-wav-*")
	if err != nil {
		return nil, fmt.Errorf("create temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	ext := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(inputFormat)), ".")
	if ext == "" {
		ext = "bin"
	}
	inPath := filepath.Join(tmpDir, "input."+ext)
	outPath := filepath.Join(tmpDir, "output.wav")

	if err := os.WriteFile(inPath, audioBytes, 0o600); err != nil {
		return nil, fmt.Errorf("write temp input: %w", err)
	}

	cmdCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		cmdCtx,
		bin,
		"-hide_banner",
		"-loglevel", "error",
		"-y",
		"-i", inPath,
		"-ac", "1",
		"-ar", "16000",
		"-c:a", "pcm_s16le",
		"-f", "wav",
		outPath,
	)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return nil, fmt.Errorf("ffmpeg failed: %w (%s)", err, msg)
		}
		return nil, fmt.Errorf("ffmpeg failed: %w", err)
	}

	wavBytes, err := os.ReadFile(outPath)
	if err != nil {
		return nil, fmt.Errorf("read transcoded wav: %w", err)
	}
	if len(wavBytes) == 0 {
		return nil, errors.New("ffmpeg produced empty wav output")
	}
	return wavBytes, nil
}

type Proxy struct {
	mu          sync.RWMutex
	cfg         Config
	envPath     string
	envModTime  time.Time
	client      *http.Client
	toWAV       func(ctx context.Context, ffmpegPath string, audioBytes []byte, inputFormat string) ([]byte, error)
}

func newProxy(cfg Config, transport http.RoundTripper) *Proxy {
	client := &http.Client{
		Timeout:   defaultUpstreamTimeout,
		Transport: transport,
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
	if err != nil || !info.ModTime().After(lastMod) {
		return cfg
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if info, err := os.Stat(envPath); err == nil && info.ModTime().After(p.envModTime) {
		p.cfg = loadConfigWithDotEnv(envPath)
		p.envModTime = info.ModTime()
		log.Printf("Reloaded config from %s", envPath)
	}
	return p.cfg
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
	provider := selectProvider(model, reqKey)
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
	keyterms := parsePromptToKeyterms(r.FormValue("prompt"), extraKeywords)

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

	preview := strings.Join(keyterms[:min(len(keyterms), 8)], ", ")
	if len(keyterms) > 8 {
		preview += fmt.Sprintf(", ... (+%d more)", len(keyterms)-8)
	}
	log.Printf(
		"POST %s | provider=%s | model=%s | audio=%d bytes (%s) | keyterms=%d [%s]",
		r.URL.Path, provider, model, len(audioBytes), contentType, len(keyterms), preview,
	)

	started := time.Now()
	var (
		res        transcriptionResult
		upstreamSC int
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

func (p *Proxy) forwardElevenLabs(
	r *http.Request,
	cfg Config,
	apiKey string,
	req transcriptionRequest,
) (transcriptionResult, int, string, error) {
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)

	// Attach audio file part with its original filename and MIME type.
	partHeader := make(textproto.MIMEHeader)
	partHeader.Set(
		"Content-Disposition",
		fmt.Sprintf(`form-data; name="file"; filename="%s"`, escapeQuotes(req.filename)),
	)
	partHeader.Set("Content-Type", req.contentType)
	filePart, err := writer.CreatePart(partHeader)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	if _, err := filePart.Write(req.audioBytes); err != nil {
		return transcriptionResult{}, 0, "", err
	}

	writeField := func(k, v string) error {
		return writer.WriteField(k, v)
	}
	if err := writeField("model_id", req.model); err != nil {
		return transcriptionResult{}, 0, "", err
	}
	if err := writeField("no_verbatim", boolStr(cfg.ElevenLabsNoVerbatim)); err != nil {
		return transcriptionResult{}, 0, "", err
	}
	if err := writeField("tag_audio_events", boolStr(cfg.ElevenLabsTagAudioEvents)); err != nil {
		return transcriptionResult{}, 0, "", err
	}
	if cfg.ElevenLabsNumbersFormat != "" && req.model == "scribe_v3" {
		if err := writeField("numbers_format", cfg.ElevenLabsNumbersFormat); err != nil {
			return transcriptionResult{}, 0, "", err
		}
	}
	// language_code & secondary_language_codes remain empty by default unless explicitly configured via env.
	if cfg.ElevenLabsLanguageCode != "" {
		if err := writeField("language_code", cfg.ElevenLabsLanguageCode); err != nil {
			return transcriptionResult{}, 0, "", err
		}
		if req.model == "scribe_v3" {
			for _, sec := range cfg.ElevenLabsSecondaryLangs {
				if err := writeField("secondary_language_codes", sec); err != nil {
					return transcriptionResult{}, 0, "", err
				}
			}
		}
	}
	if req.temperature != "" {
		if err := writeField("temperature", req.temperature); err != nil {
			return transcriptionResult{}, 0, "", err
		}
	}
	for _, term := range req.keyterms {
		if err := writeField("keyterms", term); err != nil {
			return transcriptionResult{}, 0, "", err
		}
	}

	if err := writer.Close(); err != nil {
		return transcriptionResult{}, 0, "", err
	}

	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, cfg.ElevenLabsSTTURL, &body)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	upReq.Header.Set("Content-Type", writer.FormDataContentType())
	upReq.Header.Set("xi-api-key", apiKey)

	return p.doUpstreamJSON(upReq)
}

func (p *Proxy) forwardOpenRouter(
	r *http.Request,
	cfg Config,
	apiKey string,
	req transcriptionRequest,
) (transcriptionResult, int, string, error) {
	lowerModel := strings.ToLower(req.model)
	audioBytes := req.audioBytes
	audioFormat := detectAudioFormat(req.filename, req.contentType)

	// Azure MAI-Transcribe rejects Chromium WebM/Opus (which OpenWhispr sends when retrying
	// failed recordings from history). Convert any non-WAV audio to 16kHz mono PCM WAV first.
	if strings.HasPrefix(lowerModel, "microsoft/mai-transcribe") && audioFormat != "wav" && p.toWAV != nil {
		started := time.Now()
		wavBytes, err := p.toWAV(r.Context(), cfg.FFmpegPath, audioBytes, audioFormat)
		if err != nil {
			log.Printf(
				"WARN WAV transcode failed for %s (%s, %d bytes), falling back to original: %v",
				req.model, audioFormat, len(audioBytes), err,
			)
		} else {
			log.Printf(
				"Transcoded audio for %s: %s (%d bytes) -> wav (%d bytes) in %dms",
				req.model, audioFormat, len(audioBytes), len(wavBytes), time.Since(started).Milliseconds(),
			)
			audioBytes = wavBytes
			audioFormat = "wav"
		}
	}

	payload := map[string]any{
		"model": req.model,
		"input_audio": map[string]string{
			"data":   base64.StdEncoding.EncodeToString(audioBytes),
			"format": audioFormat,
		},
	}

	// Model-specific tuning on OpenRouter:
	// - microsoft/mai-transcribe-2 uses provider.options.azure for phraseList & transcribeStyle.
	// - elevenlabs/* on OpenRouter accepts top-level keyterms.
	if strings.HasPrefix(lowerModel, "microsoft/mai-transcribe") {
		azureOpts := map[string]any{}
		if len(req.keyterms) > 0 {
			azureOpts["phraseList"] = map[string]any{
				"phrases": req.keyterms,
			}
		}
		if cfg.MAITranscribeStyle != "" {
			azureOpts["enhancedMode"] = map[string]any{
				"modelOptions": map[string]any{
					"transcribeStyle": cfg.MAITranscribeStyle,
				},
			}
		}
		if len(azureOpts) > 0 {
			payload["provider"] = map[string]any{
				"options": map[string]any{
					"azure": azureOpts,
				},
			}
		}
	} else if strings.HasPrefix(lowerModel, "elevenlabs/") && len(req.keyterms) > 0 {
		payload["keyterms"] = req.keyterms
	}

	encoded, err := json.Marshal(payload)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}

	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, cfg.OpenRouterSTTURL, bytes.NewReader(encoded))
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	upReq.Header.Set("Content-Type", "application/json")
	upReq.Header.Set("Authorization", "Bearer "+apiKey)

	return p.doUpstreamJSON(upReq)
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
		"openwhispr-stt-proxy listening on http://%s (env=%q, elevenlabs_key=%v, openrouter_key=%v, numbers_format=%s, no_verbatim=%v, tag_audio_events=%v, mai_style=%s)",
		cfg.ListenAddr,
		envPath,
		cfg.ElevenLabsAPIKey != "",
		cfg.OpenRouterAPIKey != "",
		cfg.ElevenLabsNumbersFormat,
		cfg.ElevenLabsNoVerbatim,
		cfg.ElevenLabsTagAudioEvents,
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
