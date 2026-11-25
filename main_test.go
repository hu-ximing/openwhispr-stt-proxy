package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func testConfig() Config {
	return Config{
		ListenAddr:               defaultListenAddr,
		ElevenLabsSTTURL:         defaultElevenLabsURL,
		ElevenLabsDefaultModel:   "scribe_v3",
		ElevenLabsNumbersFormat:  "digits",
		ElevenLabsNoVerbatim:     true,
		ElevenLabsTagAudioEvents: false,
		OpenRouterSTTURL:         defaultOpenRouterURL,
		MAITranscribeStyle:       "clean",
	}
}

func TestParsePromptToKeyterms(t *testing.T) {
	prompt := "以下是简体中文。语言、学习、软件、网络。 OpenWhispr, ElevenLabs，Scribe v3, openwhispr, <bad>[term], this has way more than five words here, " + strings.Repeat("x", 51)
	got := parsePromptToKeyterms(prompt, nil)
	want := []string{"OpenWhispr", "ElevenLabs", "Scribe v3", "badterm"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestOpenWhisprProbeWithoutFileReturns400(t *testing.T) {
	p := newProxy(testConfig(), nil)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	_ = w.WriteField("model", "scribe_v3")
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", rec.Code)
	}
}

func TestModelsEndpoint(t *testing.T) {
	p := newProxy(testConfig(), nil)
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "scribe_v3") || !strings.Contains(rec.Body.String(), "microsoft/mai-transcribe-2") {
		t.Fatalf("unexpected models body: %s", rec.Body.String())
	}
}

func TestForwardElevenLabsScribeV3(t *testing.T) {
	var capturedURL, capturedKey string
	capturedFields := map[string][]string{}

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		capturedURL = r.URL.String()
		capturedKey = r.Header.Get("xi-api-key")

		_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
		if err != nil {
			t.Fatalf("parse media type: %v", err)
		}
		mr := multipart.NewReader(r.Body, params["boundary"])
		for {
			part, err := mr.NextPart()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatalf("next part: %v", err)
			}
			data, _ := io.ReadAll(part)
			if part.FileName() == "" {
				capturedFields[part.FormName()] = append(capturedFields[part.FormName()], string(data))
			}
		}

		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"测试 OpenWhispr 123","language_code":"zh"}`)),
		}, nil
	})

	p := newProxy(testConfig(), transport)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, _ := w.CreateFormFile("file", "audio.webm")
	_, _ = fw.Write([]byte("fake-audio"))
	_ = w.WriteField("model", "scribe_v3")
	_ = w.WriteField("language", "zh")
	_ = w.WriteField("prompt", "以下是简体中文。语言、学习、软件、网络。 OpenWhispr, ElevenLabs, Scribe v3")
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	req.Header.Set("Authorization", "Bearer sk_test_elevenlabs")
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if capturedURL != defaultElevenLabsURL {
		t.Fatalf("url = %q, want %q", capturedURL, defaultElevenLabsURL)
	}
	if capturedKey != "sk_test_elevenlabs" {
		t.Fatalf("xi-api-key = %q", capturedKey)
	}
	if got := capturedFields["model_id"]; !reflect.DeepEqual(got, []string{"scribe_v3"}) {
		t.Fatalf("model_id = %v", got)
	}
	if got := capturedFields["numbers_format"]; !reflect.DeepEqual(got, []string{"digits"}) {
		t.Fatalf("numbers_format = %v", got)
	}
	if got := capturedFields["no_verbatim"]; !reflect.DeepEqual(got, []string{"true"}) {
		t.Fatalf("no_verbatim = %v", got)
	}
	if got := capturedFields["tag_audio_events"]; !reflect.DeepEqual(got, []string{"false"}) {
		t.Fatalf("tag_audio_events = %v", got)
	}
	if _, exists := capturedFields["language_code"]; exists {
		t.Fatalf("language_code should be omitted, got %v", capturedFields["language_code"])
	}
	if _, exists := capturedFields["secondary_language_codes"]; exists {
		t.Fatalf("secondary_language_codes should be omitted")
	}
	wantTerms := []string{"OpenWhispr", "ElevenLabs", "Scribe v3"}
	if got := capturedFields["keyterms"]; !reflect.DeepEqual(got, wantTerms) {
		t.Fatalf("keyterms = %v, want %v", got, wantTerms)
	}
}

func TestForwardOpenRouterMAITranscribe2(t *testing.T) {
	var capturedURL, capturedAuth string
	var capturedBody map[string]any

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		capturedURL = r.URL.String()
		capturedAuth = r.Header.Get("Authorization")
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &capturedBody); err != nil {
			t.Fatalf("unmarshal upstream json: %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"hello OpenWhispr"}`)),
		}, nil
	})

	p := newProxy(testConfig(), transport)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, _ := w.CreateFormFile("file", "clip.wav")
	_, _ = fw.Write([]byte("wav-bytes"))
	_ = w.WriteField("model", "microsoft/mai-transcribe-2")
	_ = w.WriteField("prompt", "OpenWhispr, MAI-Transcribe")
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	req.Header.Set("Authorization", "Bearer sk-or-v1-test")
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if capturedURL != defaultOpenRouterURL {
		t.Fatalf("url = %q, want %q", capturedURL, defaultOpenRouterURL)
	}
	if capturedAuth != "Bearer sk-or-v1-test" {
		t.Fatalf("auth = %q", capturedAuth)
	}
	if capturedBody["model"] != "microsoft/mai-transcribe-2" {
		t.Fatalf("model = %v", capturedBody["model"])
	}
	inputAudio := capturedBody["input_audio"].(map[string]any)
	if inputAudio["format"] != "wav" {
		t.Fatalf("format = %v, want wav", inputAudio["format"])
	}
	if inputAudio["data"] != base64.StdEncoding.EncodeToString([]byte("wav-bytes")) {
		t.Fatalf("unexpected base64 audio data")
	}

	azure := capturedBody["provider"].(map[string]any)["options"].(map[string]any)["azure"].(map[string]any)
	phrases := azure["phraseList"].(map[string]any)["phrases"].([]any)
	if len(phrases) != 2 || phrases[0] != "OpenWhispr" || phrases[1] != "MAI-Transcribe" {
		t.Fatalf("unexpected phraseList: %v", phrases)
	}
	style := azure["enhancedMode"].(map[string]any)["modelOptions"].(map[string]any)["transcribeStyle"]
	if style != "clean" {
		t.Fatalf("transcribeStyle = %v, want clean", style)
	}
}

func TestDotEnvLoadingAndHotReload(t *testing.T) {
	dir := t.TempDir()
	envPath := filepath.Join(dir, ".env")
	initial := "# comment\nELEVENLABS_API_KEY=\"sk_from_env\"\nOPENROUTER_API_KEY=sk-or-v1-from-env\n"
	if err := os.WriteFile(envPath, []byte(initial), 0o600); err != nil {
		t.Fatal(err)
	}

	p := newProxyWithEnvFile(envPath, nil)
	cfg := p.currentConfig()
	if cfg.ElevenLabsAPIKey != "sk_from_env" || cfg.OpenRouterAPIKey != "sk-or-v1-from-env" {
		t.Fatalf("unexpected initial keys: %+v", cfg)
	}

	// Update .env with newer mtime and verify hot-reload.
	updated := "ELEVENLABS_API_KEY=sk_updated\nELEVENLABS_NUMBERS_FORMAT=words\n"
	if err := os.WriteFile(envPath, []byte(updated), 0o600); err != nil {
		t.Fatal(err)
	}
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(envPath, future, future); err != nil {
		t.Fatal(err)
	}

	cfg2 := p.currentConfig()
	if cfg2.ElevenLabsAPIKey != "sk_updated" || cfg2.ElevenLabsNumbersFormat != "words" {
		t.Fatalf("hot reload failed: %+v", cfg2)
	}
}

func TestModelAliasMaiRoutesToOpenRouterSelfHostedMode(t *testing.T) {
	var capturedURL, capturedAuth string
	var capturedModel any

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		capturedURL = r.URL.String()
		capturedAuth = r.Header.Get("Authorization")
		var payload map[string]any
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &payload)
		capturedModel = payload["model"]
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"alias ok"}`)),
		}, nil
	})

	cfg := testConfig()
	cfg.OpenRouterAPIKey = "sk-or-v1-from-dotenv"
	p := newProxy(cfg, transport)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, _ := w.CreateFormFile("file", "clip.webm")
	_, _ = fw.Write([]byte("audio"))
	_ = w.WriteField("model", "mai")
	_ = w.Close()

	// No Authorization header (simulating OpenWhispr Self-hosted mode).
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if capturedURL != defaultOpenRouterURL {
		t.Fatalf("url = %q, want %q", capturedURL, defaultOpenRouterURL)
	}
	if capturedAuth != "Bearer sk-or-v1-from-dotenv" {
		t.Fatalf("auth = %q", capturedAuth)
	}
	if capturedModel != "microsoft/mai-transcribe-2" {
		t.Fatalf("model = %v, want microsoft/mai-transcribe-2", capturedModel)
	}
}

func TestOpenRouterMAIAutoTranscodesWebMToWAV(t *testing.T) {
	ffmpegBin := resolveFFmpegPath("")
	if ffmpegBin == "" {
		t.Skip("ffmpeg not installed")
	}

	// Generate a tiny real WebM/Opus audio sample via ffmpeg.
	tmpWebM := filepath.Join(t.TempDir(), "sample.webm")
	genCmd := exec.Command(
		ffmpegBin,
		"-hide_banner", "-loglevel", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=0.2",
		"-c:a", "libopus",
		tmpWebM,
	)
	if out, err := genCmd.CombinedOutput(); err != nil {
		t.Fatalf("generate test webm failed: %v (%s)", err, string(out))
	}
	webmBytes, err := os.ReadFile(tmpWebM)
	if err != nil {
		t.Fatal(err)
	}

	var capturedFormat string
	var capturedAudio []byte

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		var payload map[string]any
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &payload); err != nil {
			t.Fatalf("unmarshal payload: %v", err)
		}
		inputAudio := payload["input_audio"].(map[string]any)
		capturedFormat = inputAudio["format"].(string)
		capturedAudio, err = base64.StdEncoding.DecodeString(inputAudio["data"].(string))
		if err != nil {
			t.Fatalf("decode base64 wav: %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"transcoded ok"}`)),
		}, nil
	})

	cfg := testConfig()
	cfg.OpenRouterAPIKey = "sk-or-v1-test"
	p := newProxy(cfg, transport)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, _ := w.CreateFormFile("file", "retry.webm")
	_, _ = fw.Write(webmBytes)
	_ = w.WriteField("model", "mai")
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if capturedFormat != "wav" {
		t.Fatalf("format = %q, want wav", capturedFormat)
	}
	if len(capturedAudio) < 44 || string(capturedAudio[:4]) != "RIFF" || string(capturedAudio[8:12]) != "WAVE" {
		t.Fatalf("transcoded output is not a valid RIFF/WAVE header (len=%d)", len(capturedAudio))
	}
}



