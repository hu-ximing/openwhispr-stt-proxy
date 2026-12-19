package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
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
		ElevenLabsMaxKeyterms:    defaultElevenLabsMaxTerms,
		OpenRouterSTTURL:         defaultOpenRouterURL,
		MAITranscribeStyle:       "clean",
		Qwen3ASRDir:              "/tmp/qwen3-asr-test",
		Qwen3ASRModel:            defaultQwen3ASRModel,
		Qwen3ASRMaxKeyterms:      defaultQwen3ASRMaxTerms,
		Qwen3ASRIdleTimeout:      defaultQwen3ASRIdleTimeout,
		Qwen3ASRTimeout:          defaultQwen3ASRTimeout,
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
	body := rec.Body.String()
	if !strings.Contains(body, "scribe_v3") ||
		!strings.Contains(body, "microsoft/mai-transcribe-2.5") {
		t.Fatalf("unexpected models body: %s", body)
	}
	hasQwen3 := strings.Contains(body, `"id":"qwen3"`) && strings.Contains(body, `"id":"qwen3-asr"`)
	if qwen3PlatformSupported() && !hasQwen3 {
		t.Fatalf("expected qwen3 models on supported platform, got: %s", body)
	}
	if !qwen3PlatformSupported() && hasQwen3 {
		t.Fatalf("unexpected qwen3 models on unsupported platform: %s", body)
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
	if cfg.ElevenLabsAPIKey != "sk_from_env" || cfg.OpenRouterAPIKey != "sk-or-v1-from-env" || cfg.ElevenLabsMaxKeyterms != 100 {
		t.Fatalf("unexpected initial config: %+v", cfg)
	}

	// Update .env and verify hot-reload, including explicit empty optional overrides.
	updated := "ELEVENLABS_API_KEY=sk_updated\nLISTEN_ADDR=\nELEVENLABS_NUMBERS_FORMAT=\nMAI_TRANSCRIBE_STYLE=\nELEVENLABS_MAX_KEYTERMS=50\n"
	if err := os.WriteFile(envPath, []byte(updated), 0o600); err != nil {
		t.Fatal(err)
	}
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(envPath, future, future); err != nil {
		t.Fatal(err)
	}

	cfg2 := p.currentConfig()
	if cfg2.ElevenLabsAPIKey != "sk_updated" || cfg2.ElevenLabsMaxKeyterms != 50 {
		t.Fatalf("hot reload failed: %+v", cfg2)
	}
	if cfg2.ListenAddr != defaultListenAddr {
		t.Fatalf("required default LISTEN_ADDR was cleared: %+v", cfg2)
	}
	if cfg2.ElevenLabsNumbersFormat != "" || cfg2.MAITranscribeStyle != "" {
		t.Fatalf("optional defaults should allow explicit empty override: %+v", cfg2)
	}
}

func TestResolveAPIKeyDotEnvFirstWithHeaderFallback(t *testing.T) {
	cases := []struct {
		name     string
		provider string
		reqKey   string
		elEnvKey string
		orEnvKey string
		wantKey  string
	}{
		{
			name:     "elevenlabs_env_takes_priority_over_header",
			provider: "elevenlabs",
			reqKey:   "sk-or-v1-leftover",
			elEnvKey: "sk_el_from_dotenv",
			wantKey:  "sk_el_from_dotenv",
		},
		{
			name:     "elevenlabs_falls_back_to_header_when_env_empty",
			provider: "elevenlabs",
			reqKey:   "sk_el_from_header",
			elEnvKey: "",
			wantKey:  "sk_el_from_header",
		},
		{
			name:     "openrouter_env_takes_priority_over_header",
			provider: "openrouter",
			reqKey:   "sk_el_leftover",
			orEnvKey: "sk-or-v1-from-dotenv",
			wantKey:  "sk-or-v1-from-dotenv",
		},
		{
			name:     "openrouter_falls_back_to_header_when_env_empty",
			provider: "openrouter",
			reqKey:   "sk-or-v1-from-header",
			orEnvKey: "",
			wantKey:  "sk-or-v1-from-header",
		},
		{
			name:     "missing_both_env_and_header_returns_empty",
			provider: "elevenlabs",
			reqKey:   "",
			elEnvKey: "",
			wantKey:  "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig()
			cfg.ElevenLabsAPIKey = tc.elEnvKey
			cfg.OpenRouterAPIKey = tc.orEnvKey
			if got := resolveAPIKey(tc.provider, tc.reqKey, cfg); got != tc.wantKey {
				t.Fatalf("resolveAPIKey(%q, %q) = %q, want %q", tc.provider, tc.reqKey, got, tc.wantKey)
			}
		})
	}
}

func TestMissingAPIKeyReturns401WithoutCallingUpstream(t *testing.T) {
	calls := 0
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"unexpected"}`)),
		}, nil
	})

	p := newProxy(testConfig(), transport)
	body, ct := makeMultipartUpload(t, "clip.webm", []byte("audio"), map[string]string{
		"model": "scribe_v3",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d, want 401; body = %s", rec.Code, rec.Body.String())
	}
	if calls != 0 {
		t.Fatalf("upstream calls = %d, want 0", calls)
	}
}

func TestSamePromptNormalizedIdenticallyForElevenLabsAndMAI(t *testing.T) {
	const sharedPrompt = "[Kubernetes], List<String>, arr[0], <div>, Acme"
	want := []string{"Kubernetes", "List String", "arr 0", "div", "Acme"}

	t.Run("elevenlabs", func(t *testing.T) {
		var capturedFields map[string][]string
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			capturedFields = readMultipartFields(t, r)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"text":"ok"}`)),
			}, nil
		})

		cfg := testConfig()
		cfg.ElevenLabsAPIKey = "sk_el_test"
		p := newProxy(cfg, transport)

		body, ct := makeMultipartUpload(t, "clip.webm", []byte("audio"), map[string]string{
			"model":  "scribe_v3",
			"prompt": sharedPrompt,
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
		req.Header.Set("Content-Type", ct)
		rec := httptest.NewRecorder()
		p.routes().ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		if got := capturedFields["keyterms"]; !reflect.DeepEqual(got, want) {
			t.Fatalf("ElevenLabs keyterms = %v, want %v", got, want)
		}
	})

	t.Run("mai", func(t *testing.T) {
		var capturedBody map[string]any
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			raw, _ := io.ReadAll(r.Body)
			if err := json.Unmarshal(raw, &capturedBody); err != nil {
				t.Fatalf("unmarshal upstream json: %v", err)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"text":"ok"}`)),
			}, nil
		})

		cfg := testConfig()
		cfg.OpenRouterAPIKey = "sk-or-v1-test"
		p := newProxy(cfg, transport)

		body, ct := makeMultipartUpload(t, "clip.wav", []byte("wav-bytes"), map[string]string{
			"model":  "microsoft/mai-transcribe-2.5",
			"prompt": sharedPrompt,
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
		req.Header.Set("Content-Type", ct)
		rec := httptest.NewRecorder()
		p.routes().ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		azure := capturedBody["provider"].(map[string]any)["options"].(map[string]any)["azure"].(map[string]any)
		rawPhrases := azure["phraseList"].(map[string]any)["phrases"].([]any)
		got := make([]string, len(rawPhrases))
		for i, v := range rawPhrases {
			got[i] = v.(string)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("MAI phraseList.phrases = %v, want %v", got, want)
		}
	})
}

func TestUpstreamRedirectIsRefused(t *testing.T) {
	calls := 0
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		return &http.Response{
			StatusCode: http.StatusTemporaryRedirect,
			Header:     http.Header{"Location": []string{"https://evil.example/steal"}},
			Body:       io.NopCloser(strings.NewReader("")),
		}, nil
	})

	p := newProxy(testConfig(), transport)

	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, _ := w.CreateFormFile("file", "audio.webm")
	_, _ = fw.Write([]byte("fake-audio"))
	_ = w.WriteField("model", "scribe_v3")
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	req.Header.Set("Authorization", "Bearer sk_secret_key")
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502; body = %s", rec.Code, rec.Body.String())
	}
	if calls != 1 {
		t.Fatalf("redirect was followed: calls = %d, want 1", calls)
	}
}

func TestLogKeytermsIfChanged(t *testing.T) {
	var buf bytes.Buffer
	origOut := log.Writer()
	log.SetOutput(&buf)
	defer log.SetOutput(origOut)

	p := newProxy(testConfig(), nil)

	// Initial empty keyterms does not log.
	p.logKeytermsIfChanged(nil)
	if buf.Len() != 0 {
		t.Fatalf("expected no log for initial empty keyterms, got %q", buf.String())
	}

	// First non-empty set logs full list.
	p.logKeytermsIfChanged([]string{"OpenWhispr", "List String", "Acme"})
	if !strings.Contains(buf.String(), "Keyterms updated (3): [OpenWhispr, List String, Acme]") {
		t.Fatalf("unexpected log: %q", buf.String())
	}

	// Identical keyterms does not log again.
	buf.Reset()
	p.logKeytermsIfChanged([]string{"OpenWhispr", "List String", "Acme"})
	if buf.Len() != 0 {
		t.Fatalf("expected no log for unchanged keyterms, got %q", buf.String())
	}

	// Modified keyterms logs full updated list.
	p.logKeytermsIfChanged([]string{"OpenWhispr", "Kubernetes"})
	if !strings.Contains(buf.String(), "Keyterms updated (2): [OpenWhispr, Kubernetes]") {
		t.Fatalf("unexpected log: %q", buf.String())
	}

	// Clearing keyterms logs empty list.
	buf.Reset()
	p.logKeytermsIfChanged(nil)
	if !strings.Contains(buf.String(), "Keyterms updated (0): []") {
		t.Fatalf("unexpected log: %q", buf.String())
	}
}

func TestConfigureLogging(t *testing.T) {
	origOut := log.Writer()
	defer log.SetOutput(origOut)

	t.Run("empty_keeps_existing_output", func(t *testing.T) {
		t.Setenv("LOG_FILE", "")
		var buf bytes.Buffer
		log.SetOutput(&buf)

		cleanup, err := configureLogging("")
		if err != nil {
			t.Fatalf("configureLogging empty failed: %v", err)
		}
		defer cleanup()

		log.Print("stay-stderr")
		if !strings.Contains(buf.String(), "stay-stderr") {
			t.Fatalf("expected existing writer to remain active, got %q", buf.String())
		}
	})

	t.Run("flag_creates_dir_and_appends", func(t *testing.T) {
		t.Setenv("LOG_FILE", "")
		logPath := filepath.Join(t.TempDir(), "nested", "proxy.log")

		cleanup1, err := configureLogging(logPath)
		if err != nil {
			t.Fatalf("first configureLogging failed: %v", err)
		}
		log.Print("first-line")
		cleanup1()

		cleanup2, err := configureLogging(logPath)
		if err != nil {
			t.Fatalf("second configureLogging failed: %v", err)
		}
		log.Print("second-line")
		cleanup2()

		raw, err := os.ReadFile(logPath)
		if err != nil {
			t.Fatalf("read log file: %v", err)
		}
		content := string(raw)
		if !strings.Contains(content, "first-line") || !strings.Contains(content, "second-line") {
			t.Fatalf("expected both appended lines, got %q", content)
		}
	})

	t.Run("env_fallback", func(t *testing.T) {
		logPath := filepath.Join(t.TempDir(), "env.log")
		t.Setenv("LOG_FILE", logPath)

		cleanup, err := configureLogging("")
		if err != nil {
			t.Fatalf("configureLogging env fallback failed: %v", err)
		}
		log.Print("from-env-log")
		cleanup()

		raw, err := os.ReadFile(logPath)
		if err != nil {
			t.Fatalf("read env log file: %v", err)
		}
		if !strings.Contains(string(raw), "from-env-log") {
			t.Fatalf("expected log line in env log file, got %q", string(raw))
		}
	})
}
