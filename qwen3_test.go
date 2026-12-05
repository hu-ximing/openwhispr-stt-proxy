package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func newFakeQwen3Worker(
	dir, model string,
	handler func(req qwen3WorkerRequest) (qwen3WorkerResponse, bool),
) *qwen3Worker {
	inR, inW := io.Pipe()
	lines := make(chan qwen3LineResult, 8)
	done := make(chan struct{})

	readyBytes, _ := json.Marshal(qwen3WorkerResponse{
		Type:   "ready",
		Model:  model,
		LoadMs: 12,
	})
	lines <- qwen3LineResult{line: readyBytes}

	go func() {
		defer close(done)
		defer close(lines)
		scanner := bufio.NewScanner(inR)
		for scanner.Scan() {
			var req qwen3WorkerRequest
			if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
				continue
			}
			resp, keepAlive := handler(req)
			if !keepAlive {
				return
			}
			b, _ := json.Marshal(resp)
			lines <- qwen3LineResult{line: b}
		}
	}()

	return &qwen3Worker{
		dir:   dir,
		model: model,
		stdin: inW,
		lines: lines,
		done:  done,
	}
}

func TestQwen3ProviderRoutingAndAliases(t *testing.T) {
	cfg := testConfig()
	cases := []struct {
		raw          string
		wantAlias    string
		wantProvider string
		wantModelID  string
	}{
		{"qwen3", "qwen3-asr", "qwen3", defaultQwen3ASRModel},
		{"qwen3-asr", "qwen3-asr", "qwen3", defaultQwen3ASRModel},
		{"qwen3-asr-1.7b", "qwen3-asr", "qwen3", defaultQwen3ASRModel},
		{"qwen3-asr-0.6b", "qwen3-asr-0.6b", "qwen3", "mlx-community/Qwen3-ASR-0.6B-8bit"},
		{"mlx-community/Qwen3-ASR-1.7B-8bit", "mlx-community/Qwen3-ASR-1.7B-8bit", "qwen3", "mlx-community/Qwen3-ASR-1.7B-8bit"},
		{"mai", "microsoft/mai-transcribe-2.5", "openrouter", ""},
		{"scribe_v3", "scribe_v3", "elevenlabs", ""},
	}

	for _, tc := range cases {
		resolved := resolveModelAlias(tc.raw)
		if resolved != tc.wantAlias {
			t.Errorf("resolveModelAlias(%q) = %q, want %q", tc.raw, resolved, tc.wantAlias)
		}
		prov := selectProvider(resolved)
		if prov != tc.wantProvider {
			t.Errorf("selectProvider(%q) = %q, want %q", resolved, prov, tc.wantProvider)
		}
		if prov == "qwen3" {
			gotModel := resolveQwen3Model(resolved, cfg)
			if gotModel != tc.wantModelID {
				t.Errorf("resolveQwen3Model(%q) = %q, want %q", resolved, gotModel, tc.wantModelID)
			}
		}
	}
}

func stubQwen3PlatformSupported(t *testing.T, supported bool) {
	t.Helper()
	orig := qwen3PlatformSupported
	qwen3PlatformSupported = func() bool { return supported }
	t.Cleanup(func() { qwen3PlatformSupported = orig })
}

func TestQwen3TranscribeWithoutAPIKeyAndPromptContext(t *testing.T) {
	stubQwen3PlatformSupported(t, true)
	cfg := testConfig()
	p := newProxy(cfg, nil)
	defer p.Close()

	var capturedReq qwen3WorkerRequest
	var capturedAudio []byte
	p.qwen3.startWorker = func(dir, model string) (*qwen3Worker, error) {
		return newFakeQwen3Worker(dir, model, func(req qwen3WorkerRequest) (qwen3WorkerResponse, bool) {
			capturedReq = req
			capturedAudio, _ = os.ReadFile(req.AudioPath)
			return qwen3WorkerResponse{
				OK:       true,
				Text:     "你好 OpenWhispr",
				Language: "Chinese",
				Duration: 1.5,
			}, true
		}), nil
	}

	body, ct := makeMultipartUpload(t, "clip.wav", []byte("RIFF-fake-wav"), map[string]string{
		"model":           "qwen3",
		"prompt":          "以下是简体中文。语言、学习、软件、网络。OpenWhispr, List<String>, Kubernetes",
		"language":        "zh",
		"response_format": "verbose_json",
		"temperature":     "0.2",
	})
	// Intentionally omit Authorization / xi-api-key: local Qwen3-ASR does not need API keys.
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if string(capturedAudio) != "RIFF-fake-wav" {
		t.Fatalf("capturedAudio = %q, want RIFF-fake-wav", string(capturedAudio))
	}
	if capturedReq.Context != "Vocabulary: OpenWhispr, List String, Kubernetes." {
		t.Fatalf("context = %q", capturedReq.Context)
	}
	if capturedReq.Language != "zh" {
		t.Fatalf("language = %q, want zh", capturedReq.Language)
	}
	if capturedReq.Temperature != 0.2 {
		t.Fatalf("temperature = %v, want 0.2", capturedReq.Temperature)
	}

	var parsed map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if parsed["text"] != "你好 OpenWhispr" || parsed["language"] != "Chinese" {
		t.Fatalf("unexpected response JSON: %v", parsed)
	}
}

func TestQwen3AutoTranscodesNonWAVAudio(t *testing.T) {
	stubQwen3PlatformSupported(t, true)
	cfg := testConfig()
	p := newProxy(cfg, nil)
	defer p.Close()

	transcodeCalled := false
	p.toWAV = func(_ context.Context, _ string, audioBytes []byte, inputFormat string) ([]byte, error) {
		transcodeCalled = true
		if inputFormat != "webm" || string(audioBytes) != "raw-webm-opus" {
			t.Fatalf("unexpected transcode input: format=%q bytes=%q", inputFormat, string(audioBytes))
		}
		return []byte("TRANSCODED-WAV"), nil
	}

	var seenBytes string
	p.qwen3.startWorker = func(dir, model string) (*qwen3Worker, error) {
		return newFakeQwen3Worker(dir, model, func(req qwen3WorkerRequest) (qwen3WorkerResponse, bool) {
			b, _ := os.ReadFile(req.AudioPath)
			seenBytes = string(b)
			return qwen3WorkerResponse{OK: true, Text: "transcoded ok", Language: "English"}, true
		}), nil
	}

	body, ct := makeMultipartUpload(t, "recording.webm", []byte("raw-webm-opus"), map[string]string{
		"model": "qwen3-asr",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if !transcodeCalled {
		t.Fatalf("expected non-WAV audio to be transcoded to WAV")
	}
	if seenBytes != "TRANSCODED-WAV" {
		t.Fatalf("worker received %q, want TRANSCODED-WAV", seenBytes)
	}
}

func TestQwen3WorkerReusesAndUnloadsOnIdle(t *testing.T) {
	mgr := newQwen3WorkerManager()
	defer mgr.Close()

	var starts atomic.Int32
	mgr.startWorker = func(dir, model string) (*qwen3Worker, error) {
		starts.Add(1)
		return newFakeQwen3Worker(dir, model, func(_ qwen3WorkerRequest) (qwen3WorkerResponse, bool) {
			return qwen3WorkerResponse{OK: true, Text: "ok", Language: "Chinese"}, true
		}), nil
	}

	idle := 60 * time.Millisecond
	ctx := context.Background()
	for i := 0; i < 2; i++ {
		resp, err := mgr.Transcribe(ctx, "/tmp/q", defaultQwen3ASRModel, idle, qwen3WorkerRequest{AudioPath: "/tmp/a.wav"})
		if err != nil || resp.Text != "ok" {
			t.Fatalf("call %d failed: resp=%+v err=%v", i, resp, err)
		}
	}
	if got := starts.Load(); got != 1 {
		t.Fatalf("starts after 2 rapid calls = %d, want 1", got)
	}

	// Wait for idle auto-unload.
	time.Sleep(150 * time.Millisecond)

	resp, err := mgr.Transcribe(ctx, "/tmp/q", defaultQwen3ASRModel, idle, qwen3WorkerRequest{AudioPath: "/tmp/a.wav"})
	if err != nil || resp.Text != "ok" {
		t.Fatalf("call after idle failed: resp=%+v err=%v", resp, err)
	}
	if got := starts.Load(); got != 2 {
		t.Fatalf("starts after idle unload = %d, want 2", got)
	}
}

func TestQwen3WorkerRestartsOnModelChangeAndRetriesAfterCrash(t *testing.T) {
	mgr := newQwen3WorkerManager()
	defer mgr.Close()

	var starts atomic.Int32
	var seenModels []string
	mgr.startWorker = func(dir, model string) (*qwen3Worker, error) {
		n := starts.Add(1)
		seenModels = append(seenModels, model)
		return newFakeQwen3Worker(dir, model, func(_ qwen3WorkerRequest) (qwen3WorkerResponse, bool) {
			// Simulate unexpected worker crash on second start's first request.
			if n == 2 {
				return qwen3WorkerResponse{}, false
			}
			return qwen3WorkerResponse{OK: true, Text: model}, true
		}), nil
	}

	ctx := context.Background()
	resp1, err := mgr.Transcribe(ctx, "/tmp/q", "model-a", 0, qwen3WorkerRequest{AudioPath: "/tmp/a.wav"})
	if err != nil || resp1.Text != "model-a" {
		t.Fatalf("first call: resp=%+v err=%v", resp1, err)
	}

	// Switching model restarts worker (n=2 crashes, transparent retry spawns n=3 and succeeds).
	resp2, err := mgr.Transcribe(ctx, "/tmp/q", "model-b", 0, qwen3WorkerRequest{AudioPath: "/tmp/a.wav"})
	if err != nil || resp2.Text != "model-b" {
		t.Fatalf("second call after model switch+crash retry: resp=%+v err=%v", resp2, err)
	}
	if got := starts.Load(); got != 3 {
		t.Fatalf("starts = %d, want 3 (initial + model switch crash + retry)", got)
	}
	if len(seenModels) != 3 || seenModels[0] != "model-a" || seenModels[1] != "model-b" || seenModels[2] != "model-b" {
		t.Fatalf("seenModels = %v", seenModels)
	}
}

func TestQwen3DotEnvConfigParsing(t *testing.T) {
	dir := t.TempDir()
	envPath := filepath.Join(dir, ".env")
	content := strings.Join([]string{
		"QWEN3_ASR_DIR=~/custom-qwen3",
		"QWEN3_ASR_MODEL=mlx-community/Qwen3-ASR-0.6B-bf16",
		"QWEN3_ASR_LANGUAGE=zh",
		"QWEN3_ASR_MAX_KEYTERMS=42",
		"QWEN3_ASR_IDLE_TIMEOUT=5m",
	}, "\n")
	if err := os.WriteFile(envPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := loadConfigWithDotEnv(envPath)
	home, _ := os.UserHomeDir()
	wantDir := filepath.Join(home, "custom-qwen3")
	if cfg.Qwen3ASRDir != wantDir {
		t.Fatalf("Qwen3ASRDir = %q, want %q", cfg.Qwen3ASRDir, wantDir)
	}
	if cfg.Qwen3ASRModel != "mlx-community/Qwen3-ASR-0.6B-bf16" {
		t.Fatalf("Qwen3ASRModel = %q", cfg.Qwen3ASRModel)
	}
	if cfg.Qwen3ASRLanguage != "zh" {
		t.Fatalf("Qwen3ASRLanguage = %q", cfg.Qwen3ASRLanguage)
	}
	if cfg.Qwen3ASRMaxKeyterms != 42 {
		t.Fatalf("Qwen3ASRMaxKeyterms = %d", cfg.Qwen3ASRMaxKeyterms)
	}
	if cfg.Qwen3ASRIdleTimeout != 5*time.Minute {
		t.Fatalf("Qwen3ASRIdleTimeout = %s, want 5m", cfg.Qwen3ASRIdleTimeout)
	}

	// Plain integer seconds and 0 (disable idle unload) should also work.
	if err := os.WriteFile(envPath, []byte("QWEN3_ASR_IDLE_TIMEOUT=0\nQWEN3_ASR_TIMEOUT=45s\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg2 := loadConfigWithDotEnv(envPath)
	if cfg2.Qwen3ASRIdleTimeout != 0 {
		t.Fatalf("Qwen3ASRIdleTimeout = %s, want 0", cfg2.Qwen3ASRIdleTimeout)
	}
	if cfg2.Qwen3ASRTimeout != 45*time.Second {
		t.Fatalf("Qwen3ASRTimeout = %s, want 45s", cfg2.Qwen3ASRTimeout)
	}
}

func TestQwen3RequestTimeoutResetsStuckWorker(t *testing.T) {
	stubQwen3PlatformSupported(t, true)
	cfg := testConfig()
	cfg.Qwen3ASRTimeout = 80 * time.Millisecond
	p := newProxy(cfg, nil)
	defer p.Close()

	var starts atomic.Int32
	p.qwen3.startWorker = func(dir, model string) (*qwen3Worker, error) {
		n := starts.Add(1)
		return newFakeQwen3Worker(dir, model, func(_ qwen3WorkerRequest) (qwen3WorkerResponse, bool) {
			if n == 1 {
				time.Sleep(500 * time.Millisecond)
			}
			return qwen3WorkerResponse{OK: true, Text: "recovered", Language: "English"}, true
		}), nil
	}

	// First request stalls and must time out instead of hanging forever.
	body1, ct1 := makeMultipartUpload(t, "clip.wav", []byte("RIFF"), map[string]string{"model": "qwen3"})
	req1 := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body1)
	req1.Header.Set("Content-Type", ct1)
	rec1 := httptest.NewRecorder()
	p.routes().ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusBadGateway {
		t.Fatalf("timed-out status = %d, want 502; body = %s", rec1.Code, rec1.Body.String())
	}

	// Next request spawns a fresh worker and succeeds cleanly.
	body2, ct2 := makeMultipartUpload(t, "clip.wav", []byte("RIFF"), map[string]string{"model": "qwen3"})
	req2 := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body2)
	req2.Header.Set("Content-Type", ct2)
	rec2 := httptest.NewRecorder()
	p.routes().ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), "recovered") {
		t.Fatalf("recovery status = %d, body = %s", rec2.Code, rec2.Body.String())
	}
	if got := starts.Load(); got != 2 {
		t.Fatalf("starts = %d, want 2", got)
	}
}

func TestQwen3RejectedOnUnsupportedPlatform(t *testing.T) {
	stubQwen3PlatformSupported(t, false)

	p := newProxy(testConfig(), nil)
	defer p.Close()

	transcodeCalled := false
	p.toWAV = func(_ context.Context, _ string, _ []byte, _ string) ([]byte, error) {
		transcodeCalled = true
		return nil, nil
	}
	workerStarted := false
	p.qwen3.startWorker = func(_, _ string) (*qwen3Worker, error) {
		workerStarted = true
		return nil, nil
	}

	// /v1/models should not advertise qwen3 on unsupported platforms.
	mReq := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	mRec := httptest.NewRecorder()
	p.routes().ServeHTTP(mRec, mReq)
	if mRec.Code != http.StatusOK || strings.Contains(mRec.Body.String(), "qwen3") {
		t.Fatalf("unexpected /v1/models on unsupported platform: status=%d body=%s", mRec.Code, mRec.Body.String())
	}

	// Transcription request with qwen3 should fail fast with 400 before ffmpeg or worker startup.
	body, ct := makeMultipartUpload(t, "recording.webm", []byte("raw-webm"), map[string]string{
		"model": "qwen3",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400; body = %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "only supported on macOS") {
		t.Fatalf("unexpected error body: %s", rec.Body.String())
	}
	if transcodeCalled {
		t.Fatalf("expected ffmpeg transcoding not to run on unsupported platform")
	}
	if workerStarted {
		t.Fatalf("expected qwen3 worker not to start on unsupported platform")
	}
}
