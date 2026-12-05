package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestForwardOpenRouterMAITranscribe25(t *testing.T) {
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
	body, ct := makeMultipartUpload(t, "clip.wav", []byte("wav-bytes"), map[string]string{
		"model":  "microsoft/mai-transcribe-2.5",
		"prompt": "OpenWhispr, MAI-Transcribe",
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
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
	if capturedBody["model"] != "microsoft/mai-transcribe-2.5" {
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

	body, ct := makeMultipartUpload(t, "clip.wav", []byte("audio"), map[string]string{
		"model": "mai",
	})

	// No Authorization header (simulating OpenWhispr Self-hosted mode).
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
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
	if capturedModel != "microsoft/mai-transcribe-2.5" {
		t.Fatalf("model = %v, want microsoft/mai-transcribe-2.5", capturedModel)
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

	body, ct := makeMultipartUpload(t, "retry.webm", webmBytes, map[string]string{
		"model": "mai",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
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

func TestOpenRouterMAIFallsBackWhenTranscodeFails(t *testing.T) {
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
		var err error
		capturedAudio, err = base64.StdEncoding.DecodeString(inputAudio["data"].(string))
		if err != nil {
			t.Fatalf("decode base64 audio: %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"fallback ok"}`)),
		}, nil
	})

	cfg := testConfig()
	cfg.OpenRouterAPIKey = "sk-or-v1-test"
	p := newProxy(cfg, transport)
	p.toWAV = func(_ context.Context, _ string, _ []byte, _ string) ([]byte, error) {
		return nil, errors.New("simulated ffmpeg failure")
	}

	body, ct := makeMultipartUpload(t, "clip.webm", []byte("orig-webm"), map[string]string{
		"model": "mai",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if capturedFormat != "webm" || string(capturedAudio) != "orig-webm" {
		t.Fatalf("got format=%q audio=%q, want webm / orig-webm", capturedFormat, string(capturedAudio))
	}
}

func TestOpenRouterElevenLabsModelRespectsElevenLabsMaxKeyterms(t *testing.T) {
	var capturedTerms []any
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		var payload map[string]any
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &payload); err != nil {
			t.Fatalf("unmarshal payload: %v", err)
		}
		if terms, ok := payload["keyterms"].([]any); ok {
			capturedTerms = terms
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"ok"}`)),
		}, nil
	})

	cfg := testConfig()
	cfg.OpenRouterAPIKey = "sk-or-v1-test"
	cfg.ElevenLabsMaxKeyterms = 100
	p := newProxy(cfg, transport)

	rawTerms := make([]string, 0, 150)
	for i := 0; i < 150; i++ {
		rawTerms = append(rawTerms, fmt.Sprintf("Term%d", i))
	}
	body, ct := makeMultipartUpload(t, "clip.webm", []byte("audio"), map[string]string{
		"model":  "elevenlabs/scribe-v3",
		"prompt": strings.Join(rawTerms, ", "),
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if len(capturedTerms) != 100 {
		t.Fatalf("len(keyterms) = %d, want 100", len(capturedTerms))
	}
}
