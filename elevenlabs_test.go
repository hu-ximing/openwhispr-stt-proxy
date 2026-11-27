package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func readMultipartFields(t *testing.T, r *http.Request) map[string][]string {
	t.Helper()
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		t.Fatalf("parse media type: %v", err)
	}
	fields := map[string][]string{}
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
			fields[part.FormName()] = append(fields[part.FormName()], string(data))
		}
	}
	return fields
}

func makeMultipartUpload(t *testing.T, filename string, audio []byte, fields map[string]string) (*bytes.Buffer, string) {
	t.Helper()
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fw, err := w.CreateFormFile("file", filename)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = fw.Write(audio)
	for k, v := range fields {
		_ = w.WriteField(k, v)
	}
	_ = w.Close()
	return &body, w.FormDataContentType()
}

func TestParsePromptToKeyterms(t *testing.T) {
	prompt := strings.Join([]string{
		"以下是简体中文。语言、学习、软件、网络。 OpenWhispr",
		"ElevenLabs，Scribe\u0085v3",                          // U+0085 collapsed to space
		"openwhispr",                                         // case-insensitive duplicate
		"List<String>",                                       // brackets -> space ("List String")
		"arr[0]",                                             // brackets -> space ("arr 0")
		"<div>",                                              // brackets -> space & trimmed ("div")
		"[Kubernetes]",                                       // brackets -> space & trimmed ("Kubernetes")
		`foo\bar`,                                            // backslash -> space ("foo bar")
		"<>[]\\",                                             // brackets only -> dropped
		"ctrl\x00char",                                       // ASCII control char stripped ("ctrlchar")
		"del\x7fchar",                                        // ASCII DEL stripped ("delchar")
		"\ufeffAcme",                                         // leading BOM trimmed
		"Acme\ufeff",                                         // BOM duplicate
		"\ufeff",                                             // BOM only -> dropped
		"one\ufefftwo\ufeffthree\ufefffour\ufefffive",        // 5 words via BOM -> kept
		"one\ufefftwo\ufeffthree\ufefffour\ufefffive\ufeffsix", // 6 words via BOM -> dropped
		"only\u001c\u001f",                                   // U+001C..U+001F collapsed -> "only"
		"one two three four five six",                        // > 5 words -> dropped
		strings.Repeat("x", 51),                              // > 50 runes -> dropped
		"Antigravity",
	}, ", ")

	got := parsePromptToKeyterms(prompt, nil, 100)
	want := []string{
		"OpenWhispr",
		"ElevenLabs",
		"Scribe v3",
		"List String",
		"arr 0",
		"div",
		"Kubernetes",
		"foo bar",
		"ctrlchar",
		"delchar",
		"Acme",
		"one two three four five",
		"only",
		"Antigravity",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestKeytermsDefaultCapAt100(t *testing.T) {
	raw := make([]string, 0, 150)
	for i := 0; i < 150; i++ {
		raw = append(raw, fmt.Sprintf("Term%d", i))
	}
	got := parsePromptToKeyterms(strings.Join(raw, ", "), nil, defaultElevenLabsMaxTerms)
	if len(got) != 100 {
		t.Fatalf("len(got) = %d, want 100", len(got))
	}
}

func TestForwardElevenLabsScribeV3(t *testing.T) {
	var capturedURL, capturedKey string
	var capturedFields map[string][]string

	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		capturedURL = r.URL.String()
		capturedKey = r.Header.Get("xi-api-key")
		capturedFields = readMultipartFields(t, r)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"测试 OpenWhispr 123","language_code":"zh"}`)),
		}, nil
	})

	p := newProxy(testConfig(), transport)
	body, ct := makeMultipartUpload(t, "audio.webm", []byte("fake-audio"), map[string]string{
		"model":    "scribe_v3",
		"language": "zh",
		"prompt":   "以下是简体中文。语言、学习、软件、网络。 OpenWhispr, ElevenLabs, Scribe v3",
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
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
	if got := capturedFields["timestamps_granularity"]; !reflect.DeepEqual(got, []string{"none"}) {
		t.Fatalf("timestamps_granularity = %v, want [none]", got)
	}
	if _, exists := capturedFields["language_code"]; exists {
		t.Fatalf("language_code should be omitted, got %v", capturedFields["language_code"])
	}
	wantTerms := []string{"OpenWhispr", "ElevenLabs", "Scribe v3"}
	if got := capturedFields["keyterms"]; !reflect.DeepEqual(got, wantTerms) {
		t.Fatalf("keyterms = %v, want %v", got, wantTerms)
	}
}

func TestForwardElevenLabsEmptyNumbersFormatOmitsField(t *testing.T) {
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
	cfg.ElevenLabsAPIKey = "sk_test"
	cfg.ElevenLabsNumbersFormat = ""
	p := newProxy(cfg, transport)

	body, ct := makeMultipartUpload(t, "audio.webm", []byte("audio"), map[string]string{
		"model": "scribe_v3",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if _, exists := capturedFields["numbers_format"]; exists {
		t.Fatalf("numbers_format should be omitted when empty, got %v", capturedFields["numbers_format"])
	}
}

func TestForwardElevenLabsVerboseJSONKeepsTimestamps(t *testing.T) {
	var capturedFields map[string][]string
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		capturedFields = readMultipartFields(t, r)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"text":"hello","language_code":"en","words":[{"text":"hello"}]}`)),
		}, nil
	})

	p := newProxy(testConfig(), transport)
	body, ct := makeMultipartUpload(t, "audio.webm", []byte("fake-audio"), map[string]string{
		"model":           "scribe_v3",
		"response_format": "verbose_json",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Authorization", "Bearer sk_test")
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if _, exists := capturedFields["timestamps_granularity"]; exists {
		t.Fatalf("timestamps_granularity should be omitted for verbose_json, got %v", capturedFields["timestamps_granularity"])
	}
}

func TestElevenLabsAudioTooShortReturnsEmptyTranscript(t *testing.T) {
	cases := []struct {
		name           string
		upstreamStatus int
		upstreamBody   string
		wantStatus     int
	}{
		{
			name:           "code_audio_too_short",
			upstreamStatus: http.StatusBadRequest,
			upstreamBody:   `{"detail":{"code":"audio_too_short","message":"Audio must be at least 100ms"}}`,
			wantStatus:     http.StatusOK,
		},
		{
			name:           "legacy_status_when_code_missing",
			upstreamStatus: http.StatusBadRequest,
			upstreamBody:   `{"detail":{"status":"audio_too_short","message":"Audio must be at least 100ms"}}`,
			wantStatus:     http.StatusOK,
		},
		{
			name:           "code_takes_precedence_over_conflicting_status",
			upstreamStatus: http.StatusBadRequest,
			upstreamBody:   `{"detail":{"code":"invalid_parameters","status":"audio_too_short","message":"Invalid parameters"}}`,
			wantStatus:     http.StatusBadRequest,
		},
		{
			name:           "message_mentioning_audio_too_short_keeps_400",
			upstreamStatus: http.StatusBadRequest,
			upstreamBody:   `{"detail":{"code":"invalid_parameters","message":"Invalid model_id: audio_too_short"}}`,
			wantStatus:     http.StatusBadRequest,
		},
		{
			name:           "non_400_not_swallowed",
			upstreamStatus: http.StatusUnprocessableEntity,
			upstreamBody:   `{"detail":{"code":"audio_too_short","message":"Audio must be at least 100ms"}}`,
			wantStatus:     http.StatusUnprocessableEntity,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: tc.upstreamStatus,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(tc.upstreamBody)),
				}, nil
			})

			p := newProxy(testConfig(), transport)
			body, ct := makeMultipartUpload(t, "tap.webm", []byte("tiny"), map[string]string{"model": "scribe_v3"})
			req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
			req.Header.Set("Content-Type", ct)
			req.Header.Set("Authorization", "Bearer sk_test")
			rec := httptest.NewRecorder()
			p.routes().ServeHTTP(rec, req)

			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body = %s", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if tc.wantStatus == http.StatusOK {
				var out map[string]string
				if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
					t.Fatalf("unmarshal response: %v", err)
				}
				if out["text"] != "" {
					t.Fatalf("text = %q, want empty string", out["text"])
				}
			}
		})
	}
}

func TestElevenLabsSilenceMarkerAndVerboseJSON(t *testing.T) {
	t.Run("pause_filtered_to_empty", func(t *testing.T) {
		for _, rawText := range []string{"  [pause]  ", "[Pause]"} {
			transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(fmt.Sprintf(`{"text":%q,"language_code":"en"}`, rawText))),
				}, nil
			})

			p := newProxy(testConfig(), transport)
			body, ct := makeMultipartUpload(t, "silence.webm", []byte("silence"), map[string]string{"model": "scribe_v3"})
			req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
			req.Header.Set("Content-Type", ct)
			req.Header.Set("Authorization", "Bearer sk_test")
			rec := httptest.NewRecorder()
			p.routes().ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("rawText=%q status = %d", rawText, rec.Code)
			}
			var out map[string]string
			_ = json.Unmarshal(rec.Body.Bytes(), &out)
			if out["text"] != "" {
				t.Fatalf("rawText=%q text = %q, want empty string", rawText, out["text"])
			}
		}
	})

	t.Run("verbose_json_silence_returns_empty_words_array", func(t *testing.T) {
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body: io.NopCloser(strings.NewReader(
					`{"text":" [pause] ","language_code":"en","words":[{"text":"[pause]","start":0.0,"end":0.35}]}`,
				)),
			}, nil
		})

		p := newProxy(testConfig(), transport)
		body, ct := makeMultipartUpload(t, "silence.webm", []byte("silence"), map[string]string{
			"model":           "scribe_v3",
			"response_format": "verbose_json",
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
		req.Header.Set("Content-Type", ct)
		req.Header.Set("Authorization", "Bearer sk_test")
		rec := httptest.NewRecorder()
		p.routes().ServeHTTP(rec, req)

		var out struct {
			Text  string `json:"text"`
			Words []any  `json:"words"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("unmarshal response: %v", err)
		}
		if out.Text != "" || out.Words == nil || len(out.Words) != 0 {
			t.Fatalf("got text=%q words=%#v, want empty text and []", out.Text, out.Words)
		}
	})

	t.Run("verbose_json_normal_speech_preserves_words", func(t *testing.T) {
		transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body: io.NopCloser(strings.NewReader(
					`{"text":"hello world","language_code":"en","words":[{"text":"hello","start":0.1,"end":0.4}]}`,
				)),
			}, nil
		})

		p := newProxy(testConfig(), transport)
		body, ct := makeMultipartUpload(t, "speech.webm", []byte("speech"), map[string]string{
			"model":           "scribe_v3",
			"response_format": "verbose_json",
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
		req.Header.Set("Content-Type", ct)
		req.Header.Set("Authorization", "Bearer sk_test")
		rec := httptest.NewRecorder()
		p.routes().ServeHTTP(rec, req)

		var out struct {
			Text  string           `json:"text"`
			Words []map[string]any `json:"words"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("unmarshal response: %v", err)
		}
		wantWords := []map[string]any{{"text": "hello", "start": 0.1, "end": 0.4}}
		if out.Text != "hello world" || !reflect.DeepEqual(out.Words, wantWords) {
			t.Fatalf("got text=%q words=%#v", out.Text, out.Words)
		}
	})
}

func TestElevenLabsKeytermErrorIsPassedThroughWithoutRetry(t *testing.T) {
	const upstreamErr = `{"detail":{"param":"keyterms","message":"Some keyword contains invalid characters"}}`
	calls := 0
	transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		return &http.Response{
			StatusCode: http.StatusBadRequest,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(upstreamErr)),
		}, nil
	})

	p := newProxy(testConfig(), transport)
	body, ct := makeMultipartUpload(t, "clip.webm", []byte("audio"), map[string]string{
		"model":  "scribe_v3",
		"prompt": "OpenWhispr, Scribe v3",
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Authorization", "Bearer sk_test")
	rec := httptest.NewRecorder()
	p.routes().ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", rec.Code)
	}
	if calls != 1 {
		t.Fatalf("calls = %d, want 1 (should not silently retry)", calls)
	}
	var out struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("unmarshal error response: %v", err)
	}
	if out.Error.Message != upstreamErr {
		t.Fatalf("error.message = %q, want %q", out.Error.Message, upstreamErr)
	}
}
