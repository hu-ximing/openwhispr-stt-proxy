package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strings"
)

const elevenLabsSilenceMarker = "[pause]"

func (p *Proxy) forwardElevenLabs(
	r *http.Request,
	cfg Config,
	apiKey string,
	req transcriptionRequest,
) (transcriptionResult, int, string, error) {
	body, contentType, err := buildElevenLabsMultipartBody(cfg, req)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}

	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, cfg.ElevenLabsSTTURL, body)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}
	upReq.Header.Set("Content-Type", contentType)
	upReq.Header.Set("xi-api-key", apiKey)

	res, status, errBody, err := p.doUpstreamJSON(upReq)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}

	// Recordings shorter than 100ms (e.g. accidental hotkey tap) return 400 audio_too_short.
	// Normalize them into an OpenAI-compatible HTTP 200 empty transcript (with empty words
	// for verbose_json) rather than forwarding a raw 400 provider error.
	// Note: in OpenWhispr v1.12.1's self-hosted/custom path (src/helpers/audioManager.js,
	// processWithOpenAIAPI), an empty 200 transcript still throws "No text transcribed"
	// without code NO_SPEECH_DETECTED, which can trigger local Whisper fallback (when
	// allowLocalFallback is enabled) and report a Transcription Error unless the client
	// classifies empty self-hosted responses as silence.
	if status == http.StatusBadRequest && isElevenLabsAudioTooShort(errBody) {
		log.Printf("INFO ElevenLabs refused audio as too short (%d bytes); returning empty transcript", len(req.audioBytes))
		return transcriptionResult{text: "", words: []any{}}, http.StatusOK, "", nil
	}

	if status != http.StatusOK {
		return transcriptionResult{}, status, errBody, nil
	}

	res = normalizeElevenLabsResult(res)
	return res, http.StatusOK, "", nil
}

func buildElevenLabsMultipartBody(
	cfg Config,
	req transcriptionRequest,
) (*bytes.Buffer, string, error) {
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)

	partHeader := make(textproto.MIMEHeader)
	partHeader.Set(
		"Content-Disposition",
		fmt.Sprintf(`form-data; name="file"; filename="%s"`, escapeQuotes(req.filename)),
	)
	partHeader.Set("Content-Type", req.contentType)
	filePart, err := writer.CreatePart(partHeader)
	if err != nil {
		return nil, "", err
	}
	if _, err := filePart.Write(req.audioBytes); err != nil {
		return nil, "", err
	}

	writeField := func(k, v string) error {
		return writer.WriteField(k, v)
	}
	if err := writeField("model_id", req.model); err != nil {
		return nil, "", err
	}
	if err := writeField("no_verbatim", boolStr(cfg.ElevenLabsNoVerbatim)); err != nil {
		return nil, "", err
	}
	if err := writeField("tag_audio_events", boolStr(cfg.ElevenLabsTagAudioEvents)); err != nil {
		return nil, "", err
	}
	// Omit word timestamps unless the caller asked for verbose_json to keep payloads small.
	if req.responseFormat != "verbose_json" {
		if err := writeField("timestamps_granularity", "none"); err != nil {
			return nil, "", err
		}
	}
	if cfg.ElevenLabsNumbersFormat != "" && req.model == "scribe_v3" {
		if err := writeField("numbers_format", cfg.ElevenLabsNumbersFormat); err != nil {
			return nil, "", err
		}
	}
	// language_code & secondary_language_codes remain empty by default unless explicitly configured via .env.
	if cfg.ElevenLabsLanguageCode != "" {
		if err := writeField("language_code", cfg.ElevenLabsLanguageCode); err != nil {
			return nil, "", err
		}
		if req.model == "scribe_v3" {
			for _, sec := range cfg.ElevenLabsSecondaryLangs {
				if err := writeField("secondary_language_codes", sec); err != nil {
					return nil, "", err
				}
			}
		}
	}
	if req.temperature != "" {
		if err := writeField("temperature", req.temperature); err != nil {
			return nil, "", err
		}
	}
	for _, term := range req.keyterms {
		if err := writeField("keyterms", term); err != nil {
			return nil, "", err
		}
	}

	if err := writer.Close(); err != nil {
		return nil, "", err
	}
	return &body, writer.FormDataContentType(), nil
}

func normalizeElevenLabsResult(res transcriptionResult) transcriptionResult {
	trimmed := strings.TrimSpace(res.text)
	if trimmed == "" || strings.EqualFold(trimmed, elevenLabsSilenceMarker) {
		res.text = ""
		res.words = []any{}
	}
	return res
}

func isElevenLabsAudioTooShort(errorBody string) bool {
	var envelope struct {
		Detail struct {
			Code   string `json:"code"`
			Status string `json:"status"`
		} `json:"detail"`
	}
	if err := json.Unmarshal([]byte(errorBody), &envelope); err != nil {
		return false
	}
	if code := strings.TrimSpace(envelope.Detail.Code); code != "" {
		return code == "audio_too_short"
	}
	return strings.TrimSpace(envelope.Detail.Status) == "audio_too_short"
}
