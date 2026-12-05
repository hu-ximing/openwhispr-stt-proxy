package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"log"
	"net/http"
	"strings"
	"time"
)

func (p *Proxy) forwardOpenRouter(
	r *http.Request,
	cfg Config,
	apiKey string,
	req transcriptionRequest,
) (transcriptionResult, int, string, error) {
	lowerModel := strings.ToLower(req.model)
	audioBytes := req.audioBytes
	audioFormat := detectAudioFormat(req.filename, req.contentType)

	// Azure MAI-Transcribe only accepts WAV/MP3/FLAC and rejects Chromium WebM/Opus
	// (which OpenWhispr sends in self-hosted mode and on history retries).
	// Convert any non-WAV audio to 16kHz mono PCM WAV first.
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
	// - microsoft/mai-transcribe-* (e.g. microsoft/mai-transcribe-2.5) uses provider.options.azure for phraseList & transcribeStyle.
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
