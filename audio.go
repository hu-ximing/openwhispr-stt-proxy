package main

import (
	"fmt"
	"path/filepath"
	"strings"
)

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

func isEBMLHeader(data []byte) bool {
	return len(data) >= 4 && data[0] == 0x1A && data[1] == 0x45 && data[2] == 0xDF && data[3] == 0xA3
}

func transcodeToWAV(audioBytes []byte, inputFormat string) ([]byte, error) {
	if strings.EqualFold(strings.TrimSpace(inputFormat), "webm") || isEBMLHeader(audioBytes) {
		return decodeWebMOpusToWAV(audioBytes)
	}
	return nil, fmt.Errorf("unsupported non-WAV audio format %q (only WebM/Opus decoding is supported)", inputFormat)
}
