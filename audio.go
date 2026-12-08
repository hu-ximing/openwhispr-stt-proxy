package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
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

func resolveFFmpegPath(configured string) string {
	if configured != "" {
		return configured
	}
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		return p
	}
	// macOS launchd runs with a minimal PATH that excludes Homebrew directories.
	if runtime.GOOS == "darwin" {
		for _, candidate := range []string{"/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"} {
			if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
				return candidate
			}
		}
	}
	return ""
}

func isEBMLHeader(data []byte) bool {
	return len(data) >= 4 && data[0] == 0x1A && data[1] == 0x45 && data[2] == 0xDF && data[3] == 0xA3
}

func transcodeToWAV(ctx context.Context, ffmpegPath string, audioBytes []byte, inputFormat string) ([]byte, error) {
	if strings.EqualFold(strings.TrimSpace(inputFormat), "webm") || isEBMLHeader(audioBytes) {
		wavBytes, err := decodeWebMOpusToWAV(audioBytes)
		if err == nil {
			return wavBytes, nil
		}
		log.Printf("INFO pure-Go WebM/Opus decode failed (%v); falling back to ffmpeg", err)
		ffWav, ffErr := transcodeToWAVWithFFmpeg(ctx, ffmpegPath, audioBytes, inputFormat)
		if ffErr != nil {
			return nil, fmt.Errorf("pure-Go webm/opus decode failed (%v); ffmpeg fallback failed: %w", err, ffErr)
		}
		return ffWav, nil
	}

	return transcodeToWAVWithFFmpeg(ctx, ffmpegPath, audioBytes, inputFormat)
}

func transcodeToWAVWithFFmpeg(ctx context.Context, ffmpegPath string, audioBytes []byte, inputFormat string) ([]byte, error) {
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
