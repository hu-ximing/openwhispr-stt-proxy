package main

import (
	"bufio"
	"errors"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	defaultListenAddr           = "127.0.0.1:8765"
	defaultElevenLabsURL        = "https://api.elevenlabs.io/v1/speech-to-text"
	defaultElevenLabsModel      = "scribe_v3"
	defaultElevenLabsMaxTerms   = 100 // ElevenLabs accepts up to 1000, but >100 bills a 20s minimum per request.
	defaultOpenRouterURL        = "https://openrouter.ai/api/v1/audio/transcriptions"
	defaultOpenRouterMaxTerms   = 500
	defaultQwen3ASRModel        = "mlx-community/Qwen3-ASR-1.7B-8bit"
	defaultQwen3ASRMaxTerms     = 100
	defaultQwen3ASRIdleTimeout  = 10 * time.Minute
	defaultQwen3ASRTimeout      = 60 * time.Second
	defaultMaxUploadMemory      = 64 << 20 // 64 MiB
	defaultUpstreamTimeout      = 120 * time.Second
)

var modelAliases = map[string]string{
	"mai":            "microsoft/mai-transcribe-2.5",
	"qwen3":          "qwen3-asr",
	"qwen3-asr-1.7b": "qwen3-asr",
}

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
	ElevenLabsMaxKeyterms    int

	OpenRouterSTTURL   string
	OpenRouterAPIKey   string
	MAITranscribeStyle string
	FFmpegPath         string

	Qwen3ASRDir         string
	Qwen3ASRModel       string
	Qwen3ASRLanguage    string
	Qwen3ASRMaxKeyterms int
	Qwen3ASRIdleTimeout time.Duration
	Qwen3ASRTimeout     time.Duration
}

func defaultQwen3ASRDir() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, ".gemini", "antigravity", "scratch", "qwen3-asr")
}

func expandHomePath(p string) string {
	trimmed := strings.TrimSpace(p)
	if trimmed == "" || !strings.HasPrefix(trimmed, "~") {
		return trimmed
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return trimmed
	}
	if trimmed == "~" {
		return home
	}
	if strings.HasPrefix(trimmed, "~/") {
		return filepath.Join(home, trimmed[2:])
	}
	return trimmed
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
		if val, ok := lookup(key); ok && val != "" {
			return val
		}
		return fallback
	}

	// Allows an explicit empty value (e.g. ELEVENLABS_NUMBERS_FORMAT=) to disable a default.
	optStrOrDefault := func(key, fallback string) string {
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

	intOrDefault := func(key string, fallback, minVal, maxVal int) int {
		val, ok := lookup(key)
		if !ok || val == "" {
			return fallback
		}
		n, err := strconv.Atoi(val)
		if err != nil {
			return fallback
		}
		if n < minVal {
			return minVal
		}
		if n > maxVal {
			return maxVal
		}
		return n
	}

	durationOrDefault := func(key string, fallback time.Duration) time.Duration {
		val, ok := lookup(key)
		if !ok || val == "" {
			return fallback
		}
		if d, err := time.ParseDuration(val); err == nil {
			if d < 0 {
				return 0
			}
			return d
		}
		if secs, err := strconv.Atoi(val); err == nil {
			if secs <= 0 {
				return 0
			}
			return time.Duration(secs) * time.Second
		}
		return fallback
	}

	languageCode := optStrOrDefault("ELEVENLABS_LANGUAGE_CODE", "")
	var secondaryLangs []string
	if rawSec, ok := lookup("ELEVENLABS_SECONDARY_LANGUAGE_CODES"); ok {
		for _, code := range strings.Split(rawSec, ",") {
			if trimmed := strings.TrimSpace(code); trimmed != "" {
				secondaryLangs = append(secondaryLangs, trimmed)
			}
		}
	}
	if len(secondaryLangs) > 0 && languageCode == "" {
		log.Printf("WARN ELEVENLABS_SECONDARY_LANGUAGE_CODES is set without ELEVENLABS_LANGUAGE_CODE and will be ignored")
	}

	return Config{
		ListenAddr:               strOrDefault("LISTEN_ADDR", defaultListenAddr),
		ElevenLabsSTTURL:         strOrDefault("ELEVENLABS_STT_URL", defaultElevenLabsURL),
		ElevenLabsAPIKey:         optStrOrDefault("ELEVENLABS_API_KEY", ""),
		ElevenLabsDefaultModel:   strOrDefault("ELEVENLABS_DEFAULT_MODEL", defaultElevenLabsModel),
		ElevenLabsNumbersFormat:  optStrOrDefault("ELEVENLABS_NUMBERS_FORMAT", "digits"),
		ElevenLabsNoVerbatim:     boolOrDefault("ELEVENLABS_NO_VERBATIM", true),
		ElevenLabsTagAudioEvents: boolOrDefault("ELEVENLABS_TAG_AUDIO_EVENTS", false),
		ElevenLabsLanguageCode:   languageCode,
		ElevenLabsSecondaryLangs: secondaryLangs,
		ElevenLabsMaxKeyterms:    intOrDefault("ELEVENLABS_MAX_KEYTERMS", defaultElevenLabsMaxTerms, 0, 1000),

		OpenRouterSTTURL:   strOrDefault("OPENROUTER_STT_URL", defaultOpenRouterURL),
		OpenRouterAPIKey:   optStrOrDefault("OPENROUTER_API_KEY", ""),
		MAITranscribeStyle: optStrOrDefault("MAI_TRANSCRIBE_STYLE", "clean"),
		FFmpegPath:         optStrOrDefault("FFMPEG_PATH", ""),

		Qwen3ASRDir:         expandHomePath(strOrDefault("QWEN3_ASR_DIR", defaultQwen3ASRDir())),
		Qwen3ASRModel:       strOrDefault("QWEN3_ASR_MODEL", defaultQwen3ASRModel),
		Qwen3ASRLanguage:    optStrOrDefault("QWEN3_ASR_LANGUAGE", ""),
		Qwen3ASRMaxKeyterms: intOrDefault("QWEN3_ASR_MAX_KEYTERMS", defaultQwen3ASRMaxTerms, 0, 500),
		Qwen3ASRIdleTimeout: durationOrDefault("QWEN3_ASR_IDLE_TIMEOUT", defaultQwen3ASRIdleTimeout),
		Qwen3ASRTimeout:     durationOrDefault("QWEN3_ASR_TIMEOUT", defaultQwen3ASRTimeout),
	}
}
