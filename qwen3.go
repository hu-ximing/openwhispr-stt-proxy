package main

import (
	"bufio"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed qwen3_worker.py
var qwen3WorkerScript string

const (
	qwen3MaxLineBytes       = 10 << 20 // 10 MiB
	qwen3ShutdownGrace      = 3 * time.Second
	qwen3DefaultStartupWait = 120 * time.Second
)

var qwen3PlatformSupported = func() bool {
	return runtime.GOOS == "darwin"
}

type qwen3WorkerRequest struct {
	AudioPath   string  `json:"audio_path"`
	Language    string  `json:"language,omitempty"`
	Context     string  `json:"context,omitempty"`
	Temperature float64 `json:"temperature,omitempty"`
}

type qwen3WorkerResponse struct {
	Type     string  `json:"type,omitempty"`
	Model    string  `json:"model,omitempty"`
	LoadMs   int64   `json:"load_ms,omitempty"`
	OK       bool    `json:"ok"`
	Text     string  `json:"text"`
	Language string  `json:"language"`
	Duration float64 `json:"duration"`
	Error    string  `json:"error,omitempty"`
}

type qwen3LineResult struct {
	line []byte
	err  error
}

type qwen3Worker struct {
	dir   string
	model string
	cmd   *exec.Cmd
	stdin io.WriteCloser
	lines <-chan qwen3LineResult
	done  <-chan struct{}
}

func (w *qwen3Worker) isDead() bool {
	select {
	case <-w.done:
		return true
	default:
		return false
	}
}

func (w *qwen3Worker) stop() {
	if w == nil {
		return
	}
	if w.stdin != nil {
		_ = w.stdin.Close()
	}
	select {
	case <-w.done:
		return
	case <-time.After(qwen3ShutdownGrace):
	}
	if w.cmd != nil && w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
	}
	<-w.done
}

type qwen3WorkerManager struct {
	mu          sync.Mutex
	worker      *qwen3Worker
	idleTimer   *time.Timer
	idleGen     uint64
	startWorker func(dir, model string) (*qwen3Worker, error)
}

func newQwen3WorkerManager() *qwen3WorkerManager {
	return &qwen3WorkerManager{
		startWorker: startQwen3WorkerProcess,
	}
}

func (m *qwen3WorkerManager) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cancelIdleTimerLocked()
	m.stopWorkerLocked("shutdown")
}

func (m *qwen3WorkerManager) cancelIdleTimerLocked() {
	m.idleGen++
	if m.idleTimer != nil {
		m.idleTimer.Stop()
		m.idleTimer = nil
	}
}

func (m *qwen3WorkerManager) resetIdleTimerLocked(idleTimeout time.Duration) {
	m.cancelIdleTimerLocked()
	if idleTimeout <= 0 || m.worker == nil {
		return
	}
	gen := m.idleGen
	m.idleTimer = time.AfterFunc(idleTimeout, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		if m.idleGen != gen || m.worker == nil {
			return
		}
		log.Printf("Unloading idle Qwen3-ASR worker after %s", idleTimeout)
		m.stopWorkerLocked("idle timeout")
	})
}

func (m *qwen3WorkerManager) stopWorkerLocked(reason string) {
	if m.worker == nil {
		return
	}
	w := m.worker
	m.worker = nil
	log.Printf("Stopping Qwen3-ASR worker (model=%s, reason=%s)", w.model, reason)
	w.stop()
}

func (m *qwen3WorkerManager) ensureWorkerLocked(ctx context.Context, dir, model string) (*qwen3Worker, error) {
	if m.worker != nil {
		if m.worker.dir == dir && m.worker.model == model && !m.worker.isDead() {
			return m.worker, nil
		}
		m.stopWorkerLocked("config changed or exited")
	}

	w, err := m.startWorker(dir, model)
	if err != nil {
		return nil, err
	}

	startCtx, cancel := context.WithTimeout(ctx, qwen3DefaultStartupWait)
	defer cancel()

	lineRes, err := readWorkerLine(startCtx, w.lines)
	if err != nil {
		w.stop()
		return nil, fmt.Errorf("qwen3 worker startup failed: %w", err)
	}

	var ready qwen3WorkerResponse
	if err := json.Unmarshal(lineRes, &ready); err != nil {
		w.stop()
		return nil, fmt.Errorf("invalid qwen3 worker ready message %q: %w", string(lineRes), err)
	}
	if ready.Type != "ready" {
		w.stop()
		if ready.Error != "" {
			return nil, fmt.Errorf("qwen3 worker failed to initialize: %s", ready.Error)
		}
		return nil, fmt.Errorf("unexpected qwen3 worker startup message: %s", string(lineRes))
	}

	m.worker = w
	return w, nil
}

func (m *qwen3WorkerManager) Transcribe(
	ctx context.Context,
	dir, model string,
	idleTimeout time.Duration,
	req qwen3WorkerRequest,
) (qwen3WorkerResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return qwen3WorkerResponse{}, err
	}

	m.cancelIdleTimerLocked()
	defer func() {
		m.resetIdleTimerLocked(idleTimeout)
	}()

	payload, err := json.Marshal(req)
	if err != nil {
		return qwen3WorkerResponse{}, fmt.Errorf("encode qwen3 request: %w", err)
	}
	payload = append(payload, '\n')

	for attempt := 0; attempt < 2; attempt++ {
		w, err := m.ensureWorkerLocked(ctx, dir, model)
		if err != nil {
			return qwen3WorkerResponse{}, err
		}

		if _, err := w.stdin.Write(payload); err != nil {
			m.stopWorkerLocked("stdin write error")
			if attempt == 0 {
				continue
			}
			return qwen3WorkerResponse{}, fmt.Errorf("write to qwen3 worker: %w", err)
		}

		rawLine, err := readWorkerLine(ctx, w.lines)
		if err != nil {
			if ctx.Err() != nil {
				m.stopWorkerLocked("request canceled")
				return qwen3WorkerResponse{}, ctx.Err()
			}
			m.stopWorkerLocked("worker read error")
			if attempt == 0 && errors.Is(err, io.EOF) {
				continue
			}
			return qwen3WorkerResponse{}, fmt.Errorf("read from qwen3 worker: %w", err)
		}

		var resp qwen3WorkerResponse
		if err := json.Unmarshal(rawLine, &resp); err != nil {
			m.stopWorkerLocked("invalid worker JSON")
			return qwen3WorkerResponse{}, fmt.Errorf("decode qwen3 worker response: %w", err)
		}
		if !resp.OK {
			msg := strings.TrimSpace(resp.Error)
			if msg == "" {
				msg = "unknown qwen3 transcription error"
			}
			return qwen3WorkerResponse{}, errors.New(msg)
		}
		return resp, nil
	}

	return qwen3WorkerResponse{}, errors.New("qwen3 worker failed after retry")
}

func readWorkerLine(ctx context.Context, lines <-chan qwen3LineResult) ([]byte, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case res, ok := <-lines:
		if !ok {
			return nil, io.EOF
		}
		return res.line, res.err
	}
}

func startQwen3WorkerProcess(dir, model string) (*qwen3Worker, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("QWEN3_ASR_DIR is not configured")
	}
	pythonPath := filepath.Join(dir, ".venv", "bin", "python")
	if info, err := os.Stat(pythonPath); err != nil || info.IsDir() {
		return nil, fmt.Errorf("qwen3 python not found at %s (check QWEN3_ASR_DIR)", pythonPath)
	}

	cacheDir := filepath.Join(dir, "hf_cache")
	cmd := exec.Command(
		pythonPath,
		"-u",
		"-c", qwen3WorkerScript,
		"--model", model,
		"--cache-dir", cacheDir,
	)
	cmd.Dir = dir
	cmd.Env = append(
		os.Environ(),
		"PYTHONUNBUFFERED=1",
		"HF_HOME="+cacheDir,
		"HF_HUB_CACHE="+filepath.Join(cacheDir, "hub"),
	)

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("qwen3 stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("qwen3 stdout pipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("qwen3 stderr pipe: %w", err)
	}

	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("start qwen3 worker: %w", err)
	}

	log.Printf("Started Qwen3-ASR worker pid=%d (dir=%s, model=%s)", cmd.Process.Pid, dir, model)

	lines := make(chan qwen3LineResult, 8)
	go func() {
		defer close(lines)
		scanner := bufio.NewScanner(stdout)
		scanner.Buffer(make([]byte, 64*1024), qwen3MaxLineBytes)
		for scanner.Scan() {
			lineCopy := append([]byte(nil), scanner.Bytes()...)
			lines <- qwen3LineResult{line: lineCopy}
		}
		if err := scanner.Err(); err != nil {
			lines <- qwen3LineResult{err: err}
		}
	}()

	go func() {
		scanner := bufio.NewScanner(stderr)
		scanner.Buffer(make([]byte, 16*1024), 1<<20)
		for scanner.Scan() {
			log.Printf("qwen3-worker: %s", scanner.Text())
		}
	}()

	done := make(chan struct{})
	go func() {
		defer close(done)
		err := cmd.Wait()
		if err != nil {
			log.Printf("Qwen3-ASR worker exited with error: %v", err)
		} else {
			log.Printf("Qwen3-ASR worker exited cleanly")
		}
	}()

	return &qwen3Worker{
		dir:   dir,
		model: model,
		cmd:   cmd,
		stdin: stdin,
		lines: lines,
		done:  done,
	}, nil
}

func resolveQwen3Model(requestedModel string, cfg Config) string {
	trimmed := strings.TrimSpace(requestedModel)
	lower := strings.ToLower(trimmed)
	if lower == "" || lower == "qwen3-asr" || lower == "qwen3-asr-1.7b" {
		return cfg.Qwen3ASRModel
	}
	if lower == "qwen3-asr-0.6b" {
		return "mlx-community/Qwen3-ASR-0.6B-8bit"
	}
	return trimmed
}

func resolveQwen3Language(reqLang, cfgLang string) string {
	lang := strings.TrimSpace(cfgLang)
	if lang == "" {
		lang = strings.TrimSpace(reqLang)
	}
	if strings.EqualFold(lang, "auto") {
		return ""
	}
	return lang
}

func formatQwen3Context(keyterms []string) string {
	if len(keyterms) == 0 {
		return ""
	}
	return "Vocabulary: " + strings.Join(keyterms, ", ") + "."
}

func (p *Proxy) forwardQwen3(
	r *http.Request,
	cfg Config,
	req transcriptionRequest,
) (transcriptionResult, int, string, error) {
	if !qwen3PlatformSupported() {
		return transcriptionResult{}, http.StatusBadRequest,
			fmt.Sprintf("Model %q (local Qwen3-ASR MLX) is only supported on macOS.", req.model), nil
	}

	audioBytes := req.audioBytes
	audioFormat := detectAudioFormat(req.filename, req.contentType)

	// qwen3-asr-mlx natively reads PCM WAV and falls back to soundfile (which cannot
	// decode Chromium WebM/Opus). Convert any non-WAV audio to 16kHz mono PCM16 WAV.
	if audioFormat != "wav" {
		if p.toWAV == nil {
			return transcriptionResult{}, 0, "", fmt.Errorf("cannot decode %s audio without ffmpeg transcoder", audioFormat)
		}
		started := time.Now()
		wavBytes, err := p.toWAV(r.Context(), cfg.FFmpegPath, audioBytes, audioFormat)
		if err != nil {
			return transcriptionResult{}, 0, "", fmt.Errorf("transcode %s to wav for qwen3-asr: %w", audioFormat, err)
		}
		log.Printf(
			"Transcoded audio for %s: %s (%d bytes) -> wav (%d bytes) in %dms",
			req.model, audioFormat, len(audioBytes), len(wavBytes), time.Since(started).Milliseconds(),
		)
		audioBytes = wavBytes
	}

	tmpFile, err := os.CreateTemp("", "openwhispr-qwen3-*.wav")
	if err != nil {
		return transcriptionResult{}, 0, "", fmt.Errorf("create temp wav: %w", err)
	}
	tmpPath := tmpFile.Name()
	defer os.Remove(tmpPath)

	if _, err := tmpFile.Write(audioBytes); err != nil {
		_ = tmpFile.Close()
		return transcriptionResult{}, 0, "", fmt.Errorf("write temp wav: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return transcriptionResult{}, 0, "", fmt.Errorf("close temp wav: %w", err)
	}

	var temp float64
	if req.temperature != "" {
		if parsed, err := strconv.ParseFloat(req.temperature, 64); err == nil && parsed >= 0 {
			temp = parsed
		}
	}

	workerReq := qwen3WorkerRequest{
		AudioPath:   tmpPath,
		Language:    resolveQwen3Language(req.language, cfg.Qwen3ASRLanguage),
		Context:     formatQwen3Context(req.keyterms),
		Temperature: temp,
	}

	modelID := resolveQwen3Model(req.model, cfg)
	reqCtx := r.Context()
	if cfg.Qwen3ASRTimeout > 0 {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithTimeout(reqCtx, cfg.Qwen3ASRTimeout)
		defer cancel()
	}
	resp, err := p.qwen3.Transcribe(reqCtx, cfg.Qwen3ASRDir, modelID, cfg.Qwen3ASRIdleTimeout, workerReq)
	if err != nil {
		return transcriptionResult{}, 0, "", err
	}

	return transcriptionResult{
		text:         resp.Text,
		languageCode: resp.Language,
		words:        []any{},
	}, http.StatusOK, "", nil
}
