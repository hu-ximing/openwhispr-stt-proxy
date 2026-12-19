package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func findTestFFmpeg() string {
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		return p
	}
	if runtime.GOOS == "darwin" {
		for _, candidate := range []string{"/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"} {
			if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
				return candidate
			}
		}
	}
	return ""
}

func generateFFmpegAudio(t testing.TB, args ...string) []byte {
	t.Helper()
	ffmpegBin := findTestFFmpeg()
	if ffmpegBin == "" {
		t.Skip("ffmpeg not installed")
	}
	outPath := filepath.Join(t.TempDir(), "out.bin")
	fullArgs := append([]string{"-hide_banner", "-loglevel", "error", "-y"}, args...)
	fullArgs = append(fullArgs, outPath)
	cmd := exec.Command(ffmpegBin, fullArgs...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg %v failed: %v (%s)", args, err, string(out))
	}
	b, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read ffmpeg output: %v", err)
	}
	return b
}

func referenceFFmpegToWAV(t testing.TB, inputBytes []byte, ext string) []byte {
	t.Helper()
	ffmpegBin := findTestFFmpeg()
	if ffmpegBin == "" {
		t.Skip("ffmpeg not installed")
	}
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in."+ext)
	outPath := filepath.Join(dir, "out.wav")
	if err := os.WriteFile(inPath, inputBytes, 0o600); err != nil {
		t.Fatalf("write temp input: %v", err)
	}
	cmd := exec.Command(
		ffmpegBin,
		"-hide_banner", "-loglevel", "error", "-y",
		"-i", inPath,
		"-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav",
		outPath,
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg reference transcode failed: %v (%s)", err, string(out))
	}
	wav, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read ffmpeg wav: %v", err)
	}
	return wav
}

func parseWAVPCM16(t *testing.T, wav []byte) (sampleRate int, channels int, samples []int16) {
	t.Helper()
	if len(wav) < 44 {
		t.Fatalf("wav too short: %d bytes", len(wav))
	}
	if string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		t.Fatalf("invalid RIFF/WAVE header")
	}
	// Walk chunks to support both our 44-byte header and ffmpeg's optional LIST/INFO chunks.
	pos := 12
	var data []byte
	for pos+8 <= len(wav) {
		chunkID := string(wav[pos : pos+4])
		chunkSize := int(binary.LittleEndian.Uint32(wav[pos+4 : pos+8]))
		pos += 8
		if pos+chunkSize > len(wav) {
			t.Fatalf("truncated chunk %q (size=%d, rem=%d)", chunkID, chunkSize, len(wav)-pos)
		}
		chunk := wav[pos : pos+chunkSize]
		pos += chunkSize
		if chunkSize%2 == 1 && pos < len(wav) {
			pos++
		}
		switch chunkID {
		case "fmt ":
			if len(chunk) < 16 {
				t.Fatalf("short fmt chunk: %d", len(chunk))
			}
			audioFmt := binary.LittleEndian.Uint16(chunk[0:2])
			if audioFmt != 1 {
				t.Fatalf("wav format = %d, want 1 (PCM)", audioFmt)
			}
			channels = int(binary.LittleEndian.Uint16(chunk[2:4]))
			sampleRate = int(binary.LittleEndian.Uint32(chunk[4:8]))
			bits := binary.LittleEndian.Uint16(chunk[14:16])
			if bits != 16 {
				t.Fatalf("bits per sample = %d, want 16", bits)
			}
		case "data":
			data = chunk
		}
	}
	if sampleRate == 0 || data == nil {
		t.Fatalf("missing fmt or data chunk in wav")
	}
	samples = make([]int16, len(data)/2)
	for i := range samples {
		samples[i] = int16(binary.LittleEndian.Uint16(data[i*2 : i*2+2]))
	}
	return sampleRate, channels, samples
}

func pcmRMS(samples []int16) float64 {
	if len(samples) == 0 {
		return 0
	}
	var sum float64
	for _, s := range samples {
		v := float64(s) / 32768.0
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(samples)))
}

// maxNormalizedCrossCorr returns the best normalized correlation across small sample lags
// (to tolerate minor sub-millisecond resampling/filter group-delay differences vs ffmpeg).
func maxNormalizedCrossCorr(a, b []int16, maxLag int) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if n <= maxLag*2 {
		return 0
	}
	best := -1.0
	for lag := -maxLag; lag <= maxLag; lag++ {
		var dot, na, nb float64
		start := maxLag
		end := n - maxLag
		for i := start; i < end; i++ {
			va := float64(a[i])
			vb := float64(b[i+lag])
			dot += va * vb
			na += va * va
			nb += vb * vb
		}
		if na == 0 || nb == 0 {
			continue
		}
		corr := dot / math.Sqrt(na*nb)
		if corr > best {
			best = corr
		}
	}
	return best
}

func TestDecodeWebMOpusMatchesFFmpegAcrossModes(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{
			name: "mono_silk_voip_16k",
			args: []string{"-f", "lavfi", "-i", "sine=frequency=440:duration=1.0", "-ac", "1", "-c:a", "libopus", "-application", "voip", "-b:a", "16k", "-f", "webm"},
		},
		{
			name: "mono_hybrid_32k",
			args: []string{"-f", "lavfi", "-i", "sine=frequency=523.25:duration=1.0", "-ac", "1", "-c:a", "libopus", "-application", "audio", "-b:a", "32k", "-f", "webm"},
		},
		{
			name: "stereo_celt_96k_downmix",
			args: []string{"-f", "lavfi", "-i", "sine=frequency=660:duration=1.0", "-ac", "2", "-c:a", "libopus", "-application", "audio", "-b:a", "96k", "-f", "webm"},
		},
		{
			name: "live_streaming_unknown_size_segment_and_clusters",
			args: []string{"-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", "-ac", "1", "-c:a", "libopus", "-b:a", "64k", "-live", "1", "-cluster_time_limit", "300", "-f", "webm"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			webmBytes := generateFFmpegAudio(t, tc.args...)

			pureWAV, err := decodeWebMOpusToWAV(webmBytes)
			if err != nil {
				t.Fatalf("decodeWebMOpusToWAV failed: %v", err)
			}

			ffWAV := referenceFFmpegToWAV(t, webmBytes, "webm")

			// Verify strict 44-byte WAV header integrity on pure-Go output.
			if len(pureWAV) < wavHeaderBytes {
				t.Fatalf("pure wav too short: %d", len(pureWAV))
			}
			riffSize := binary.LittleEndian.Uint32(pureWAV[4:8])
			dataSize := binary.LittleEndian.Uint32(pureWAV[40:44])
			if int(riffSize)+8 != len(pureWAV) || int(dataSize)+wavHeaderBytes != len(pureWAV) {
				t.Fatalf("wav header size mismatch: len=%d riffSize=%d dataSize=%d", len(pureWAV), riffSize, dataSize)
			}

			pureSR, pureCh, purePCM := parseWAVPCM16(t, pureWAV)
			ffSR, ffCh, ffPCM := parseWAVPCM16(t, ffWAV)
			if pureSR != 16000 || pureCh != 1 {
				t.Fatalf("pure wav format = %dHz %dch, want 16000Hz 1ch", pureSR, pureCh)
			}
			if ffSR != 16000 || ffCh != 1 {
				t.Fatalf("ffmpeg wav format = %dHz %dch, want 16000Hz 1ch", ffSR, ffCh)
			}

			// Duration should match closely (within 25ms = 400 samples, allowing container padding differences).
			diffSamples := len(purePCM) - len(ffPCM)
			if diffSamples < 0 {
				diffSamples = -diffSamples
			}
			if diffSamples > 400 {
				t.Fatalf("sample count mismatch: pure=%d vs ffmpeg=%d (diff=%d)", len(purePCM), len(ffPCM), diffSamples)
			}

			// RMS energy should be within 5% of ffmpeg output.
			pureRMS := pcmRMS(purePCM)
			ffRMS := pcmRMS(ffPCM)
			if pureRMS == 0 || math.Abs(pureRMS-ffRMS)/ffRMS > 0.05 {
				t.Fatalf("RMS mismatch: pure=%.4f vs ffmpeg=%.4f", pureRMS, ffRMS)
			}

			// Waveform cross-correlation should be near 1.0.
			corr := maxNormalizedCrossCorr(purePCM, ffPCM, 32)
			if corr < 0.98 {
				t.Fatalf("waveform correlation too low: %.4f (want >= 0.98)", corr)
			}
		})
	}
}

func TestTranscodeToWAVUsesPureGoWithoutFFmpeg(t *testing.T) {
	webmBytes := generateFFmpegAudio(
		t,
		"-f", "lavfi", "-i", "sine=frequency=440:duration=0.3",
		"-ac", "1", "-c:a", "libopus", "-b:a", "48k", "-f", "webm",
	)

	wavBytes, err := transcodeToWAV(webmBytes, "webm")
	if err != nil {
		t.Fatalf("transcodeToWAV failed: %v", err)
	}
	sr, ch, pcm := parseWAVPCM16(t, wavBytes)
	if sr != 16000 || ch != 1 || len(pcm) < 4000 {
		t.Fatalf("unexpected wav: %dHz %dch %d samples", sr, ch, len(pcm))
	}
}

func TestTranscodeToWAVRejectsUnsupportedFormats(t *testing.T) {
	if _, err := transcodeToWAV([]byte("fake-mp3-data"), "mp3"); err == nil {
		t.Fatalf("expected error for unsupported non-WebM format")
	}

	// Generate an EBML/Matroska container with FLAC audio (not Opus) and verify it is rejected cleanly.
	mkvFlac := generateFFmpegAudio(
		t,
		"-f", "lavfi", "-i", "sine=frequency=440:duration=0.3",
		"-ac", "1", "-c:a", "flac", "-f", "matroska",
	)
	if _, err := transcodeToWAV(mkvFlac, "webm"); err == nil {
		t.Fatalf("expected pure-Go Opus decoder to reject non-Opus Matroska container")
	}
}

func TestParseMatroskaBlockLacingModes(t *testing.T) {
	// Track 1 (VINT 0x81), timecode 0x0000, flags, then laced body.
	t.Run("xiph", func(t *testing.T) {
		// 3 frames: len 2 ("ab"), len 3 ("cde"), remaining 4 ("fghi").
		block := []byte{0x81, 0x00, 0x00, 0x02, 2, 2, 3, 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'}
		frames, ok, err := parseMatroskaBlock(block, 1)
		if err != nil || !ok || len(frames) != 3 {
			t.Fatalf("got frames=%v ok=%v err=%v", frames, ok, err)
		}
		if string(frames[0]) != "ab" || string(frames[1]) != "cde" || string(frames[2]) != "fghi" {
			t.Fatalf("unexpected xiph frames: %q", frames)
		}
	})

	t.Run("fixed", func(t *testing.T) {
		// 3 frames of 2 bytes each.
		block := []byte{0x81, 0x00, 0x00, 0x04, 2, 'a', 'b', 'c', 'd', 'e', 'f'}
		frames, ok, err := parseMatroskaBlock(block, 1)
		if err != nil || !ok || len(frames) != 3 {
			t.Fatalf("got frames=%v ok=%v err=%v", frames, ok, err)
		}
		if string(frames[0]) != "ab" || string(frames[1]) != "cd" || string(frames[2]) != "ef" {
			t.Fatalf("unexpected fixed frames: %q", frames)
		}
	})

	t.Run("ebml", func(t *testing.T) {
		// 3 frames: first=3 (0x83), delta=-1 (signed 1-byte bias 63 => 62 => 0x80|62 = 0xBE => size 2), last=4.
		block := []byte{0x81, 0x00, 0x00, 0x06, 2, 0x83, 0xBE, '1', '2', '3', '4', '5', '6', '7', '8', '9'}
		frames, ok, err := parseMatroskaBlock(block, 1)
		if err != nil || !ok || len(frames) != 3 {
			t.Fatalf("got frames=%v ok=%v err=%v", frames, ok, err)
		}
		if string(frames[0]) != "123" || string(frames[1]) != "45" || string(frames[2]) != "6789" {
			t.Fatalf("unexpected ebml frames: %q", frames)
		}
	})
}

func TestDecodeWebMOpusRejectsInvalidInputsWithoutPanic(t *testing.T) {
	badInputs := [][]byte{
		nil,
		{},
		[]byte("not webm"),
		{0x1A, 0x45, 0xDF, 0xA3},                         // truncated EBML header
		{0x1A, 0x45, 0xDF, 0xA3, 0x00},                   // invalid zero VINT
		{0x1A, 0x45, 0xDF, 0xA3, 0x81, 0x00, 0x18, 0x53}, // truncated Segment ID
		bytes.Repeat([]byte{0x1A, 0x45, 0xDF, 0xA3, 0x80}, 10),
	}
	for i, in := range badInputs {
		if _, err := decodeWebMOpusToWAV(in); err == nil {
			t.Fatalf("case %d: expected error for invalid input", i)
		}
	}
}

func TestDecodeWebMOpusSpeed5sClip(t *testing.T) {
	webmBytes := generateFFmpegAudio(
		t,
		"-f", "lavfi", "-i", "sine=frequency=440:duration=5.0",
		"-ac", "1", "-c:a", "libopus", "-b:a", "64k", "-f", "webm",
	)

	started := time.Now()
	wavBytes, err := decodeWebMOpusToWAV(webmBytes)
	elapsed := time.Since(started)
	if err != nil {
		t.Fatalf("decode 5s webm failed: %v", err)
	}
	t.Logf("pure-Go decoded 5s WebM/Opus (%d bytes -> %d bytes WAV) in %v", len(webmBytes), len(wavBytes), elapsed)
}

func BenchmarkDecodeWebMOpusToWAV5s(b *testing.B) {
	webmBytes := generateFFmpegAudio(
		b,
		"-f", "lavfi", "-i", "sine=frequency=440:duration=5.0",
		"-ac", "1", "-c:a", "libopus", "-b:a", "64k", "-f", "webm",
	)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := decodeWebMOpusToWAV(webmBytes); err != nil {
			b.Fatal(err)
		}
	}
}
