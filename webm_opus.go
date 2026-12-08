package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/darui3018823/opus"
)

const (
	wavTargetSampleRate = opus.SampleRate16kHz // 16000 Hz
	wavTargetChannels   = 1
	wavBitsPerSample    = 16
	wavHeaderBytes      = 44

	// Maximum Opus packet duration is 120ms = 1920 samples at 16kHz.
	opusMaxSamples16k = wavTargetSampleRate * 120 / 1000

	// EBML / Matroska / WebM element IDs.
	ebmlIDHeader         = 0x1A45DFA3
	ebmlIDSegment        = 0x18538067
	ebmlIDSeekHead       = 0x114D9B74
	ebmlIDInfo           = 0x1549A966
	ebmlIDTracks         = 0x1654AE6B
	ebmlIDTrackEntry     = 0xAE
	ebmlIDTrackNumber    = 0xD7
	ebmlIDTrackType      = 0x83
	ebmlIDCodecID        = 0x86
	ebmlIDCodecPrivate   = 0x63A2
	ebmlIDCodecDelay     = 0x56AA
	ebmlIDCluster        = 0x1F43B675
	ebmlIDSimpleBlock    = 0xA3
	ebmlIDBlockGroup     = 0xA0
	ebmlIDBlock          = 0xA1
	ebmlIDDiscardPadding = 0x75A2
	ebmlIDCues           = 0x1C53BB6B
	ebmlIDAttachments    = 0x1941A469
	ebmlIDChapters       = 0x1043A770
	ebmlIDTags           = 0x1254C367
)

type webmOpusTrack struct {
	number       uint64
	codecID      string
	codecDelayNs uint64
	preSkip48k   uint16
	outputGainQ8 int16
	channels     uint8
	mappingFam   uint8
}

type webmOpusBlock struct {
	packets          [][]byte
	discardPaddingNs int64
}

type webmOpusStream struct {
	track  webmOpusTrack
	blocks []webmOpusBlock
}

// decodeWebMOpusToWAV demuxes a WebM/Matroska Opus stream and decodes it in-process
// to a 16kHz mono 16-bit PCM WAV byte slice without spawning ffmpeg.
func decodeWebMOpusToWAV(data []byte) ([]byte, error) {
	stream, err := parseWebMOpus(data)
	if err != nil {
		return nil, err
	}

	dec, err := opus.NewDecoder(wavTargetSampleRate, wavTargetChannels)
	if err != nil {
		return nil, fmt.Errorf("create opus decoder: %w", err)
	}
	if stream.track.outputGainQ8 != 0 {
		if err := dec.SetGain(int(stream.track.outputGainQ8)); err != nil {
			return nil, fmt.Errorf("set opus output gain: %w", err)
		}
	}

	// Pre-allocate PCM buffer sized for a typical short voice clip (~4s = 64k samples).
	pcm := make([]int16, 0, len(stream.blocks)*320)
	frameBuf := make([]int16, opusMaxSamples16k)

	for _, blk := range stream.blocks {
		blockStart := len(pcm)
		for _, pkt := range blk.packets {
			if len(pkt) == 0 {
				continue
			}
			n, err := dec.Decode(pkt, frameBuf)
			if err != nil {
				return nil, fmt.Errorf("decode opus packet: %w", err)
			}
			pcm = append(pcm, frameBuf[:n]...)
		}
		if blk.discardPaddingNs > 0 {
			discardSamples := nsToSamples(blk.discardPaddingNs, wavTargetSampleRate)
			blockLen := len(pcm) - blockStart
			if discardSamples >= blockLen {
				pcm = pcm[:blockStart]
			} else if discardSamples > 0 {
				pcm = pcm[:len(pcm)-discardSamples]
			}
		}
	}

	preSkipSamples := computePreSkip16k(stream.track)
	if preSkipSamples > 0 {
		if preSkipSamples >= len(pcm) {
			pcm = pcm[:0]
		} else {
			pcm = pcm[preSkipSamples:]
		}
	}

	if len(pcm) == 0 {
		return nil, errors.New("webm/opus stream decoded to zero audio samples")
	}

	return encodePCM16WAV(pcm, wavTargetSampleRate, wavTargetChannels)
}

func computePreSkip16k(t webmOpusTrack) int {
	if t.codecDelayNs > 0 {
		return nsToSamples(int64(t.codecDelayNs), wavTargetSampleRate)
	}
	if t.preSkip48k > 0 {
		// Opus PreSkip is defined in 48kHz samples; round to nearest 16kHz sample.
		return (int(t.preSkip48k) + 1) / 3
	}
	return 0
}

func nsToSamples(ns int64, sampleRate int) int {
	if ns <= 0 {
		return 0
	}
	return int((ns*int64(sampleRate) + 500_000_000) / 1_000_000_000)
}

func encodePCM16WAV(pcm []int16, sampleRate, channels int) ([]byte, error) {
	dataSize64 := uint64(len(pcm)) * 2
	if dataSize64 > math.MaxUint32-36 {
		return nil, errors.New("decoded pcm exceeds wav 4GiB limit")
	}
	dataSize := uint32(dataSize64)
	byteRate := uint32(sampleRate * channels * (wavBitsPerSample / 8))
	blockAlign := uint16(channels * (wavBitsPerSample / 8))

	out := make([]byte, wavHeaderBytes+int(dataSize))
	copy(out[0:4], "RIFF")
	binary.LittleEndian.PutUint32(out[4:8], 36+dataSize)
	copy(out[8:12], "WAVE")
	copy(out[12:16], "fmt ")
	binary.LittleEndian.PutUint32(out[16:20], 16) // PCM fmt chunk size
	binary.LittleEndian.PutUint16(out[20:22], 1)  // PCM format
	binary.LittleEndian.PutUint16(out[22:24], uint16(channels))
	binary.LittleEndian.PutUint32(out[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(out[28:32], byteRate)
	binary.LittleEndian.PutUint16(out[32:34], blockAlign)
	binary.LittleEndian.PutUint16(out[34:36], wavBitsPerSample)
	copy(out[36:40], "data")
	binary.LittleEndian.PutUint32(out[40:44], dataSize)

	off := wavHeaderBytes
	for _, s := range pcm {
		binary.LittleEndian.PutUint16(out[off:off+2], uint16(s))
		off += 2
	}
	return out, nil
}

func parseWebMOpus(data []byte) (webmOpusStream, error) {
	if len(data) < 4 || data[0] != 0x1A || data[1] != 0x45 || data[2] != 0xDF || data[3] != 0xA3 {
		return webmOpusStream{}, errors.New("not an EBML/WebM stream")
	}

	var (
		stream        webmOpusStream
		sawSegment    bool
		sawTracks     bool
		foundOpus     bool
		pos           int
	)

	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			return webmOpusStream{}, fmt.Errorf("read top-level EBML element at %d: %w", pos, err)
		}
		payloadStart := pos + headerLen

		if id == ebmlIDSegment {
			sawSegment = true
			end := len(data)
			if !unknownSize {
				if uint64(len(data)-payloadStart) < size {
					end = len(data)
				} else {
					end = payloadStart + int(size)
				}
			}
			if err := parseSegment(data[payloadStart:end], &stream, &sawTracks, &foundOpus); err != nil {
				return webmOpusStream{}, err
			}
			pos = end
			continue
		}

		if unknownSize {
			return webmOpusStream{}, fmt.Errorf("unexpected unknown-size element 0x%X outside Segment", id)
		}
		if uint64(len(data)-payloadStart) < size {
			return webmOpusStream{}, fmt.Errorf("truncated EBML element 0x%X", id)
		}
		pos = payloadStart + int(size)
	}

	if !sawSegment {
		return webmOpusStream{}, errors.New("missing WebM Segment")
	}
	if sawTracks && !foundOpus {
		return webmOpusStream{}, errors.New("WebM has no A_OPUS audio track")
	}
	if len(stream.blocks) == 0 {
		return webmOpusStream{}, errors.New("WebM contains no Opus audio blocks")
	}
	return stream, nil
}

func parseSegment(seg []byte, stream *webmOpusStream, sawTracks, foundOpus *bool) error {
	pos := 0
	for pos < len(seg) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(seg[pos:])
		if err != nil {
			// Tolerate trailing truncated bytes if we already extracted audio blocks.
			if len(stream.blocks) > 0 {
				return nil
			}
			return fmt.Errorf("read Segment child at %d: %w", pos, err)
		}

		// A new EBML header or Segment terminates an unknown-size Segment.
		if id == ebmlIDHeader || id == ebmlIDSegment {
			return nil
		}

		payloadStart := pos + headerLen
		switch id {
		case ebmlIDTracks:
			if unknownSize {
				return errors.New("unsupported unknown-size Tracks element")
			}
			if uint64(len(seg)-payloadStart) < size {
				return errors.New("truncated Tracks element")
			}
			*sawTracks = true
			if track, ok, err := parseTracks(seg[payloadStart : payloadStart+int(size)]); err != nil {
				return err
			} else if ok {
				stream.track = track
				*foundOpus = true
			}
			pos = payloadStart + int(size)

		case ebmlIDCluster:
			if *sawTracks && !*foundOpus {
				return errors.New("WebM audio track is not A_OPUS")
			}
			targetTrack := stream.track.number
			if !unknownSize {
				end := len(seg)
				if uint64(len(seg)-payloadStart) >= size {
					end = payloadStart + int(size)
				}
				if err := parseCluster(seg[payloadStart:end], targetTrack, &stream.blocks); err != nil {
					return err
				}
				pos = end
			} else {
				consumed, err := parseUnknownSizeCluster(seg[payloadStart:], targetTrack, &stream.blocks)
				if err != nil {
					return err
				}
				pos = payloadStart + consumed
			}

		default:
			if unknownSize {
				// Stop scanning an unknown-size non-Cluster sibling cleanly.
				return nil
			}
			if uint64(len(seg)-payloadStart) < size {
				if len(stream.blocks) > 0 {
					return nil
				}
				return fmt.Errorf("truncated Segment element 0x%X", id)
			}
			pos = payloadStart + int(size)
		}
	}
	return nil
}

func parseTracks(data []byte) (webmOpusTrack, bool, error) {
	pos := 0
	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			return webmOpusTrack{}, false, fmt.Errorf("read Tracks child: %w", err)
		}
		payloadStart := pos + headerLen
		if unknownSize || uint64(len(data)-payloadStart) < size {
			return webmOpusTrack{}, false, errors.New("invalid TrackEntry size")
		}
		payload := data[payloadStart : payloadStart+int(size)]
		pos = payloadStart + int(size)

		if id != ebmlIDTrackEntry {
			continue
		}
		track, err := parseTrackEntry(payload)
		if err != nil {
			return webmOpusTrack{}, false, err
		}
		if strings.EqualFold(track.codecID, "A_OPUS") {
			if track.mappingFam != 0 || track.channels > 2 {
				return webmOpusTrack{}, false, fmt.Errorf(
					"unsupported Opus channel layout (channels=%d, mapping_family=%d)",
					track.channels, track.mappingFam,
				)
			}
			return track, true, nil
		}
	}
	return webmOpusTrack{}, false, nil
}

func parseTrackEntry(data []byte) (webmOpusTrack, error) {
	var (
		track     webmOpusTrack
		trackType uint64
	)
	pos := 0
	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			return webmOpusTrack{}, fmt.Errorf("read TrackEntry child: %w", err)
		}
		payloadStart := pos + headerLen
		if unknownSize || uint64(len(data)-payloadStart) < size {
			return webmOpusTrack{}, errors.New("truncated TrackEntry child")
		}
		payload := data[payloadStart : payloadStart+int(size)]
		pos = payloadStart + int(size)

		switch id {
		case ebmlIDTrackNumber:
			track.number = readBigEndianUint(payload)
		case ebmlIDTrackType:
			trackType = readBigEndianUint(payload)
		case ebmlIDCodecID:
			track.codecID = strings.TrimRight(string(payload), "\x00")
		case ebmlIDCodecDelay:
			track.codecDelayNs = readBigEndianUint(payload)
		case ebmlIDCodecPrivate:
			parseOpusHead(payload, &track)
		}
	}
	// If TrackType is explicitly specified and is not audio (2), clear CodecID so it won't match.
	if trackType != 0 && trackType != 2 {
		track.codecID = ""
	}
	return track, nil
}

// parseOpusHead extracts PreSkip, OutputGain, Channels, and MappingFamily from an RFC 7845 OpusHead.
func parseOpusHead(priv []byte, track *webmOpusTrack) {
	if len(priv) < 19 || !bytes.Equal(priv[:8], []byte("OpusHead")) {
		return
	}
	track.channels = priv[9]
	track.preSkip48k = binary.LittleEndian.Uint16(priv[10:12])
	track.outputGainQ8 = int16(binary.LittleEndian.Uint16(priv[16:18]))
	track.mappingFam = priv[18]
}

func parseCluster(data []byte, targetTrack uint64, blocks *[]webmOpusBlock) error {
	pos := 0
	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			if len(*blocks) > 0 {
				return nil
			}
			return fmt.Errorf("read Cluster child: %w", err)
		}
		payloadStart := pos + headerLen
		if unknownSize || uint64(len(data)-payloadStart) < size {
			if len(*blocks) > 0 {
				return nil
			}
			return fmt.Errorf("truncated Cluster child 0x%X", id)
		}
		payload := data[payloadStart : payloadStart+int(size)]
		pos = payloadStart + int(size)

		if err := handleClusterChild(id, payload, targetTrack, blocks); err != nil {
			return err
		}
	}
	return nil
}

func parseUnknownSizeCluster(data []byte, targetTrack uint64, blocks *[]webmOpusBlock) (int, error) {
	pos := 0
	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			if len(*blocks) > 0 {
				return len(data), nil
			}
			return pos, fmt.Errorf("read streaming Cluster child: %w", err)
		}
		if isSegmentLevelElement(id) {
			return pos, nil
		}
		payloadStart := pos + headerLen
		if unknownSize || uint64(len(data)-payloadStart) < size {
			if len(*blocks) > 0 {
				return len(data), nil
			}
			return pos, fmt.Errorf("truncated streaming Cluster child 0x%X", id)
		}
		payload := data[payloadStart : payloadStart+int(size)]
		pos = payloadStart + int(size)

		if err := handleClusterChild(id, payload, targetTrack, blocks); err != nil {
			return pos, err
		}
	}
	return pos, nil
}

func isSegmentLevelElement(id uint32) bool {
	switch id {
	case ebmlIDHeader, ebmlIDSegment, ebmlIDSeekHead, ebmlIDInfo, ebmlIDTracks,
		ebmlIDCluster, ebmlIDCues, ebmlIDAttachments, ebmlIDChapters, ebmlIDTags:
		return true
	default:
		return false
	}
}

func handleClusterChild(id uint32, payload []byte, targetTrack uint64, blocks *[]webmOpusBlock) error {
	switch id {
	case ebmlIDSimpleBlock:
		packets, ok, err := parseMatroskaBlock(payload, targetTrack)
		if err != nil {
			return err
		}
		if ok && len(packets) > 0 {
			*blocks = append(*blocks, webmOpusBlock{packets: packets})
		}
	case ebmlIDBlockGroup:
		blk, ok, err := parseBlockGroup(payload, targetTrack)
		if err != nil {
			return err
		}
		if ok && len(blk.packets) > 0 {
			*blocks = append(*blocks, blk)
		}
	}
	return nil
}

func parseBlockGroup(data []byte, targetTrack uint64) (webmOpusBlock, bool, error) {
	var (
		blk      webmOpusBlock
		hasBlock bool
	)
	pos := 0
	for pos < len(data) {
		id, size, unknownSize, headerLen, err := readEBMLElementHeader(data[pos:])
		if err != nil {
			return webmOpusBlock{}, false, fmt.Errorf("read BlockGroup child: %w", err)
		}
		payloadStart := pos + headerLen
		if unknownSize || uint64(len(data)-payloadStart) < size {
			return webmOpusBlock{}, false, errors.New("truncated BlockGroup child")
		}
		payload := data[payloadStart : payloadStart+int(size)]
		pos = payloadStart + int(size)

		switch id {
		case ebmlIDBlock:
			packets, ok, err := parseMatroskaBlock(payload, targetTrack)
			if err != nil {
				return webmOpusBlock{}, false, err
			}
			if ok {
				blk.packets = packets
				hasBlock = true
			}
		case ebmlIDDiscardPadding:
			blk.discardPaddingNs = readBigEndianInt(payload)
		}
	}
	return blk, hasBlock, nil
}

func parseMatroskaBlock(data []byte, targetTrack uint64) ([][]byte, bool, error) {
	trackNum, _, n, err := readVINT(data)
	if err != nil {
		return nil, false, fmt.Errorf("read block track number: %w", err)
	}
	if len(data) < n+3 {
		return nil, false, errors.New("truncated Matroska block header")
	}
	if targetTrack != 0 && trackNum != targetTrack {
		return nil, false, nil
	}

	// Bytes [n : n+2] are relative int16 timecode; byte [n+2] is flags.
	flags := data[n+2]
	lacing := (flags >> 1) & 0x03
	body := data[n+3:]

	switch lacing {
	case 0: // No lacing
		if len(body) == 0 {
			return nil, true, nil
		}
		return [][]byte{body}, true, nil

	case 1: // Xiph lacing
		return parseXiphLacing(body)

	case 2: // Fixed-size lacing
		return parseFixedLacing(body)

	case 3: // EBML lacing
		return parseEBMLLacing(body)

	default:
		return nil, false, fmt.Errorf("unsupported block lacing mode %d", lacing)
	}
}

func parseXiphLacing(body []byte) ([][]byte, bool, error) {
	if len(body) < 1 {
		return nil, false, errors.New("truncated Xiph lace header")
	}
	frameCount := int(body[0]) + 1
	pos := 1
	sizes := make([]int, frameCount)
	total := 0
	for i := 0; i < frameCount-1; i++ {
		sz := 0
		for {
			if pos >= len(body) {
				return nil, false, errors.New("truncated Xiph lace size")
			}
			b := int(body[pos])
			pos++
			sz += b
			if sz > len(body)-pos {
				return nil, false, errors.New("invalid Xiph lace frame size")
			}
			if b < 255 {
				break
			}
		}
		sizes[i] = sz
		total += sz
		if total > len(body)-pos {
			return nil, false, errors.New("invalid Xiph lace frame sizes")
		}
	}
	rem := len(body) - pos
	if total > rem {
		return nil, false, errors.New("invalid Xiph lace frame sizes")
	}
	sizes[frameCount-1] = rem - total

	frames := make([][]byte, frameCount)
	for i, sz := range sizes {
		frames[i] = body[pos : pos+sz]
		pos += sz
	}
	return frames, true, nil
}

func parseFixedLacing(body []byte) ([][]byte, bool, error) {
	if len(body) < 1 {
		return nil, false, errors.New("truncated fixed lace header")
	}
	frameCount := int(body[0]) + 1
	payload := body[1:]
	if len(payload)%frameCount != 0 {
		return nil, false, errors.New("invalid fixed lace payload length")
	}
	frameSize := len(payload) / frameCount
	frames := make([][]byte, frameCount)
	for i := 0; i < frameCount; i++ {
		frames[i] = payload[i*frameSize : (i+1)*frameSize]
	}
	return frames, true, nil
}

func parseEBMLLacing(body []byte) ([][]byte, bool, error) {
	if len(body) < 1 {
		return nil, false, errors.New("truncated EBML lace header")
	}
	frameCount := int(body[0]) + 1
	pos := 1
	sizes := make([]int, frameCount)
	var prev int64
	total := 0
	for i := 0; i < frameCount-1; i++ {
		if i == 0 {
			v, _, n, err := readVINT(body[pos:])
			if err != nil {
				return nil, false, fmt.Errorf("read EBML lace first size: %w", err)
			}
			pos += n
			prev = int64(v)
		} else {
			delta, n, err := readSignedVINT(body[pos:])
			if err != nil {
				return nil, false, fmt.Errorf("read EBML lace delta: %w", err)
			}
			pos += n
			prev += delta
		}
		if prev < 0 || prev > int64(len(body)-pos) || int64(total)+prev > int64(len(body)-pos) {
			return nil, false, errors.New("invalid EBML lace frame size")
		}
		sizes[i] = int(prev)
		total += sizes[i]
	}
	rem := len(body) - pos
	if total > rem {
		return nil, false, errors.New("invalid EBML lace frame sizes")
	}
	sizes[frameCount-1] = rem - total

	frames := make([][]byte, frameCount)
	for i, sz := range sizes {
		frames[i] = body[pos : pos+sz]
		pos += sz
	}
	return frames, true, nil
}

func readEBMLElementHeader(data []byte) (id uint32, size uint64, unknownSize bool, headerLen int, err error) {
	id, idLen, err := readEBMLID(data)
	if err != nil {
		return 0, 0, false, 0, err
	}
	size, unknownSize, sizeLen, err := readVINT(data[idLen:])
	if err != nil {
		return 0, 0, false, 0, err
	}
	return id, size, unknownSize, idLen + sizeLen, nil
}

func readEBMLID(data []byte) (uint32, int, error) {
	if len(data) == 0 {
		return 0, 0, errors.New("unexpected EOF reading EBML ID")
	}
	first := data[0]
	if first == 0 {
		return 0, 0, errors.New("invalid zero EBML ID byte")
	}
	var length int
	for mask := byte(0x80); mask != 0; mask >>= 1 {
		length++
		if first&mask != 0 {
			break
		}
	}
	if length > 4 {
		return 0, 0, fmt.Errorf("EBML ID length %d exceeds 4", length)
	}
	if len(data) < length {
		return 0, 0, errors.New("truncated EBML ID")
	}
	var id uint32
	for i := 0; i < length; i++ {
		id = (id << 8) | uint32(data[i])
	}
	return id, length, nil
}

func readVINT(data []byte) (val uint64, unknown bool, length int, err error) {
	if len(data) == 0 {
		return 0, false, 0, errors.New("unexpected EOF reading VINT")
	}
	first := data[0]
	if first == 0 {
		return 0, false, 0, errors.New("invalid zero VINT byte")
	}
	var mask byte = 0x80
	for mask != 0 {
		length++
		if first&mask != 0 {
			break
		}
		mask >>= 1
	}
	if len(data) < length {
		return 0, false, 0, errors.New("truncated VINT")
	}

	val = uint64(first &^ mask)
	for i := 1; i < length; i++ {
		val = (val << 8) | uint64(data[i])
	}
	allOnes := (uint64(1) << uint(7*length)) - 1
	unknown = val == allOnes
	return val, unknown, length, nil
}

func readSignedVINT(data []byte) (int64, int, error) {
	u, _, length, err := readVINT(data)
	if err != nil {
		return 0, 0, err
	}
	// Matroska signed VINT bias: 2^(7*length - 1) - 1
	bias := (int64(1) << uint(7*length-1)) - 1
	return int64(u) - bias, length, nil
}

func readBigEndianUint(b []byte) uint64 {
	var v uint64
	for _, x := range b {
		v = (v << 8) | uint64(x)
	}
	return v
}

func readBigEndianInt(b []byte) int64 {
	if len(b) == 0 {
		return 0
	}
	var v int64
	if b[0]&0x80 != 0 {
		v = -1
	}
	for _, x := range b {
		v = (v << 8) | int64(x)
	}
	return v
}
