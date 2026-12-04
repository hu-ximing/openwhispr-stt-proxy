#!/usr/bin/env python3
"""Persistent JSON-lines worker for local Qwen3-ASR MLX inference.

Communication protocol:
- Reads one JSON object per line from stdin:
    {"audio_path": "/path/to/clip.wav", "language": "zh", "context": "...", "temperature": 0.0}
- Writes one JSON object per line to the original stdout fd (fd 1 is redirected to
  stderr early so library/progress output never corrupts the JSON protocol):
    Startup:  {"type": "ready", "model": "...", "load_ms": 1234}
    Response: {"ok": true, "text": "...", "language": "Chinese", "duration": 2.3}
              {"ok": false, "error": "..."}
- Exits cleanly when stdin reaches EOF.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Reserve original stdout fd exclusively for JSON-lines responses and redirect
# fd 1 to stderr so third-party libraries cannot corrupt the protocol stream.
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def send_json(payload: dict) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def resolve_model_path(model_id: str, cache_dir: Path) -> Path:
    path = Path(model_id)
    if path.is_dir():
        return path

    # Prefer a locally converted/stored model directory under <qwen3_dir>/models/<name>
    # before hitting HuggingFace cache or network.
    repo_name = model_id.rstrip("/").rsplit("/", 1)[-1]
    local_candidate = cache_dir.parent / "models" / repo_name
    if (local_candidate / "config.json").is_file():
        return local_candidate

    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id=model_id, local_files_only=True))
    except Exception:
        t0 = time.time()
        local_dir = snapshot_download(repo_id=model_id)
        print(f"Downloaded {model_id} to {local_dir} in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        return Path(local_dir)


def _load_safetensors_dir(model_path: Path) -> dict:
    import mlx.core as mx

    single = model_path / "model.safetensors"
    if single.is_file():
        return dict(mx.load(str(single)))

    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        shards = sorted(set(index_data.get("weight_map", {}).values()))
        merged: dict = {}
        for shard in shards:
            merged.update(mx.load(str(model_path / shard)))
        return merged

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")
    merged = {}
    for shard in shards:
        merged.update(mx.load(str(shard)))
    return merged


def _quant_safe_decoder_call(self, inputs, cache=None, is_embeds=False):
    h = inputs if is_embeds else self.embed_tokens(inputs)
    for i, layer in enumerate(self.layers):
        h = layer(h, cache, layer_idx=i)
    h = self.norm(h)
    if hasattr(self.embed_tokens, "as_linear"):
        return self.embed_tokens.as_linear(h)
    return h @ self.embed_tokens.weight.T


def load_qwen3_model(model_path: Path):
    import mlx.core as mx
    import mlx.nn as nn
    from qwen3_asr_mlx import Qwen3ASR
    from qwen3_asr_mlx.config import ModelConfig
    from qwen3_asr_mlx.decoder import TextDecoder
    from qwen3_asr_mlx.encoder import AudioEncoder
    from qwen3_asr_mlx.tokenizer import Tokenizer

    raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    quant_cfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config") or {}
    bits = int(quant_cfg.get("bits", 8))
    group_size = int(quant_cfg.get("group_size", 64))

    raw = _load_safetensors_dir(model_path)
    enc_weights = {k[len("audio_tower."):]: v for k, v in raw.items() if k.startswith("audio_tower.")}
    dec_weights = {k[len("model."):]: v for k, v in raw.items() if k.startswith("model.")}

    config = ModelConfig.from_pretrained(model_path)
    encoder = AudioEncoder(config.audio_encoder)
    if any(k.endswith(".scales") for k in enc_weights):
        nn.quantize(
            encoder,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda p, m: f"{p}.scales" in enc_weights,
        )
    encoder.load_weights(list(enc_weights.items()))
    mx.eval(encoder.parameters())

    decoder = TextDecoder(config.text_decoder)
    if any(k.endswith(".scales") for k in dec_weights):
        TextDecoder.__call__ = _quant_safe_decoder_call
        nn.quantize(
            decoder,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda p, m: f"{p}.scales" in dec_weights,
        )
    decoder.load_weights(list(dec_weights.items()))
    mx.eval(decoder.parameters())

    tokenizer = Tokenizer(model_path)
    return Qwen3ASR(config, encoder, decoder, tokenizer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Persistent Qwen3-ASR MLX worker")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--cache-dir", required=True, help="Isolated HuggingFace cache directory")
    parser.add_argument("--warmup", action="store_true", help="Run a dummy MLX warm-up inference at startup")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")

    try:
        import mlx.core as mx
        from qwen3_asr_mlx import Qwen3ASR
        from qwen3_asr_mlx.audio import SAMPLE_RATE, load_audio

        # Keep MLX's Metal allocator cache bounded so 1.7B bf16 weights (~3.8 GB)
        # do not balloon into >5 GB and trigger macOS swap thrashing on 18 GB Macs.
        mx.set_cache_limit(256 * 1024 * 1024)

        t0 = time.time()
        model_path = resolve_model_path(args.model, cache_dir)
        print(f"Loading Qwen3-ASR model from {model_path} ...", file=sys.stderr, flush=True)
        model = load_qwen3_model(model_path)
        if args.warmup:
            model.warm_up()
            mx.clear_cache()

        load_ms = int((time.time() - t0) * 1000)
        print(f"Qwen3-ASR ready ({args.model}) in {load_ms}ms", file=sys.stderr, flush=True)
        send_json({"type": "ready", "model": args.model, "load_ms": load_ms})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        send_json({"type": "error", "error": str(exc)})
        return 1

    min_samples = int(0.1 * SAMPLE_RATE)  # 100ms minimum, matching ElevenLabs silence handling
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                audio_path = req.get("audio_path")
                if not audio_path:
                    send_json({"ok": False, "error": "missing audio_path"})
                    continue

                samples = load_audio(audio_path)
                if len(samples) < min_samples:
                    send_json({
                        "ok": True,
                        "text": "",
                        "language": "",
                        "duration": len(samples) / float(SAMPLE_RATE),
                    })
                    continue

                language = req.get("language") or None
                context = req.get("context") or None
                temperature = float(req.get("temperature", 0.0) or 0.0)

                t_req = time.time()
                res = model.transcribe(
                    samples,
                    language=language,
                    context=context,
                    temperature=temperature,
                )
                mx.clear_cache()
                req_ms = int((time.time() - t_req) * 1000)
                print(
                    f"Transcribed {res.duration:.2f}s audio in {req_ms}ms (lang={res.language!r}, chars={len((res.text or '').strip())})",
                    file=sys.stderr,
                    flush=True,
                )
                send_json({
                    "ok": True,
                    "text": (res.text or "").strip(),
                    "language": res.language or "",
                    "duration": float(res.duration),
                })
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                send_json({"ok": False, "error": str(exc)})
    finally:
        try:
            model.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
