# openwhispr-stt-proxy

零第三方依赖的 Go 本地语音转写代理，将 OpenWhispr 的「自定义（OpenAI 兼容）」请求按模型名自动路由并转换协议，方便对比 **ElevenLabs** 与 **OpenRouter** 上的不同 STT 模型。

## 自动路由规则

端点 URL 始终填写 `http://127.0.0.1:8765/v1`，代理按模型名自动分流：

1. **ElevenLabs**（模型名不含 `/`，如 `scribe_v3`、`scribe_v2`）
   - `Authorization: Bearer <key>` → `xi-api-key: <key>`
   - `prompt`（自动剥离 OpenWhispr 中文繁简偏置前缀）→ 多个 `keyterms`
   - `numbers_format=digits`（仅 `scribe_v3`）、`no_verbatim=true`、`tag_audio_events=false`
   - `language_code` 与 `secondary_language_codes` 默认留空（自动检测）

2. **OpenRouter**（模型名含 `/`，或别名 `mai` → `microsoft/mai-transcribe-2`）
   - 转为 OpenRouter `/api/v1/audio/transcriptions` JSON + base64 `input_audio`
   - 当模型为 `microsoft/mai-transcribe-2`（或 `mai`）时：
     - 自动把 `prompt` 映射到 `provider.options.azure.phraseList.phrases`，并设置 `transcribeStyle="clean"`（弥补 OpenWhispr 原生 OpenRouter 通道不发词典的限制）
     - 收到非 WAV 音频（如 OpenWhispr 重试历史失败录音时发出的 `audio/webm`）时，自动调用本地 `ffmpeg` 转码为 16kHz 单声道 PCM WAV 再上传

## 编译与运行

```bash
cp .env.example .env
# 在 .env 中填入 ELEVENLABS_API_KEY / OPENROUTER_API_KEY
go test -v ./...
go build -o openwhispr-stt-proxy .
./openwhispr-stt-proxy
```

## 在 OpenWhispr 中切换模型对比

推荐在 **语音转文字 → 自托管**（或「云服务商 → 自定义」）中配置：

- **服务器 URL / 端点 URL**：`http://127.0.0.1:8765/v1`
- **测 ElevenLabs**：模型填 `scribe_v3`
- **测 OpenRouter**：模型填 `mai`（或 `microsoft/mai-transcribe-2`）

> 将 `ELEVENLABS_API_KEY` 和 `OPENROUTER_API_KEY` 写入同目录 `.env` 文件后，代理会按当前模型自动匹配对应的 Key，且支持修改 `.env` 后自动热加载，无需重启。
