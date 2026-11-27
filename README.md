# openwhispr-stt-proxy

零第三方依赖的 Go 本地语音转写代理，将 OpenWhispr 的「自托管 / 自定义（OpenAI 兼容）」请求按模型名自动路由并转换协议，方便对比 **ElevenLabs** 与 **OpenRouter** 上的不同 STT 模型。

## 代码结构

- `main.go`：HTTP 路由、热加载配置、鉴权（`.env` 优先，请求头兜底）与通用响应编解码（禁止上游重定向泄漏 Key）
- `config.go`：环境变量与 `.env` 解析、模型别名（`mai` → `microsoft/mai-transcribe-2`）
- `keyterms.go`：共用词典 `prompt` 清洗（剥离中文繁简偏置前缀、去除控制字符、将 `< > { } [ ] \` 转为空格并合并空白、50 字符 / 5 词限制与去重）
- `elevenlabs.go`：ElevenLabs Scribe 适配器（`timestamps_granularity=none`、`audio_too_short` 与 `[pause]` 统一归一化为空静音响应，其余错误原样透传）
- `openrouter.go`：OpenRouter 适配器（`microsoft/mai-transcribe-2` `phraseList` + `transcribeStyle`，`elevenlabs/*` 沿用 ElevenLabs 词数上限）
- `audio.go`：音频格式识别与 `ffmpeg` 16kHz 单声道 WAV 自动转码

## 自动路由规则

端点 URL 始终填写 `http://127.0.0.1:8765/v1`，代理按模型名自动分流；API Key 始终优先读取 `.env` 中对应服务商的 Key，`.env` 未配置时再回退使用请求头中的 `Authorization` / `xi-api-key`：

1. **ElevenLabs**（模型名不含 `/`，如 `scribe_v3`、`scribe_v2`）
   - 鉴权：发送 `xi-api-key: <key>`
   - `prompt`（自动剥离 OpenWhispr 中文繁简偏置前缀）→ 多个 `keyterms`（默认上限 100 词，防最低 20 秒计费；`< > { } [ ] \` 替换为空格并合并空白，如 `List<String>` → `List String`、`arr[0]` → `arr 0`、`<div>` → `div`）
   - `numbers_format=digits`（仅 `scribe_v3`；在 `.env` 中写 `ELEVENLABS_NUMBERS_FORMAT=` 留空则不传该字段，走 ElevenLabs 默认）、`no_verbatim=true`、`tag_audio_events=false`、`timestamps_granularity=none`（`verbose_json` 除外）
   - `language_code` 与 `secondary_language_codes` 默认留空（自动检测）
   - 静音容错：`< 100ms` 的 `audio_too_short` 与静音 `"[pause]"` 统一归一化为 HTTP 200 空转写（`text: ""`，`verbose_json` 下同时返回 `words: []`）；其他上游错误（含 keyterms 校验报错）原样透传给 OpenWhispr 以便排查
   - **关于 OpenWhispr v1.12.1 客户端的静音处理限制**：对照官方 `src/helpers/audioManager.js`（`processWithOpenAIAPI`）与 `src/helpers/transcriptionFailureOutcome.js`，在「自托管 / 自定义」听写路径下，即使代理返回 HTTP 200 与空文本，OpenWhispr 仍会抛出 `No text transcribed - ...`（不带 `NO_SPEECH_DETECTED` 错误码）；若客户端开启了 `allowLocalFallback`，会触发本地 Whisper 回退。如需彻底静默忽略，需在客户端侧配合处理（或关闭本地回退）。

2. **OpenRouter**（模型名含 `/`，或别名 `mai` → `microsoft/mai-transcribe-2`）
   - 转为 OpenRouter `/api/v1/audio/transcriptions` JSON + base64 `input_audio`
   - 当模型为 `microsoft/mai-transcribe-2`（或 `mai`）时：
     - 自动把清洗后的 `prompt` 映射到 `provider.options.azure.phraseList.phrases`（默认上限 500 词），并设置 `transcribeStyle="clean"`
     - 收到非 WAV 音频（如 OpenWhispr 重试历史失败录音时发出的 `audio/webm`）时，自动调用本地 `ffmpeg` 转码为 16kHz 单声道 PCM WAV 再上传
   - 当模型为 `elevenlabs/*` 时，沿用 `ELEVENLABS_MAX_KEYTERMS`（默认 100 词）上限并传入顶层 `keyterms`

## 编译与运行

```bash
cp .env.example .env
# 在 .env 中填入 ELEVENLABS_API_KEY / OPENROUTER_API_KEY
go test -v ./...
go build -o openwhispr-stt-proxy .
./openwhispr-stt-proxy
```

### macOS 开机自启（`launchd`）

在新 macOS 上克隆项目后，直接运行脚本即可自动编译、生成 `~/Library/LaunchAgents/com.openwhispr.stt-proxy.plist` 并注册启动服务（路径按当前项目目录和用户目录自动生成）：

```bash
./install-launchd.sh
```

常用操作：

```bash
# 更新代码后重新编译并重启服务
./install-launchd.sh
# 或手动编译后仅重启服务
go build -o openwhispr-stt-proxy . && launchctl kickstart -k gui/$(id -u)/com.openwhispr.stt-proxy
# 预览将生成的 plist（不修改系统）
./install-launchd.sh --dry-run
# 停止并卸载开机自启
./install-launchd.sh --uninstall
```
