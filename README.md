# openwhispr-stt-proxy

纯 Go（零 CGO、支持 macOS / Windows 跨平台编译）本地语音转写代理，将 OpenWhispr 的「自托管 / 自定义（OpenAI 兼容）」请求按模型名自动路由并转换协议，方便对比 **ElevenLabs**、**OpenRouter** 与本地 **Qwen3-ASR (Apple Silicon MLX)** 等不同 STT 模型。

## 代码结构

- `main.go`：HTTP 路由、热加载配置、鉴权（`.env` 优先，请求头兜底；本地 Qwen3-ASR 无需 Key）与通用响应编解码（禁止上游重定向泄漏 Key）
- `config.go`：环境变量与 `.env` 解析、模型别名（`mai` → `microsoft/mai-transcribe-2.5`，`qwen3` / `qwen3-asr-1.7b` → `qwen3-asr`）
- `keyterms.go`：共用词典 `prompt` 清洗（剥离中文繁简偏置前缀、去除控制字符、将 `< > { } [ ] \` 转为空格并合并空白、50 字符 / 5 词限制与去重）
- `elevenlabs.go`：ElevenLabs Scribe 适配器（`timestamps_granularity=none`、`audio_too_short` 与 `[pause]` 统一归一化为空静音响应，其余错误原样透传）
- `openrouter.go`：OpenRouter 适配器（`microsoft/mai-transcribe-2.5` `phraseList` + `transcribeStyle`，`elevenlabs/*` 沿用 ElevenLabs 词数上限）
- `qwen3.go` / `qwen3_worker.py`：本地 Apple Silicon MLX Qwen3-ASR 适配器与内嵌常驻 Python worker（按需懒加载 + 空闲自动卸载）
- `audio.go` / `webm_opus.go`：音频格式识别与纯 Go 进程内 WebM/Opus 解码（直接输出 16kHz 单声道 PCM WAV，零 CGO，Windows/macOS 无需外部 `ffmpeg`）

## 自动路由规则

端点 URL 始终填写 `http://127.0.0.1:8765/v1`，代理按模型名自动分流；API Key 始终优先读取 `.env` 中对应服务商的 Key，`.env` 未配置时再回退使用请求头中的 `Authorization` / `xi-api-key`：

1. **ElevenLabs**（模型名不含 `/`，如 `scribe_v3`、`scribe_v2`）
   - 鉴权：发送 `xi-api-key: <key>`
   - `prompt`（自动剥离 OpenWhispr 中文繁简偏置前缀）→ 多个 `keyterms`（默认上限 100 词，防最低 20 秒计费；`< > { } [ ] \` 替换为空格并合并空白，如 `List<String>` → `List String`、`arr[0]` → `arr 0`、`<div>` → `div`）
   - `numbers_format=digits`（仅 `scribe_v3`；在 `.env` 中写 `ELEVENLABS_NUMBERS_FORMAT=` 留空则不传该字段，走 ElevenLabs 默认）、`no_verbatim=true`、`tag_audio_events=false`、`timestamps_granularity=none`（`verbose_json` 除外）
   - `language_code` 与 `secondary_language_codes` 默认留空（自动检测）
   - 静音容错：`< 100ms` 的 `audio_too_short` 与静音 `"[pause]"` 统一归一化为 HTTP 200 空转写（`text: ""`，`verbose_json` 下同时返回 `words: []`）；其他上游错误（含 keyterms 校验报错）原样透传给 OpenWhispr 以便排查
   - **关于 OpenWhispr v1.12.1 客户端的静音处理限制**：对照官方 `src/helpers/audioManager.js`（`processWithOpenAIAPI`）与 `src/helpers/transcriptionFailureOutcome.js`，在「自托管 / 自定义」听写路径下，即使代理返回 HTTP 200 与空文本，OpenWhispr 仍会抛出 `No text transcribed - ...`（不带 `NO_SPEECH_DETECTED` 错误码）；若客户端开启了 `allowLocalFallback`，会触发本地 Whisper 回退。如需彻底静默忽略，需在客户端侧配合处理（或关闭本地回退）。

2. **OpenRouter**（模型名含 `/`，或别名 `mai` → `microsoft/mai-transcribe-2.5`）
   - 转为 OpenRouter `/api/v1/audio/transcriptions` JSON + base64 `input_audio`
   - 当模型为 `microsoft/mai-transcribe-2.5`（或 `mai`）时：
     - 自动把清洗后的 `prompt` 映射到 `provider.options.azure.phraseList.phrases`（默认上限 500 词），并设置 `transcribeStyle="clean"`
     - 收到 WebM/Opus 音频（如 OpenWhispr 在自托管模式或历史重新转录时发出的 `audio/webm;codecs=opus` / `audio/webm`）时，走纯 Go 进程内解码为 16kHz 单声道 PCM WAV（~2–5ms，无需外部 `ffmpeg`）
   - 当模型为 `elevenlabs/*` 时，沿用 `ELEVENLABS_MAX_KEYTERMS`（默认 100 词）上限并传入顶层 `keyterms`

3. **本地 Qwen3-ASR (MLX)**（模型名为 `qwen3-asr`、别名 `qwen3` / `qwen3-asr-1.7b`，或 `qwen3-asr-0.6b`、`mlx-community/Qwen3-ASR-*`）
   - 完全本地离线推理，**无需 API Key**
   - 默认使用 `mlx-community/Qwen3-ASR-1.7B-8bit`（原生支持 MLX 8-bit 量化与 `bf16` 权重），运行于 `~/.gemini/antigravity/scratch/qwen3-asr` 内的 `.venv`、`models/` 与 `hf_cache`（可在 `.env` 中通过 `QWEN3_ASR_DIR` / `QWEN3_ASR_MODEL` 覆盖）
   - **按需懒加载 + 空闲自动卸载**：首次请求时启动内嵌常驻 Python worker，后续请求直接复用已加载权重；默认空闲 `10m`（`QWEN3_ASR_IDLE_TIMEOUT`）后自动退出释放内存（填 `0` 可常驻不卸载）；单次转写超时默认 `60s`（`QWEN3_ASR_TIMEOUT`），超时自动中止并重置 worker 防止客户端卡死
   - `install-launchd.sh` 生成的 LaunchAgent 已启用 `ProcessType=Interactive`，避免 macOS 后台 daemon 策略对 MLX Metal GPU 降频节流
   - 收到 WebM/Opus 音频时走纯 Go 进程内解码为 16kHz 单声道 PCM WAV；`< 100ms` 音频返回空转写
   - 自动将清洗后的 `prompt` 转为 Qwen3-ASR 系统提示词 `Vocabulary: ...`（默认上限 `QWEN3_ASR_MAX_KEYTERMS=100`）；语言默认自动检测（可在 `.env` 中通过 `QWEN3_ASR_LANGUAGE` 指定，如 `zh`）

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
# 更新代码后重新编译并重载服务（推荐，会刷新 macOS launchd LWCR 的二进制 cdhash）
./install-launchd.sh
# 或手动 go build 后重载服务（重新编译后不可仅用 kickstart，否则会因 cdhash 变化报 EX_CONFIG 78）
go build -o openwhispr-stt-proxy . && ./install-launchd.sh --no-build
# 二进制未变更时，仅重启运行中的服务
launchctl kickstart -k gui/$(id -u)/com.openwhispr.stt-proxy
# 预览将生成的 plist（不修改系统）
./install-launchd.sh --dry-run
# 停止并卸载开机自启
./install-launchd.sh --uninstall
```

### Windows 开机自启（任务计划程序）

在 Windows 上克隆项目后，直接用 PowerShell（`pwsh` 7+ 或系统自带 Windows PowerShell 5.1，**无需管理员权限**）运行脚本，即可自动编译无黑窗后台二进制 `openwhispr-stt-proxy.exe`、注册当前用户的登录自启计划任务（`OpenWhisprSttProxy`）并立即启动：

```powershell
pwsh .\install-windows.ps1
# 若系统执行策略阻止运行本地脚本，可改为：
pwsh -ExecutionPolicy Bypass -File .\install-windows.ps1
```

常用操作：

```powershell
# 更新代码后重新编译并重启服务（会自动先停掉旧进程，避免 Windows 占用 exe 导致编译失败）
pwsh .\install-windows.ps1
# 跳过编译，仅重新注册并启动已有二进制
pwsh .\install-windows.ps1 -NoBuild
# 预览将注册的任务配置（不修改系统）
pwsh .\install-windows.ps1 -DryRun
# 查看状态 / 重启 / 实时查看日志
Get-ScheduledTask -TaskName 'OpenWhisprSttProxy' | Select-Object TaskName, State
Stop-ScheduledTask -TaskName 'OpenWhisprSttProxy'; Start-ScheduledTask -TaskName 'OpenWhisprSttProxy'
Get-Content -Path "$env:LOCALAPPDATA\openwhispr-stt-proxy\openwhispr-stt-proxy.log" -Tail 50 -Wait
# 停止并卸载开机自启
pwsh .\install-windows.ps1 -Uninstall
```
