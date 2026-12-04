#!/usr/bin/env bash
set -euo pipefail

LABEL="com.openwhispr.stt-proxy"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN_PATH="${SCRIPT_DIR}/openwhispr-stt-proxy"
PLIST_DIR="${HOME}/Library/LaunchAgents"
PLIST_PATH="${PLIST_DIR}/${LABEL}.plist"
LOG_DIR="${HOME}/Library/Logs"
LOG_PATH="${LOG_DIR}/openwhispr-stt-proxy.log"
DOMAIN="gui/$(id -u)"
SERVICE="${DOMAIN}/${LABEL}"

ACTION="install"
SKIP_BUILD=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage: ./install-launchd.sh [options]

在当前 macOS 上自动编译 openwhispr-stt-proxy 并安装/更新 launchd 开机自启配置。

Options:
  --no-build    跳过 go build，直接使用已有二进制文件
  --uninstall   停止服务并移除 LaunchAgent plist 配置
  --dry-run     仅打印将要生成的 plist 内容与路径，不实际修改系统配置
  -h, --help    显示帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build)
      SKIP_BUILD=true
      shift
      ;;
    --uninstall|uninstall)
      ACTION="uninstall"
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "错误：此脚本仅适用于 macOS (launchd)。" >&2
  exit 1
fi

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  s="${s//\"/&quot;}"
  s="${s//\'/&apos;}"
  printf '%s' "$s"
}

render_plist() {
  local bin_xml dir_xml log_xml
  bin_xml="$(xml_escape "$BIN_PATH")"
  dir_xml="$(xml_escape "$SCRIPT_DIR")"
  log_xml="$(xml_escape "$LOG_PATH")"

  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
    <dict>
        <key>Label</key>
        <string>${LABEL}</string>
        <key>ProgramArguments</key>
        <array>
            <string>${bin_xml}</string>
        </array>
        <key>WorkingDirectory</key>
        <string>${dir_xml}</string>
        <key>ProcessType</key>
        <string>Interactive</string>
        <key>RunAtLoad</key>
        <true />
        <key>KeepAlive</key>
        <true />
        <key>StandardOutPath</key>
        <string>${log_xml}</string>
        <key>StandardErrorPath</key>
        <string>${log_xml}</string>
    </dict>
</plist>
EOF
}

if [[ "$ACTION" == "uninstall" ]]; then
  if $DRY_RUN; then
    echo "[dry-run] 将卸载服务 ${SERVICE} 并删除 ${PLIST_PATH}"
    exit 0
  fi

  echo "正在停止并卸载 ${SERVICE}..."
  launchctl bootout "$SERVICE" 2>/dev/null || launchctl bootout "$DOMAIN" "$PLIST_PATH" 2>/dev/null || true
  if [[ -f "$PLIST_PATH" ]]; then
    rm -f "$PLIST_PATH"
    echo "已删除 ${PLIST_PATH}"
  else
    echo "未找到 ${PLIST_PATH}，无需删除。"
  fi
  echo "卸载完成。"
  exit 0
fi

if $DRY_RUN; then
  echo "# Target plist: ${PLIST_PATH}"
  echo "# Binary path:  ${BIN_PATH}"
  echo "# Log path:     ${LOG_PATH}"
  echo ""
  render_plist
  exit 0
fi

# 1. 编译二进制
if ! $SKIP_BUILD; then
  if ! command -v go >/dev/null 2>&1; then
    echo "错误：未找到 go 命令。请先安装 Go (1.24+) 或传入 --no-build 使用已有二进制。" >&2
    exit 1
  fi
  echo "正在编译 ${BIN_PATH}..."
  (cd "$SCRIPT_DIR" && go build -o "$BIN_PATH" .)
fi

if [[ ! -x "$BIN_PATH" ]]; then
  echo "错误：找不到可执行文件 ${BIN_PATH}。" >&2
  exit 1
fi

# 2. 如果 .env 不存在，则从 .env.example 初始化一份
ENV_CREATED=false
if [[ ! -f "${SCRIPT_DIR}/.env" && -f "${SCRIPT_DIR}/.env.example" ]]; then
  cp "${SCRIPT_DIR}/.env.example" "${SCRIPT_DIR}/.env"
  chmod 600 "${SCRIPT_DIR}/.env"
  ENV_CREATED=true
fi

# 3. 写入并校验 LaunchAgent plist
mkdir -p "$PLIST_DIR" "$LOG_DIR"
TMP_PLIST="$(mktemp "${TMPDIR:-/tmp}/${LABEL}.XXXXXX.plist")"
trap 'rm -f "$TMP_PLIST"' EXIT

render_plist > "$TMP_PLIST"
plutil -lint "$TMP_PLIST" >/dev/null
mv "$TMP_PLIST" "$PLIST_PATH"
chmod 644 "$PLIST_PATH"
trap - EXIT

echo "已写入 ${PLIST_PATH}"

# 4. 重新加载 launchd 服务
launchctl bootout "$SERVICE" 2>/dev/null || launchctl bootout "$DOMAIN" "$PLIST_PATH" 2>/dev/null || true
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if ! launchctl print "$SERVICE" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
launchctl enable "$SERVICE" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST_PATH"

echo "已启动 launchd 服务：${SERVICE}"
echo "日志文件：${LOG_PATH}"

if $ENV_CREATED; then
  echo ""
  echo "提示：已自动创建 ${SCRIPT_DIR}/.env，请填入 ELEVENLABS_API_KEY / OPENROUTER_API_KEY（保存后会自动热加载，无需重启）。"
fi

echo ""
echo "常用运维命令："
echo "  查看状态：launchctl print ${SERVICE}"
echo "  重启服务：launchctl kickstart -k ${SERVICE}"
echo "  查看日志：tail -f ${LOG_PATH}"
echo "  卸载自启：./install-launchd.sh --uninstall"
