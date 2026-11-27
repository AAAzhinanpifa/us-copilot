#!/bin/bash
# 生成 US-Copilot.app。应用只记下本仓库和现有 Python 的路径，不把 torch / MedSAM2 打进包。
# 用法：
#   packaging/macos/build_app.sh [--python PY] [--out APP] [--install] [--dmg]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${US_COPILOT_PYTHON:-}"
OUT="$REPO/dist/US-Copilot.app"
INSTALL=0
DMG=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PY="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --install) INSTALL=1; shift ;;
    --dmg) DMG=1; shift ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

if [[ -z "$PY" ]]; then
  PY="$(command -v python3 || true)"
fi
if [[ -z "$PY" || ! -x "$PY" ]]; then
  echo "找不到 Python。请传 --python，指向已经能跑本项目的解释器。" >&2
  exit 1
fi
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"

if ! PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c "import cv2, numpy, us_copilot_core"; then
  echo "这个 Python 导入不了项目依赖：$PY" >&2
  echo "请传 --python 指向现有环境（README 里的 PY）。不会在这里安装 torch。" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"
cp "$HERE/Info.plist" "$OUT/Contents/Info.plist"
cp "$HERE/us-copilot.launcher" "$OUT/Contents/MacOS/us-copilot"
chmod 755 "$OUT/Contents/MacOS/us-copilot"
printf '%s\n' "$REPO" > "$OUT/Contents/Resources/repo_root"
printf '%s\n' "$PY" > "$OUT/Contents/Resources/python"
printf 'APPL????' > "$OUT/Contents/PkgInfo"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "$OUT" >/dev/null 2>&1 || true
fi

echo "已生成 $OUT"
echo "仓库 $REPO"
echo "Python $PY"

if [[ "$INSTALL" == 1 ]]; then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/US-Copilot.app"
  cp -R "$OUT" "$HOME/Applications/US-Copilot.app"
  echo "已安装到 $HOME/Applications/US-Copilot.app"
fi

if [[ "$DMG" == 1 ]]; then
  STAGE="$(mktemp -d)"
  cp -R "$OUT" "$STAGE/US-Copilot.app"
  printf '%s\n' "把 US-Copilot.app 拖进“应用程序”文件夹。第一次若被拦截，按住 Control 再点“打开”。" > "$STAGE/安装说明.txt"
  DMG_PATH="${OUT%.app}.dmg"
  rm -f "$DMG_PATH"
  hdiutil create -volname "US-Copilot" -srcfolder "$STAGE" -ov -format UDZO "$DMG_PATH" >/dev/null
  rm -rf "$STAGE"
  echo "已生成 $DMG_PATH"
fi
