#!/usr/bin/env bash
set -euo pipefail

RUNTIME="$HOME/.local/share/maya-room-runtime"
mkdir -p "$RUNTIME/tools/usr/bin" "$RUNTIME/node" "$RUNTIME/pwsh74"

echo "[1/4] Checking bubblewrap & python3..."
if ! command -v bwrap >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y bubblewrap python3 curl ca-certificates xz-utils tar
fi
ln -sf "$(command -v bwrap)" "$RUNTIME/tools/usr/bin/bwrap"

echo "[2/4] Installing Node.js v22 LTS into $RUNTIME/node..."
if [ ! -x "$RUNTIME/node/bin/node" ]; then
  NODE_TAR="node-v22.23.5-linux-x64.tar.xz"
  if [ ! -f "$RUNTIME/$NODE_TAR" ]; then
    curl -fsSL "https://nodejs.org/dist/v22.23.5/$NODE_TAR" -o "$RUNTIME/$NODE_TAR"
  fi
  tar -xJf "$RUNTIME/$NODE_TAR" -C "$RUNTIME/node" --strip-components=1
fi

echo "[3/4] Installing PowerShell 7.4 into $RUNTIME/pwsh74..."
if [ ! -x "$RUNTIME/pwsh74/pwsh" ]; then
  PWSH_TAR="powershell-7.4.7-linux-x64.tar.gz"
  if [ ! -f "$RUNTIME/$PWSH_TAR" ]; then
    curl -fsSL "https://github.com/PowerShell/PowerShell/releases/download/v7.4.7/$PWSH_TAR" -o "$RUNTIME/$PWSH_TAR"
  fi
  tar -xzf "$RUNTIME/$PWSH_TAR" -C "$RUNTIME/pwsh74"
  chmod +x "$RUNTIME/pwsh74/pwsh"
fi

echo "[4/4] Verifying sandbox binaries..."
"$RUNTIME/tools/usr/bin/bwrap" --version
"$RUNTIME/node/bin/node" --version
"$RUNTIME/pwsh74/pwsh" --version
echo "WSL sandbox runtime ready at $RUNTIME"
