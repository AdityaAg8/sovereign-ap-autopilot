#!/usr/bin/env bash
# macOS (Apple Silicon) setup. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

BREW=/opt/homebrew/bin/brew
if [ ! -x "$BREW" ]; then
  echo "Homebrew not found at /opt/homebrew. Install it from https://brew.sh, then run this again." >&2
  exit 1
fi
eval "$("$BREW" shellenv)"

for formula in uv node@24 make; do
  "$BREW" list --versions "$formula" >/dev/null 2>&1 || "$BREW" install "$formula"
done
[ -d /Applications/Docker.app ] || "$BREW" list --cask --versions docker-desktop >/dev/null 2>&1 || "$BREW" install --cask docker-desktop
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:$PATH"

npm install --global pnpm@9.15.9
make bootstrap
uv run playwright install chromium

echo "Done. Start with: make dev"
