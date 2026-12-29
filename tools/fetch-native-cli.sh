#!/usr/bin/env bash
# Fetch the native-color-core mac CLI (dng-cli-cpp) pinned by native-core.version,
# so offline decode runs the SAME compiled C++ the Android app uses → identical
# results. Apple-Silicon mac only. Lands at vendor/dng-cli-cpp.
#
# Falls back to building from a source checkout at vendor/native-color-core if
# NATIVE_CORE_SRC=1 or that checkout exists (for local core development).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${NATIVE_CORE_REPO:-techmatters/native-color-core}"
VER="$(sed -n 's/^[[:space:]]*\([^#[:space:]][^#]*\).*/\1/p' native-core.version | head -1 | xargs)"
mkdir -p vendor
DEST="vendor/dng-cli-cpp"

if [ -n "${NATIVE_CORE_SRC:-}" ] || [ -d vendor/native-color-core/cpp ]; then
  echo "[native-core] building CLI from source checkout"
  bash vendor/native-color-core/macos-cli/build.sh
  cp vendor/native-color-core/macos-cli/build/dng-cli-cpp "$DEST"
else
  echo "[native-core] fetching $REPO@$VER dng-cli-cpp-macos-arm64"
  gh release download "$VER" -R "$REPO" -p dng-cli-cpp-macos-arm64 -O "$DEST" --clobber \
    || curl -fsSL "https://github.com/$REPO/releases/download/$VER/dng-cli-cpp-macos-arm64" -o "$DEST"
  chmod +x "$DEST"
fi
echo "[native-core] CLI → $(pwd)/$DEST"
