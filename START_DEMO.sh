#!/usr/bin/env sh
set -eu
FILE="$(cd "$(dirname "$0")" && pwd)/index.html"
if command -v xdg-open >/dev/null 2>&1; then xdg-open "$FILE"
elif command -v open >/dev/null 2>&1; then open "$FILE"
else echo "Open this file in a browser: $FILE"; fi
