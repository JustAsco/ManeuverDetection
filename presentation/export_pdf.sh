#!/usr/bin/env bash
# Export slides.html to slides.pdf (one 1280x720 page per slide) with headless Chrome.
# Alternative without a shell: open slides.html in Chrome -> Print -> Save as PDF,
# margins "None", "Background graphics" on.
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser)}"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=10000 \
  --print-to-pdf="$PWD/slides.pdf" "file://$PWD/slides.html" 2>/dev/null
echo "Wrote $PWD/slides.pdf"
