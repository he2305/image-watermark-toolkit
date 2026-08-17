#!/usr/bin/env bash
set -euo pipefail

python -m compileall -q src encode_watermark.py decode_watermark.py scripts

if command -v pytest >/dev/null 2>&1; then
  pytest -q
else
  echo "pytest not installed; skipping unit tests"
fi

PATTERN='DSC_[0-9]|/Users/|HirokiE_Z7ii|BEGIN.*PRIVATE|api[_-]?key|access[_-]?token|secret[_-]?key'
if grep -R -n -E "$PATTERN" \
  --exclude-dir=.git \
  --exclude-dir=.venv \
  --exclude-dir=.vendor \
  --exclude='prepublish_check.sh' \
  .; then
  echo
  echo "Potential private/local material found. Review before publishing."
  exit 1
fi

echo "Pre-publish checks passed."
