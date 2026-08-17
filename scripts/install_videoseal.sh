#!/usr/bin/env bash
set -euo pipefail

VENDOR_DIR="${1:-.vendor/videoseal}"
mkdir -p "$(dirname "$VENDOR_DIR")"
if [[ ! -d "$VENDOR_DIR/.git" ]]; then
  git clone https://github.com/facebookresearch/videoseal.git "$VENDOR_DIR"
else
  git -C "$VENDOR_DIR" pull --ff-only
fi
python -m pip install -r "$VENDOR_DIR/requirements.txt"
python -m pip install -e "$VENDOR_DIR" --no-deps
python -m pip install requests
printf '\nVideoSeal installed from the official repository.\n'
