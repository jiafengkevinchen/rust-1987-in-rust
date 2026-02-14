#!/usr/bin/env bash
set -euo pipefail

TMP_DIR="${TMP_DIR:-/tmp/rust-data}"

if [[ ! -d "$TMP_DIR" ]]; then
  git clone https://github.com/OpenSourceEconomics/rust-data "$TMP_DIR"
fi

mkdir -p data/original_data
cp "$TMP_DIR"/data/original_data/*.asc data/original_data/

echo "Data copied to data/original_data"
