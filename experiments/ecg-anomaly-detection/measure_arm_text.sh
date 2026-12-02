#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

command -v arm-none-eabi-gcc >/dev/null
command -v arm-none-eabi-size >/dev/null

printf 'Compiler: '
arm-none-eabi-gcc --version | head -n 1
printf 'Flags: -mcpu=cortex-m4 -mthumb -std=c99 -O2 -c\n'
printf '\nModel  .text_bytes\n'

for model in edge tiny; do
    source_file="$SCRIPT_DIR/results/ecg_${model}.c"
    object_file="$BUILD_DIR/ecg_${model}.o"

    arm-none-eabi-gcc \
        -mcpu=cortex-m4 \
        -mthumb \
        -std=c99 \
        -O2 \
        -c "$source_file" \
        -o "$object_file"

    text_bytes="$(arm-none-eabi-size -A "$object_file" | awk '$1 == ".text" { print $2 }')"
    if [[ -z "$text_bytes" ]]; then
        printf 'Could not read .text size for %s\n' "$model" >&2
        exit 1
    fi

    printf '%-6s %s\n' "$model" "$text_bytes"
done
