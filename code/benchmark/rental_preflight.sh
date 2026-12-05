#!/usr/bin/env bash
# Read-only GPU checks and a bounded download probe; no model is stored.
set -u
url='https://huggingface.co/bartowski/gemma-4-12B-it-GGUF/resolve/main/gemma-4-12B-it-Q4_K_M.gguf'
printf '%s\n' '--- GPU ---'
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi; then
  printf '%s\n' 'GPU unavailable. Stop and check the instance.' >&2
  exit 1
fi
printf '%s\n' '--- Free disk ---'
df -h /workspace 2>/dev/null || df -h .
printf '%s\n' '--- Hugging Face transfer probe (maximum 25 seconds) ---'
stats=$(curl -fL -sS --connect-timeout 10 --max-time 25 --range 0-33554431 -o /dev/null -w '%{http_code} %{size_download} %{time_total} %{speed_download}' "$url")
status=$?
printf '\nHTTP bytes seconds bytes_per_second: %s\n' "$stats"
if [ "$status" -ne 0 ] && [ "$status" -ne 28 ]; then
  printf 'Probe failed with curl status %s. Do not start the full download.\n' "$status" >&2
  exit 1
fi
printf '%s\n' 'Compare observed bytes/sec with the advertised connection; HTTP 200/206 is expected. Estimate 7.66 GB divided by bytes/sec. This is a single-connection test, not proof of a host fault.'
