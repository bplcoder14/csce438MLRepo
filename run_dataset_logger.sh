#!/bin/sh
set -eu

usage() {
    echo "Usage: $0 <glove-http-url> <gesture-label> [output.csv] [interval] [timeout]" >&2
    echo "Example: $0 http://192.168.4.1/telemetry wave data/wave.csv 0.1 5" >&2
}

if [ "$#" -lt 2 ] || [ "$#" -gt 5 ]; then
    usage
    exit 2
fi

url=$1
label=$2
output=${3:-data/gesture_samples.csv}
interval=${4:-0.1}
timeout=${5:-5}
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

exec python3 -m client.ml.dataset_logger \
    --url "$url" \
    --label "$label" \
    --output "$output" \
    --interval "$interval" \
    --timeout "$timeout"
