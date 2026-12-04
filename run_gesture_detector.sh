#!/bin/sh
set -eu

usage() {
    echo "Usage: $0 <glove-http-url> [interval] [timeout] [confidence] [model.joblib]" >&2
    echo "Example: $0 http://192.168.4.1/telemetry 0.1 5 0.6" >&2
}

if [ "$#" -lt 1 ] || [ "$#" -gt 5 ]; then
    usage
    exit 2
fi

url=$1
interval=${2:-0.1}
timeout=${3:-5}
confidence=${4:-0.6}
model=${5:-client/ml/models/gesture_classifier.joblib}
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python="$repo_root/venv/bin/python"

if [ ! -x "$python" ]; then
    echo "Python environment not found at $python; create it and install requirements-ml.txt first." >&2
    exit 1
fi

cd "$repo_root"
exec "$python" -m client.ml.predict_live \
    --url "$url" \
    --interval "$interval" \
    --timeout "$timeout" \
    --confidence "$confidence" \
    --model "$model"
