#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
image_name=glove-edge-tpu

docker build \
    --platform linux/amd64 \
    --tag "$image_name" \
    --file "$repo_root/client/ml/edge_tpu/Dockerfile" \
    "$repo_root"

if [ "$#" -eq 0 ]; then
    set -- /bin/bash
fi

exec docker run --rm -it \
    --platform linux/amd64 \
    --device-cgroup-rule='c 189:* rmw' \
    --volume /dev/bus/usb:/dev/bus/usb \
    --volume "$repo_root:/workspace" \
    --workdir /workspace \
    "$image_name" \
    "$@"