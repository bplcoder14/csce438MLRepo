FROM debian:buster-slim

ENV DEBIAN_FRONTEND=noninteractive

COPY client/ml/edge_tpu/requirements.txt /tmp/edge-tpu-requirements.txt

RUN printf '%s\n' \
        'deb http://archive.debian.org/debian buster main' \
        'deb http://archive.debian.org/debian-security buster/updates main' \
        > /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
    && curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
        -o /tmp/coral-edgetpu-key.asc \
    && gpg --dearmor \
        -o /usr/share/keyrings/coral-edgetpu.gpg /tmp/coral-edgetpu-key.asc \
    && printf '%s\n' \
        'deb [signed-by=/usr/share/keyrings/coral-edgetpu.gpg] https://packages.cloud.google.com/apt coral-edgetpu-stable main' \
        > /etc/apt/sources.list.d/coral-edgetpu.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends \
        edgetpu-compiler \
        libedgetpu1-std \
        python3 \
        python3-pip \
        python3-pycoral \
    && python3 -m pip install --no-cache-dir \
        'pip<24' 'setuptools<58' 'wheel<0.42' \
    && python3 -m pip install --no-cache-dir \
        -r /tmp/edge-tpu-requirements.txt \
    && rm -rf /var/lib/apt/lists/* /tmp/coral-edgetpu-key.asc

WORKDIR /workspace
CMD ["/bin/bash"]