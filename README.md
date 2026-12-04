# ML model setup instructions

## Train the gesture classifier

The trainer uses four labeled captures: `wave`, `up` (thumbs up), `down`
(thumbs down), and `handshake`. Each raw firmware `Sensor,...` capture is split
into non-overlapping 10-sample windows. Pass alternate files with `--wave`,
`--up`, `--down`, and `--handshake`.

```sh
python3 -m venv venv
venv/bin/python -m pip install -r requirements-ml.txt
venv/bin/python -m client.ml.train_wave
```

The trainer reports stratified holdout accuracy and saves the fitted model
bundle to `client/ml/models/gesture_classifier.joblib`. Its default input files
are the top-level `wave`, `up`, `down`, and `handshake` captures.

## Live gesture detection

Run the model against the glove's HTTP telemetry endpoint with:

```sh
./run_gesture_detector.sh http://192.168.4.1/telemetry
```

Replace the example URL with the glove's telemetry URL. Optional positional
arguments are polling interval, request timeout, confidence threshold, and
model path, in that order.

The script consumes firmware `Sensor,...` CSV responses, prints a result for
each complete 10-sample window, and reports `No Gesture` when the strongest
class probability is below `--confidence` (default `0.6`). Press Ctrl+C to stop.

## Edge TPU environment

The Coral workflow is isolated in a Debian-based Docker image, separate from
the host training `venv/`. It includes TensorFlow for training and quantization,
the standard Edge TPU runtime, PyCoral, and the Edge TPU compiler. To train on
the same four captures and compile the model, run this from the repository root:

```sh
./client/ml/edge_tpu/run.sh python3 client/ml/edge_tpu/train_edge_tpu.py
```

The command evaluates a stratified holdout, trains a small neural network, and
generates these files under `client/ml/models/`:

- `gesture_classifier_int8.tflite`: fully quantized int8 model.
- `gesture_classifier_int8_edgetpu.tflite`: model compiled for the Edge TPU.
- `gesture_classifier_int8.json`: class labels and feature normalization values
	needed to prepare model inputs consistently.

To open a shell instead, run `./client/ml/edge_tpu/run.sh`. Inside the container,
verify the accelerator is visible with:

```sh
python3 -c 'from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())'
```

Pass any command after the script to execute it in the container. Docker must
be running, and the host user needs permission to access Docker and the USB
device. The container uses Debian 10 and Python 3.7 to match Coral's documented
PyCoral platform; Debian 10 is end-of-life, so keep this image isolated and
rebuild it only from trusted package sources.
