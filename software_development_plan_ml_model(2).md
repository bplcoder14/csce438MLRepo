# Software Development Plan

## Gesture Recognition Classifier (`ML`) — Python Implementation Plan

### Scope and Objectives

The `ML` subsystem is implemented entirely in Python, leveraging the scientific computing ecosystem (`scikit-learn`, `numpy`, `PySide6`) to parse incoming telemetry from the `PICO` microcontroller, transform sensor streams into feature matrices, train a Random Forest classifier, and perform real-time gesture inference within the `CLIENT` desktop application.

All Python code produced for this subsystem strictly adheres to the PEP 8 style guidelines and the project-specific C and Python rules established in the \[Implementation Style Sheet\].

### Functional Alignment

| Req # | Component | Details | Python Implementation Focus | 
| ----- | ----- | ----- | ----- | 
| E.8 | ML | Classify 8 gestures (waving, handshake, thumbs up/down, peace, rock, paper, scissors). | Multi-class `RandomForestClassifier` model trained via `scikit-learn`. | 
| E.9 | ML | Report "No Gesture" for untrained hand positions. | Prediction probability thresholding (`predict_proba`) and rejection logic. | 
| E.10 | ML | Predict gestures within 5 seconds of receiving data. | Asynchronous prediction execution on Python worker threads. | 
| E.11 | ML | Achieve $\ge 90\%$ accuracy on holdout test set. | Stratified train/test splitting and hyperparameter tuning with `joblib`. | 

### Python Package Architecture

Following Rule R.2.1 (snake_case file names) and Rule R.2.4 (CamelCase class names), the ML subsystem is organized into the following Python package structure:

```
client/
├── ml/
│   ├── __init__.py
│   ├── dataset_logger.py     # Class: DatasetLogger
│   ├── feature_extractor.py  # Class: FeatureExtractor
│   ├── trainer.py            # Class: ModelTrainer
│   ├── classifier.py         # Class: GestureClassifier
│   └── models/
│       └── random_forest.joblib

```

### Module Responsibilities

1. **`dataset_logger.py` (`DatasetLogger`)**

   * Listens to sensor payloads emitted by the Pico firmware over HTTP/WebSocket.

   * Serializes raw telemetry (4x flex ADC values, 6-axis IMU acceleration/gyroscope readings, and estimated roll/pitch/yaw) into CSV or Parquet data frames for offline training.

2. **`feature_extractor.py` (`FeatureExtractor`)**

   * Accepts incoming streaming samples and applies sliding window transformations.

   * Computes statistical aggregates per window (mean, standard deviation, min, max, peak-to-peak amplitude) across all sensor channels.

   * Returns a flattened 1D `numpy.ndarray` suitable for model evaluation.

3. **`trainer.py` (`ModelTrainer`)**

   * Loads labeled datasets, handles train/test splitting using `scikit-learn.model_selection.train_test_split`, and fits a `RandomForestClassifier`.

   * Evaluates feature importance and optimizes tree depth (`max_depth`) and estimator counts (`n_estimators`).

   * Serializes trained model artifacts using `joblib`.

4. **`classifier.py` (`GestureClassifier`)**

   * Loads saved `.joblib` model weights at application startup.

   * Exposes a thread-safe `predict_gesture(sensor_window)` method.

   * Checks max class probability; if below confidence threshold $T_{\text{conf}}$, returns `None` ("No Gesture Detected").

### Development Workflow & Milestone Schedule

1. **Phase 1: Environment & Package Setup**

   * Establish virtual environment (`venv`) with core dependencies (`scikit-learn`, `numpy`, `joblib`, `PySide6`).

   * Define interface contracts and data classes for raw sensor frames.

2. **Phase 2: Data Collection Tooling**

   * Complete `dataset_logger.py` to record labeled gesture sessions from the physical glove hardware.

   * Gather balanced samples across team members to ensure cross-user generalization.

3. **Phase 3: Model Training & Validation Pipeline**

   * Construct training pipeline in `trainer.py`.

   * Run offline evaluation script (`evaluate.py`) to verify $\ge 90\%$ accuracy on held-out test datasets (Requirement E.11).

4. **Phase 4: Client GUI Integration**

   * Instantiate `GestureClassifier` inside a dedicated PySide6 worker thread to prevent blocking the primary UI/3D rendering loop.

   * Emit Qt signals (`gesture_recognized(str)`) to update the GUI overlay in real time.

### Quality Assurance & Verification

In accordance with the \[Test Plan\], testing of Python modules follows peer-review validation:

* **T.8 & T.11 (Accuracy Verification)**: Evaluated via automated unit tests running model validation scripts on independent test datasets.

* **T.9 (Null Class Rejection)**: Tested by passing unlearned movement patterns into `predict_gesture()` and verifying return output maps to `None`.

* **T.10 (Latency Verification)**: Measured using Python's `time.perf_counter()` around the `predict_gesture()` block to guarantee execution times stay well under the 5-second maximum constraint.