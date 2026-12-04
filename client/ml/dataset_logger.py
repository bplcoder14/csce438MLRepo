"""Poll glove telemetry over HTTP and append labeled CSV samples."""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


class DatasetLogger:
    """Append validated sensor samples to a CSV dataset."""

    FIELDNAMES = (
        "timestamp_ms",
        "label",
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "roll",
        "pitch",
        "yaw",
        "mid",
        "ring",
        "thumb_bend",
        "thumb_splay",
    )

    _GROUPS = {
        "acceleration": ("accel_x", "accel_y", "accel_z"),
        "gyroscope": ("gyro_x", "gyro_y", "gyro_z"),
        "orientation": ("roll", "pitch", "yaw"),
        "flex": ("mid", "ring", "thumb_bend", "thumb_splay"),
    }

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def log_sample(self, payload: Mapping[str, Any], label: str) -> None:
        """Validate and append one labeled sensor sample to the CSV."""
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")

        row: dict[str, str | float] = {
            "timestamp_ms": self._timestamp(payload.get("timestamp")),
            "label": label.strip(),
        }
        for group, fields in self._GROUPS.items():
            values = self._group_values(payload, group, fields)
            for field, value in zip(fields, values):
                row[field] = self._number(value, field)

        with self._lock:
            write_header = (
                not self.output_path.exists()
                or self.output_path.stat().st_size == 0
            )
            with self.output_path.open(
                "a+", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(file, fieldnames=self.FIELDNAMES)
                if write_header:
                    writer.writeheader()
                else:
                    self._validate_header(file)
                writer.writerow(row)

    @staticmethod
    def _timestamp(value: Any) -> str:
        if value is None:
            raise ValueError("payload is missing firmware timestamp")
        if isinstance(value, bool):
            raise ValueError("timestamp must be a non-negative integer")
        try:
            timestamp = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "timestamp must be a non-negative integer"
            ) from error
        if timestamp < 0:
            raise ValueError("timestamp must be a non-negative integer")
        return str(timestamp)

    @classmethod
    def _group_values(
        cls,
        payload: Mapping[str, Any],
        group: str,
        fields: tuple[str, ...],
    ) -> list[Any]:
        value = payload.get(group)
        if isinstance(value, Mapping):
            axis_names = ("x", "y", "z") if len(fields) == 3 else fields
            try:
                return [value[axis] for axis in axis_names]
            except KeyError as error:
                raise ValueError(
                    f"{group} is missing required value {error.args[0]!r}"
                ) from error
        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes, bytearray))
            and len(value) == len(fields)
        ):
            return list(value)
        if value is not None:
            raise ValueError(
                f"{group} must contain exactly {len(fields)} values"
            )
        if all(field in payload for field in fields):
            return [payload[field] for field in fields]
        missing = [field for field in fields if field not in payload]
        raise ValueError(
            f"payload is missing required sensor values: {', '.join(missing)}"
        )

    @staticmethod
    def _number(value: Any, field: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field} must be a finite number") from error
        if not math.isfinite(number):
            raise ValueError(f"{field} must be a finite number")
        return number

    def _validate_header(self, file: Any) -> None:
        file.seek(0)
        header = next(csv.reader(file), [])
        if header != list(self.FIELDNAMES):
            raise ValueError(
                f"{self.output_path} does not have the expected dataset header"
            )


def parse_sensor_line(line: str | bytes) -> dict[str, Any] | None:
    """Parse one firmware ``Sensor,...`` CSV record, ignoring other lines."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="strict")
    values = next(csv.reader([line.strip()]), [])
    if not values or values[0].strip() != "Sensor":
        return None
    if len(values) != 15:
        raise ValueError(
            f"Sensor record must have 15 comma-separated fields; got {len(values)}"
        )

    try:
        timestamp = int(values[1])
    except ValueError as error:
        raise ValueError("Sensor timestamp must be an unsigned integer") from error
    if timestamp < 0:
        raise ValueError("Sensor timestamp must be an unsigned integer")

    try:
        numbers = [float(value) for value in values[2:]]
    except ValueError as error:
        raise ValueError("Sensor record contains a non-numeric field") from error
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("Sensor record contains a non-finite field")

    return {
        "timestamp": timestamp,
        "acceleration": numbers[0:3],
        "gyroscope": numbers[3:6],
        "orientation": numbers[6:9],
        "flex": numbers[9:13],
    }


def parse_sensor_response(body: str | bytes) -> list[dict[str, Any]]:
    """Parse all firmware sensor records in a possibly multi-line HTTP body."""
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="strict")

    samples = []
    for line in body.splitlines():
        if not line.strip():
            continue
        payload = parse_sensor_line(line)
        if payload is not None:
            samples.append(payload)

    if not samples:
        raise ValueError("HTTP response contains no firmware Sensor CSV records")
    return samples


def _format_vector(values: Sequence[float]) -> str:
    return f"({', '.join(f'{value:8.3f}' for value in values)})"


def record_http_samples(
    endpoint: str,
    output_path: str | Path,
    label: str,
    interval: float = 0.1,
    timeout: float = 5.0,
) -> None:
    """Poll an HTTP endpoint returning firmware ``Sensor,...`` CSV records."""
    if not endpoint.startswith(("http://", "https://")):
        raise ValueError("endpoint must be an HTTP or HTTPS URL")
    if interval <= 0:
        raise ValueError("polling interval must be greater than zero")
    if timeout <= 0:
        raise ValueError("request timeout must be greater than zero")

    logger = DatasetLogger(output_path)
    sample_count = 0
    label_width = max(12, len(label))
    print(f"Connecting to glove telemetry at {endpoint}...", flush=True)
    print(
        f"{'#':>6}  {'label':<{label_width}}  {'timestamp_ms':>12}  "
        f"{'acceleration (x, y, z)':>28}  {'gyroscope (x, y, z)':>28}  "
        f"{'orientation (r, p, y)':>28}  {'flex (mid, ring, bend, splay)':>40}",
        flush=True,
    )
    print(
        f"{'-' * 6}  {'-' * label_width}  {'-' * 12}  "
        f"{'-' * 28}  {'-' * 28}  {'-' * 28}  {'-' * 40}",
        flush=True,
    )
    while True:
        with urlopen(endpoint, timeout=timeout) as response:
            body = response.read()
        if body.strip():
            for payload in parse_sensor_response(body):
                logger.log_sample(payload, label)
                sample_count += 1
                print(
                    f"{sample_count:6d}  {label:<{label_width}}  "
                    f"{payload['timestamp']:>12}  "
                    f"{_format_vector(payload['acceleration'])}  "
                    f"{_format_vector(payload['gyroscope'])}  "
                    f"{_format_vector(payload['orientation'])}  "
                    f"{_format_vector(payload['flex'])}",
                    flush=True,
                )
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Poll the glove's HTTP Sensor CSV endpoint and log a dataset."
    )
    parser.add_argument(
        "--url",
        default="http://<glove-ip>:<port>/telemetry",
        help="HTTP URL returning one Sensor CSV record (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default="data/gesture_samples.csv",
        help="CSV file to append samples to (default: %(default)s)",
    )
    parser.add_argument(
        "--label",
        required=True,
        help="gesture label assigned to this recording session",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="delay between HTTP requests in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP request timeout in seconds (default: %(default)s)",
    )
    args = parser.parse_args()
    if "<" in args.url or ">" in args.url:
        parser.error("replace the URL template with the glove's HTTP endpoint")

    try:
        record_http_samples(
            args.url,
            args.output,
            args.label,
            interval=args.interval,
            timeout=args.timeout,
        )
    except KeyboardInterrupt:
        print("Stopped recording.")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        parser.exit(1, f"HTTP telemetry error: {error}\n")


if __name__ == "__main__":
    main()
