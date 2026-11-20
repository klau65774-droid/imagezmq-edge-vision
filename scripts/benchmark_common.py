"""Shared configuration, data loading, and report generation for benchmarks."""

import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime
import zmq

from imagezmq.sources import VideoFileFrameSource


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 20261120
    frames_a: int = 200
    duration_b: float = 3.0
    frames_d: int = 60
    output_dir: Path = Path("reports")


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    status: str
    metrics: dict[str, object]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "metrics": self.metrics,
            "notes": self.notes,
        }


def allocate_endpoint() -> str:
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.setsockopt(zmq.LINGER, 0)
    try:
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        return f"tcp://127.0.0.1:{port}"
    finally:
        socket.close()
        context.term()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(path: str | Path) -> str:
    root = Path(path)
    digest = hashlib.sha256()
    for candidate in sorted(root.rglob("*")):
        if candidate.is_file():
            digest.update(candidate.relative_to(root).as_posix().encode("utf-8"))
            digest.update(bytes.fromhex(sha256_file(candidate)))
    return digest.hexdigest()


def environment_metadata(*, include_datasets: bool = False) -> dict[str, object]:
    metadata: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pyzmq": zmq.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": onnxruntime.__version__,
    }
    if include_datasets:
        metadata["dataset_sha256"] = {
            "vtest.avi": sha256_file("datasets/vtest.avi"),
            "mobilenetv2-12.onnx": sha256_file("datasets/mobilenetv2-12.onnx"),
            "hagrid_sample": sha256_directory("datasets/hagrid_sample"),
        }
    return metadata


def load_video_frames(
    count: int,
    *,
    start_frame: int = 0,
    resize: tuple[int, int] | None = None,
) -> list[npt.NDArray[np.uint8]]:
    frames: list[npt.NDArray[np.uint8]] = []
    with VideoFileFrameSource("datasets/vtest.avi", start_frame=start_frame) as source:
        for _ in range(count):
            frame = source.read()
            if frame is None:
                raise RuntimeError("vtest.avi ended before the requested frame count")
            if resize is not None:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
            frames.append(cast("npt.NDArray[np.uint8]", frame))
    return frames


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _display(value: object) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), ensure_ascii=False)
    if value is None:
        return "null"
    return str(value)


def _markdown_table(headers: list[str], rows: list[list[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_display(cell) for cell in row) + " |" for row in rows)
    return lines


def write_reports(
    results: list[ScenarioResult],
    environment: dict[str, object],
    output_dir: str | Path,
) -> dict[str, object]:
    """Write JSON and Markdown exclusively from supplied measured objects."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "scenarios": {result.name: result.as_dict() for result in results},
    }
    safe_summary = cast("dict[str, object]", _json_safe(summary))
    (destination / "benchmark_summary.json").write_text(
        json.dumps(safe_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = ["# ImageZMQ Edge Benchmark Report", "", "## Environment", ""]
    lines.extend(
        _markdown_table(
            ["Field", "Value"],
            [[key, value] for key, value in environment.items()],
        )
    )
    for result in results:
        lines.extend(["", f"## Scenario {result.name}", "", f"Status: **{result.status}**", ""])
        scalar_rows = [
            [key, value]
            for key, value in result.metrics.items()
            if key != "variants" and not isinstance(value, (dict, list))
        ]
        if scalar_rows:
            lines.extend(_markdown_table(["Metric", "Value"], scalar_rows))
            lines.append("")
        variants = result.metrics.get("variants")
        if isinstance(variants, dict):
            variant_maps = {
                str(name): value for name, value in variants.items() if isinstance(value, dict)
            }
            metric_names = sorted(
                {str(key) for values in variant_maps.values() for key in values}
            )
            rows = [
                [metric, *[values.get(metric) for values in variant_maps.values()]]
                for metric in metric_names
            ]
            lines.extend(_markdown_table(["Metric", *variant_maps.keys()], rows))
            lines.append("")
        nested = [
            (key, value)
            for key, value in result.metrics.items()
            if key != "variants" and isinstance(value, dict)
        ]
        for key, value in nested:
            lines.extend([f"### {key}", ""])
            lines.extend(_markdown_table(["Field", "Value"], [[k, v] for k, v in value.items()]))
            lines.append("")
        for note in result.notes:
            lines.append(f"- {note}")
    (destination / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return safe_summary


def validate_summary(summary: dict[str, object], expected_config: BenchmarkConfig) -> None:
    """Fail a full run unless every required measured contract is present."""
    scenarios = cast("dict[str, dict[str, object]]", summary.get("scenarios"))
    if set(scenarios) != set("ABCDE"):
        raise ValueError("full summary must contain scenarios A-E")
    for name, scenario in scenarios.items():
        if scenario.get("status") != "passed":
            raise ValueError(f"Scenario {name} did not pass")
    environment = cast("dict[str, object]", summary.get("environment", {}))
    if not environment.get("python") or not environment.get("pyzmq"):
        raise ValueError("environment versions are missing")
    if not environment.get("dataset_sha256"):
        raise ValueError("dataset/model hashes are missing")

    a_metrics = cast("dict[str, object]", scenarios["A"]["metrics"])
    if a_metrics.get("frames") != expected_config.frames_a:
        raise ValueError("Scenario A frame count differs from configuration")
    c_metrics = cast("dict[str, object]", scenarios["C"]["metrics"])
    c_variants = cast("dict[str, dict[str, object]]", c_metrics["variants"])
    if c_variants["baseline"].get("blocked_during_outage") is not True:
        raise ValueError("Scenario C baseline did not exhibit observed outage blocking")
    if not isinstance(c_variants["reliable"].get("mttr_ms"), (int, float)):
        raise ValueError("Scenario C reliable MTTR is missing")
    if c_variants["reliable"]["mttr_ms"] <= 0:
        raise ValueError("Scenario C reliable MTTR must be positive")

    d_metrics = cast("dict[str, object]", scenarios["D"]["metrics"])
    if d_metrics.get("frames_per_sender") != expected_config.frames_d:
        raise ValueError("Scenario D frame count differs from configuration")
    if d_metrics.get("sender_count") != 3 or not d_metrics.get("inference_results"):
        raise ValueError("Scenario D lacks three senders or real inference results")
    thermal = cast("dict[str, object]", d_metrics.get("thermal", {}))
    if thermal.get("simulated") is not True:
        raise ValueError("Scenario D thermal data must be explicitly simulated")

    e_metrics = cast("dict[str, object]", scenarios["E"]["metrics"])
    if (
        e_metrics.get("cases") != 25
        or e_metrics.get("rejected") != 25
        or e_metrics.get("hub_crashes") != 0
        or e_metrics.get("liveness_valid") is not True
    ):
        raise ValueError("Scenario E requires 25 rejections, zero crashes, and valid liveness")
