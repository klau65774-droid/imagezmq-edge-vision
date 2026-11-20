"""Benchmark report, hashing, and reduced-scenario tests."""

import json
from pathlib import Path

import pytest

from imagezmq.protocol import ProtocolError, decode_frame
from scripts.benchmark_common import (
    BenchmarkConfig,
    ScenarioResult,
    environment_metadata,
    sha256_file,
    validate_summary,
    write_reports,
)
from scripts.scenario_ab import run_scenario_a, run_scenario_b
from scripts.scenario_c import run_scenario_c
from scripts.scenario_d import run_scenario_d
from scripts.scenario_e import build_benchmark_fuzz_vectors, run_scenario_e


def test_report_writer_uses_measured_values(tmp_path: Path) -> None:
    result = ScenarioResult(
        name="A",
        status="passed",
        metrics={"measured_mbps": 12.34, "identical_psnr": float("inf")},
        notes=["test"],
    )
    summary = write_reports([result], {"platform": "test"}, tmp_path)
    assert summary["scenarios"]["A"]["metrics"]["measured_mbps"] == 12.34
    assert summary["scenarios"]["A"]["metrics"]["identical_psnr"] is None
    json_text = (tmp_path / "benchmark_summary.json").read_text(encoding="utf-8")
    markdown = (tmp_path / "benchmark_report.md").read_text(encoding="utf-8")
    assert "12.34" in json_text
    assert "12.34" in markdown
    json.loads(json_text)


def test_hash_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "known.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    config = BenchmarkConfig()
    assert config.seed == 20261120
    assert config.frames_a == 200
    assert config.frames_d == 60
    metadata = environment_metadata()
    assert metadata["python"]
    assert metadata["pyzmq"]


@pytest.mark.timeout(30)
def test_reduced_a_b_scenarios_emit_real_measurements(tmp_path: Path) -> None:
    config = BenchmarkConfig(frames_a=4, duration_b=0.4, output_dir=tmp_path)
    scenario_a = run_scenario_a(config)
    scenario_b = run_scenario_b(config)
    assert scenario_a.metrics["frames"] == 4
    assert scenario_a.metrics["variants"]["reliable_raw"]["frames"] == 4
    assert scenario_a.metrics["variants"]["baseline_raw"]["wire_bytes"] > 0
    assert scenario_b.metrics["variants"]["baseline"]["produced"] > 0
    assert scenario_b.metrics["variants"]["reliable"]["queue_high_water"] <= 4


def test_benchmark_fuzz_vectors_are_25_unique_rejections() -> None:
    vectors = build_benchmark_fuzz_vectors()
    assert len(vectors) == 25
    assert len({vector.name for vector in vectors}) == 25
    for vector in vectors:
        with pytest.raises(ProtocolError):
            decode_frame(vector.header, vector.payload)


@pytest.mark.timeout(40)
def test_reduced_c_d_e_scenarios_are_end_to_end(tmp_path: Path) -> None:
    config = BenchmarkConfig(frames_d=4, output_dir=tmp_path)
    scenario_c = run_scenario_c(config)
    scenario_d = run_scenario_d(config)
    scenario_e = run_scenario_e(config)
    baseline = scenario_c.metrics["variants"]["baseline"]
    reliable = scenario_c.metrics["variants"]["reliable"]
    assert baseline["blocked_during_outage"] is True
    assert reliable["mttr_ms"] > 0
    assert scenario_d.metrics["sender_count"] == 3
    assert scenario_d.metrics["thermal"]["simulated"] is True
    assert scenario_d.metrics["inference_results"] > 0
    assert scenario_e.metrics["rejected"] == 25
    assert scenario_e.metrics["hub_crashes"] == 0
    assert scenario_e.metrics["liveness_valid"] is True


def test_full_summary_validator_checks_contract() -> None:
    scenarios = {
        "A": {"status": "passed", "metrics": {"frames": 2}},
        "B": {"status": "passed", "metrics": {}},
        "C": {
            "status": "passed",
            "metrics": {
                "variants": {
                    "baseline": {"blocked_during_outage": True},
                    "reliable": {"mttr_ms": 10},
                }
            },
        },
        "D": {
            "status": "passed",
            "metrics": {
                "frames_per_sender": 1,
                "sender_count": 3,
                "inference_results": 1,
                "thermal": {"simulated": True},
            },
        },
        "E": {
            "status": "passed",
            "metrics": {
                "cases": 25,
                "rejected": 25,
                "hub_crashes": 0,
                "liveness_valid": True,
            },
        },
    }
    summary = {
        "environment": {"python": "3.12", "pyzmq": "27", "dataset_sha256": {"x": "y"}},
        "scenarios": scenarios,
    }
    validate_summary(summary, BenchmarkConfig(frames_a=2, frames_d=1))
    scenarios["E"]["metrics"]["hub_crashes"] = 1
    with pytest.raises(ValueError, match="Scenario E"):
        validate_summary(summary, BenchmarkConfig(frames_a=2, frames_d=1))
