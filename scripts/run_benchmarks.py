"""Run reproducible real-data ImageZMQ edge benchmarks."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_common import (
    BenchmarkConfig,
    ScenarioResult,
    environment_metadata,
    validate_summary,
    write_reports,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="A,B,C,D,E", help="comma-separated A-E")
    parser.add_argument("--frames-a", type=int, default=200)
    parser.add_argument("--duration-b", type=float, default=3.0)
    parser.add_argument("--frames-d", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    selected = {name.strip().upper() for name in args.scenarios.split(",") if name.strip()}
    if not selected or not selected <= set("ABCDE"):
        raise SystemExit("--scenarios must contain only A,B,C,D,E")
    if args.frames_a < 1 or args.frames_d < 1 or args.duration_b <= 0:
        raise SystemExit("frame counts and duration must be positive")
    config = BenchmarkConfig(
        seed=args.seed,
        frames_a=args.frames_a,
        duration_b=args.duration_b,
        frames_d=args.frames_d,
        output_dir=args.output_dir,
    )
    results: list[ScenarioResult] = []
    if "A" in selected or "B" in selected:
        from scripts.scenario_ab import run_scenario_a, run_scenario_b

        if "A" in selected:
            results.append(run_scenario_a(config))
        if "B" in selected:
            results.append(run_scenario_b(config))
    if "C" in selected:
        from scripts.scenario_c import run_scenario_c

        results.append(run_scenario_c(config))
    if "D" in selected:
        from scripts.scenario_d import run_scenario_d

        results.append(run_scenario_d(config))
    if "E" in selected:
        from scripts.scenario_e import run_scenario_e

        results.append(run_scenario_e(config))
    order = {name: index for index, name in enumerate("ABCDE")}
    results.sort(key=lambda result: order[result.name])
    summary = write_reports(
        results,
        environment_metadata(include_datasets=True),
        config.output_dir,
    )
    if selected == set("ABCDE"):
        validate_summary(summary, config)
    for name, result in summary["scenarios"].items():
        print(f"Scenario {name}: {result['status']}")
    print(f"Reports: {config.output_dir / 'benchmark_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
