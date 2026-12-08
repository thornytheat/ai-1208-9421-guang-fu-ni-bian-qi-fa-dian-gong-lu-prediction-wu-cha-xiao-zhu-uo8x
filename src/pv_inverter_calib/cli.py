from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .engine import (
    SolarCalibrationEngine,
    run_bench,
    run_demo,
    run_drift_replay_bench,
    run_fuzz,
)
from .server import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pv_inverter_calib",
        description="Solar inverter forecast-error calibration and curtailment service.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end solar calibration demo workflow")
    p_demo.add_argument("--data-dir", default=None, help="Optional persistent directory")

    p_bench = sub.add_parser("bench", help="Run scaled throughput and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1500, help="Number of telemetry records")

    p_fuzz = sub.add_parser("fuzz", help="Run numerical stability and invariance fuzz suite")
    p_fuzz.add_argument("--seed", type=int, default=42, help="PRNG seed")

    p_replay = sub.add_parser(
        "drift-replay",
        help="Replay a large multi-array drift workload with retractions and check the memory/latency envelope",
    )
    p_replay.add_argument("--arrays", type=int, default=4, help="Number of arrays")
    p_replay.add_argument("--per-array", type=int, default=10000, help="Observations per array")
    p_replay.add_argument("--seed", type=int, default=20261208, help="PRNG seed")
    p_replay.add_argument(
        "--retraction-rate",
        type=int,
        default=200,
        help="Withdraw one observation every N daylight steps (0 disables retractions)",
    )

    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--data-dir", default=None, help="Writable SQLite ledger directory")
    p_serve.add_argument("--config", default=None, help="Optional JSON profile config path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo(data_dir=args.data_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        payload = run_bench(items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "fuzz":
        payload = run_fuzz(seed=args.seed)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("all_invariants_passed") else 1

    if args.command == "drift-replay":
        payload = run_drift_replay_bench(
            arrays=args.arrays,
            per_array=args.per_array,
            seed=args.seed,
            retraction_rate=args.retraction_rate,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("envelope_ok") else 1

    if args.command == "serve":
        cfg_path = Path(args.config) if args.config else None
        engine = SolarCalibrationEngine(data_dir=args.data_dir, config_path=cfg_path)
        httpd = create_server(host=args.host, port=args.port, engine=engine)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            engine.close()
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
