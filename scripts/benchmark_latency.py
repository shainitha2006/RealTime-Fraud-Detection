from __future__ import annotations

"""Benchmark the online scoring path for Use Case #17.

Run from the project root:
    python scripts\benchmark_latency.py --samples 1000

This measures the scoring decision latency reported by the fraud engine, not
network/browser rendering time. It prints average, p50, p95, maximum and the
percentage of sampled decisions below the <50 ms target.
"""

import argparse
import os
import statistics

from backend.scoring import FraudScoringService
from backend.models import ScoredTransaction


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples must be >= 1")

    # Benchmark scoring without the human-visible 0.20s pseudo-stream throttle.
    os.environ["SENTINELPAY_STREAM_INTERVAL_SECONDS"] = "0"
    service = FraudScoringService()
    stream = service.ml_engine.stream_df
    if stream.empty:
        raise SystemExit("The streaming holdout is empty.")

    # Use the same transaction-construction path as the production generator
    # by consuming its first N scored records. Importing the generator keeps
    # this benchmark aligned with the actual pseudo-stream implementation.
    from backend.generator import transaction_generator

    generator = transaction_generator(service)
    latencies: list[float] = []

    for index in range(args.warmup + args.samples):
        scored: ScoredTransaction = next(generator)
        if index >= args.warmup:
            latencies.append(float(scored.latency_ms))

    latencies.sort()
    p50 = statistics.median(latencies)
    p95_index = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))) )
    p95 = latencies[p95_index]
    average = statistics.fmean(latencies)
    maximum = max(latencies)
    under_50 = sum(x < 50 for x in latencies) / len(latencies) * 100

    print("Use Case #17 — Online Scoring Latency Benchmark")
    print("=" * 52)
    print(f"Samples:              {len(latencies)}")
    print(f"Average:              {average:.2f} ms")
    print(f"P50:                  {p50:.2f} ms")
    print(f"P95:                  {p95:.2f} ms")
    print(f"Maximum:              {maximum:.2f} ms")
    print(f"Under 50 ms:         {under_50:.1f}%")
    print(f"Target:               <50 ms")
    print(f"STATUS:               {'PASS' if maximum < 50 and under_50 == 100.0 else 'REVIEW'}")
    return 0 if maximum < 50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
