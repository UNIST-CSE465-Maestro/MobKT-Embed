#!/usr/bin/env python3
"""Run the full Concept Profiler pipeline for one encoder.

Mirrors profiler/profiler_<encoder>.ipynb:
    1. build centroids on MMLU validation (n_per_subject=20)
    2. make source jsonl from MMLU test (n_per_subject=10) — cached
    3. profile source -> results/<encoder>_<topic_set>_<source_id>.json
"""
import argparse

import profiler as P

TOPIC_SET = "mmlu-all"
SOURCE_ID = "mmlu-test"
CENTROID_NPER = 20
SOURCE_NPER = 10
TAU = 0.03
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    centroid = P.CENTROIDS / f"{args.encoder}_{TOPIC_SET}.npz"
    if not centroid.exists():
        P.build_centroids(args.encoder, TOPIC_SET, "validation",
                          CENTROID_NPER, args.batch_size, SEED,
                          device=args.device)
    else:
        print(f"cached centroid: {centroid.name}")

    source = P.DATASETS / f"source_{SOURCE_ID}.jsonl"
    if not source.exists():
        P.make_source(SOURCE_ID, "test", SOURCE_NPER, SEED)
    else:
        print(f"cached source: {source.name}")

    P.profile_source(args.encoder, TOPIC_SET, SOURCE_ID, TAU,
                     args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
