"""Run the full benchmark exactly as the product bake does and write its document as JSON.

    python scripts/benchmark_document.py OUT.json [--repeats 100] [--boot 2000] [--seed 0]

The run uses the default arms, one numerical thread and the shipped training corpus, and prints the elapsed
time. The JSON has sorted keys and no run-dependent field (the elapsed time goes to the terminal only), so
two runs write byte-identical files, which is what the determinism check compares.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blastfrag as bf  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    cpu_started = time.process_time()
    corpus = bf.load_training_corpus()
    result = bf.run_benchmark(corpus, bf.default_arms(), seed=args.seed, n_repeats=args.repeats, n_boot=args.boot)
    document = result.to_document()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out}: {time.perf_counter() - started:.1f} s wall, "
        f"{time.process_time() - cpu_started:.1f} s of processor time"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
