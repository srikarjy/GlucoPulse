"""
Generate synthetic CGM patients whose readings end now.

    python -m scripts.synthetic_patients --out /path/to/dir

Writes `<id>.csv` (timestamp,glucose in UTC, the producer's `--source csv` format)
and `registry.json` (see serving/healthcare/synthetic.py). The facade refuses to
forecast from readings older than 15 minutes, so generate again before a demo.
The values are random curves, not a physiological model: use them to exercise
the system, never to judge forecast accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

STEP = timedelta(minutes=5)


def _curve(rng: random.Random, n: int) -> list[float]:
    base, swing = rng.uniform(110, 160), rng.uniform(20, 50)
    period, phase = rng.uniform(36, 72), rng.uniform(0, 2 * math.pi)
    noise, out = 0.0, []
    for i in range(n):
        noise = 0.8 * noise + rng.gauss(0, 2.0)
        value = base + swing * math.sin(2 * math.pi * i / period + phase) + noise
        out.append(round(min(400.0, max(40.0, value))))
    return out


def generate(out_dir: Path, patients: int = 3, hours: int = 24,
             now: Optional[datetime] = None, seed: int = 0,
             population: str = "t1d-aid") -> None:
    now = now or datetime.now(timezone.utc)
    end = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
    n = hours * 12
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = []
    for p in range(1, patients + 1):
        pid = f"synth-{p:03d}"
        rng = random.Random(f"{seed}:{pid}")
        with (out_dir / f"{pid}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "glucose"])
            for i, value in enumerate(_curve(rng, n)):
                ts = end - STEP * (n - 1 - i)
                w.writerow([ts.strftime("%Y-%m-%d %H:%M:%S"), value])
        registry.append({"id": pid, "population": population})
    (out_dir / "registry.json").write_text(json.dumps({"patients": registry}, indent=2) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--patients", type=int, default=3)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population", choices=["t1d-aid", "non-insulin"], default="t1d-aid")
    a = ap.parse_args(argv)
    generate(a.out, a.patients, a.hours, seed=a.seed, population=a.population)
    print(f"wrote {a.patients} synthetic patients to {a.out}")


if __name__ == "__main__":
    main()
