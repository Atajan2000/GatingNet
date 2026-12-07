from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.eval import evaluate_from_files


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate GatingNet on association-only metrics.")
    p.add_argument("--pair-csv", type=Path, required=True, help="CSV with pair features + labels.")
    p.add_argument("--ckpt", type=Path, required=True, help="Model checkpoint path.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path.")
    p.add_argument("--batch-size", type=int, default=4096)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_from_files(
        pair_csv=args.pair_csv,
        ckpt_path=args.ckpt,
        out_json=args.out_json,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

