"""Exercise pair building, one training epoch, and association evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parent


def run(script: str, *args: object) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(prefix="gatingnet-smoke-") as work:
        root = Path(work)
        pairs, checkpoint, metrics = (root / name for name in ("pairs.csv", "model.pt", "metrics.json"))
        run("generate_toy_mot.py", "--out-root", root / "toy", "--num-seqs", 3, "--num-frames", 24, "--num-objects", 5)
        run("build_pairs_from_mot.py", "--mot-root", root / "toy", "--out-csv", pairs)
        run("train_gatingnet.py", "--pair-csv", pairs, "--out-ckpt", checkpoint, "--epochs", 1, "--batch-size", 128)
        run("eval_gatingnet.py", "--pair-csv", pairs, "--ckpt", checkpoint, "--out-json", metrics)
        result = json.loads(metrics.read_text())
        for key in ("candidate_f1", "candidate_recall", "candidate_reduction", "assoc_f1"):
            if not 0 <= result[key] <= 1:
                raise RuntimeError(f"Invalid {key}: {result[key]}")
    print("Synthetic CPU smoke test passed.")


if __name__ == "__main__":
    main()
