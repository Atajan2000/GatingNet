from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _clip_box(x: float, y: float, w: float, h: float, width: int, height: int):
    x = max(0.0, min(x, width - w - 1))
    y = max(0.0, min(y, height - h - 1))
    return x, y, w, h


def generate_sequence(
    seq_dir: Path,
    num_frames: int,
    num_objects: int,
    width: int,
    height: int,
    recall: float,
    fp_rate: float,
    noise_pos: float,
    noise_size: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    gt_rows = []
    det_rows = []
    # state: x, y, w, h, vx, vy
    states = []
    for _ in range(num_objects):
        w = float(rng.uniform(35, 80))
        h = float(rng.uniform(80, 180))
        x = float(rng.uniform(0, width - w - 1))
        y = float(rng.uniform(0, height - h - 1))
        vx = float(rng.uniform(-4, 4))
        vy = float(rng.uniform(-2, 2))
        states.append([x, y, w, h, vx, vy])

    for frame in range(1, num_frames + 1):
        for tid, st in enumerate(states, start=1):
            x, y, w, h, vx, vy = st
            x += vx + float(rng.normal(0, 0.4))
            y += vy + float(rng.normal(0, 0.4))
            if x < 0 or x + w > width:
                vx = -vx
            if y < 0 or y + h > height:
                vy = -vy
            x, y, w, h = _clip_box(x, y, w, h, width, height)
            states[tid - 1] = [x, y, w, h, vx, vy]

            gt_rows.append([frame, tid, x, y, w, h, 1, 1, 1])

            if rng.random() < recall:
                nx = x + float(rng.normal(0, noise_pos))
                ny = y + float(rng.normal(0, noise_pos))
                nw = max(8.0, w + float(rng.normal(0, noise_size)))
                nh = max(8.0, h + float(rng.normal(0, noise_size)))
                nx, ny, nw, nh = _clip_box(nx, ny, nw, nh, width, height)
                conf = float(rng.uniform(0.55, 0.99))
                det_rows.append([frame, -1, nx, ny, nw, nh, conf, -1, -1, -1])

        false_count = int(rng.poisson(fp_rate))
        for _ in range(false_count):
            w = float(rng.uniform(25, 90))
            h = float(rng.uniform(50, 200))
            x = float(rng.uniform(0, width - w - 1))
            y = float(rng.uniform(0, height - h - 1))
            conf = float(rng.uniform(0.2, 0.8))
            det_rows.append([frame, -1, x, y, w, h, conf, -1, -1, -1])

    (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
    (seq_dir / "det").mkdir(parents=True, exist_ok=True)
    gt_txt = "\n".join(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) for row in gt_rows)
    det_txt = "\n".join(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) for row in det_rows)
    (seq_dir / "gt" / "gt.txt").write_text(gt_txt + "\n", encoding="utf-8")
    (seq_dir / "det" / "det.txt").write_text(det_txt + "\n", encoding="utf-8")
    seqinfo = (
        "[Sequence]\n"
        f"name={seq_dir.name}\n"
        "imDir=img1\n"
        "frameRate=30\n"
        f"seqLength={num_frames}\n"
        f"imWidth={width}\n"
        f"imHeight={height}\n"
        "imExt=.jpg\n"
    )
    (seq_dir / "seqinfo.ini").write_text(seqinfo, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate toy MOT data for GatingNet smoke testing.")
    p.add_argument("--out-root", type=Path, default=Path("data/toy_mot"))
    p.add_argument("--num-seqs", type=int, default=3)
    p.add_argument("--num-frames", type=int, default=200)
    p.add_argument("--num-objects", type=int, default=18)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--recall", type=float, default=0.9)
    p.add_argument("--fp-rate", type=float, default=10.0)
    p.add_argument("--noise-pos", type=float, default=8.0)
    p.add_argument("--noise-size", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    for s in range(args.num_seqs):
        seq_name = f"TOY-{s + 1:02d}"
        seq_dir = args.out_root / seq_name
        generate_sequence(
            seq_dir=seq_dir,
            num_frames=args.num_frames,
            num_objects=args.num_objects,
            width=args.width,
            height=args.height,
            recall=args.recall,
            fp_rate=args.fp_rate,
            noise_pos=args.noise_pos,
            noise_size=args.noise_size,
            seed=args.seed + s,
        )
    print(f"Generated {args.num_seqs} synthetic MOT sequences under {args.out_root}")


if __name__ == "__main__":
    main()

