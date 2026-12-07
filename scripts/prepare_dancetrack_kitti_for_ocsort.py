from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from collections import defaultdict


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_seqinfo(path: Path, name: str, seq_len: int, width: int, height: int, frame_rate: int = 30) -> None:
    text = (
        "[Sequence]\n"
        f"name={name}\n"
        "imDir=img1\n"
        f"frameRate={frame_rate}\n"
        f"seqLength={seq_len}\n"
        f"imWidth={width}\n"
        f"imHeight={height}\n"
        "imExt=.jpg\n"
    )
    path.write_text(text, encoding="utf-8")


def prepare_dancetrack(src_val_root: Path, out_root: Path) -> dict:
    ensure_dir(out_root)
    seq_stats = {}
    for seq_dir in sorted([p for p in src_val_root.iterdir() if p.is_dir()]):
        gt_src = seq_dir / "gt" / "gt.txt"
        if not gt_src.exists():
            continue
        out_seq = out_root / seq_dir.name
        out_gt = out_seq / "gt"
        out_det = out_seq / "det"
        ensure_dir(out_gt)
        ensure_dir(out_det)

        gt_lines = [ln.strip() for ln in gt_src.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        (out_gt / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")

        det_lines = []
        max_frame = 0
        max_x2 = 0.0
        max_y2 = 0.0
        for ln in gt_lines:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 6:
                continue
            fr = int(float(parts[0]))
            x = float(parts[2]); y = float(parts[3]); w = float(parts[4]); h = float(parts[5])
            det_lines.append(f"{fr},-1,{x:.3f},{y:.3f},{w:.3f},{h:.3f},1.0,-1,-1,-1")
            max_frame = max(max_frame, fr)
            max_x2 = max(max_x2, x + w)
            max_y2 = max(max_y2, y + h)
        (out_det / "det.txt").write_text("\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8")

        seqinfo_src = seq_dir / "seqinfo.ini"
        if seqinfo_src.exists():
            shutil.copyfile(seqinfo_src, out_seq / "seqinfo.ini")
        else:
            width = int(max(1.0, max_x2))
            height = int(max(1.0, max_y2))
            write_seqinfo(out_seq / "seqinfo.ini", seq_dir.name, max_frame, width, height, frame_rate=20)

        seq_stats[seq_dir.name] = {"seq_len": max_frame, "num_gt": len(gt_lines), "num_det": len(det_lines)}
    return seq_stats


def prepare_kitti(labels_dir: Path, det_csv_path: Path, out_root: Path, ped_only: bool = True) -> dict:
    ensure_dir(out_root)

    det_by_seq_frame = defaultdict(list)
    with det_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = row.get("sequence", "").strip()
            if not seq:
                continue
            cls = (row.get("class_name", "") or "").strip().lower()
            if ped_only and cls != "pedestrian":
                continue
            try:
                frame = int(float(row.get("frame", "0")))
                x1 = float(row.get("x1", "0"))
                y1 = float(row.get("y1", "0"))
                x2 = float(row.get("x2", "0"))
                y2 = float(row.get("y2", "0"))
                conf = float(row.get("confidence", "1"))
            except ValueError:
                continue
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            det_by_seq_frame[seq].append((frame + 1, x1, y1, w, h, conf))

    stats = {}
    for lbl in sorted(labels_dir.glob("*.txt")):
        seq = lbl.stem
        out_seq = out_root / seq
        out_gt = out_seq / "gt"
        out_det = out_seq / "det"
        ensure_dir(out_gt)
        ensure_dir(out_det)

        gt_lines = []
        max_frame = 0
        max_x2 = 0.0
        max_y2 = 0.0
        for ln in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) < 10:
                continue
            cls = parts[2].strip().lower()
            if ped_only and cls != "pedestrian":
                continue
            try:
                frame0 = int(float(parts[0]))
                tid = int(float(parts[1]))
                x1 = float(parts[6]); y1 = float(parts[7]); x2 = float(parts[8]); y2 = float(parts[9])
            except ValueError:
                continue
            if tid < 0:
                continue
            frame1 = frame0 + 1
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            gt_lines.append(f"{frame1},{tid},{x1:.3f},{y1:.3f},{w:.3f},{h:.3f},1,1,1")
            max_frame = max(max_frame, frame1)
            max_x2 = max(max_x2, x2)
            max_y2 = max(max_y2, y2)

        (out_gt / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")

        det_rows = det_by_seq_frame.get(seq, [])
        det_rows.sort(key=lambda x: x[0])
        det_lines = [f"{fr},-1,{x:.3f},{y:.3f},{w:.3f},{h:.3f},{c:.6f},-1,-1,-1" for fr, x, y, w, h, c in det_rows]
        (out_det / "det.txt").write_text("\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8")

        if det_rows:
            max_frame = max(max_frame, max(fr for fr, *_ in det_rows))
            max_x2 = max(max_x2, max(x + w for fr, x, y, w, h, c in det_rows))
            max_y2 = max(max_y2, max(y + h for fr, x, y, w, h, c in det_rows))

        width = int(max(1242.0, max_x2)) if max_x2 > 0 else 1242
        height = int(max(375.0, max_y2)) if max_y2 > 0 else 375
        write_seqinfo(out_seq / "seqinfo.ini", seq, max_frame if max_frame > 0 else 1, width, height, frame_rate=10)

        stats[seq] = {"seq_len": max_frame, "num_gt": len(gt_lines), "num_det": len(det_lines)}

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare DanceTrack/KITTI for OC-SORT tracking + TrackEval (MOT-style).")
    ap.add_argument("--dance-src-val", type=Path, default=Path("datasets/DanceTrack/val"))
    ap.add_argument("--dance-out", type=Path, default=Path("datasets/DanceTrack_OCSORT/val"))
    ap.add_argument("--kitti-labels", type=Path, default=Path("datasets/KITTI/labels"))
    ap.add_argument("--kitti-det-csv", type=Path, default=Path("datasets/KITTI/detections from yolo.csv"))
    ap.add_argument("--kitti-out", type=Path, default=Path("datasets/KITTI_MOT"))
    ap.add_argument("--include-non-ped", action="store_true")
    args = ap.parse_args()

    d = prepare_dancetrack(args.dance_src_val, args.dance_out)
    k = prepare_kitti(args.kitti_labels, args.kitti_det_csv, args.kitti_out, ped_only=not args.include_non_ped)

    print(f"Prepared DanceTrack seqs: {len(d)} -> {args.dance_out}")
    print(f"Prepared KITTI seqs: {len(k)} -> {args.kitti_out}")


if __name__ == "__main__":
    main()
