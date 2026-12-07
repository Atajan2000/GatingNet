from __future__ import annotations

import argparse
import configparser
import json
import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import trackeval


def tracker_tag(cfg: Dict[str, Any]) -> str:
    ub = "b1" if bool(cfg["use_byte"]) else "b0"
    s = f"tt{float(cfg['track_thresh']):.2f}_it{float(cfg['iou_thresh']):.2f}_in{float(cfg['inertia']):.2f}_dt{int(cfg['delta_t'])}_{ub}_{str(cfg['asso'])}"
    return s.replace("-", "n").replace("+", "p")


def gate_tag(cfg: Dict[str, Any]) -> str:
    rb = "rb1" if bool(cfg["rescue_best"]) else "rb0"
    s = f"m{str(cfg['mode'])}_th{float(cfg['threshold']):+.2f}_mw{float(cfg['margin_weight']):+.2f}_ri{float(cfg['rescue_iou']):.2f}_{rb}"
    return s.replace("+", "p").replace("-", "n")


def read_seq_info(seq_root: Path) -> Dict[str, int]:
    seq_info: Dict[str, int] = {}
    for seq_dir in sorted([p for p in seq_root.iterdir() if p.is_dir()]):
        ini = seq_dir / "seqinfo.ini"
        if ini.exists():
            cp = configparser.ConfigParser()
            cp.read(ini)
            if cp.has_section("Sequence") and cp.has_option("Sequence", "seqLength"):
                seq_info[seq_dir.name] = int(cp.get("Sequence", "seqLength"))
                continue
        gt = seq_dir / "gt" / "gt.txt"
        max_frame = 0
        if gt.exists():
            for ln in gt.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = ln.split(",")
                if not parts:
                    continue
                try:
                    fr = int(float(parts[0]))
                except ValueError:
                    continue
                max_frame = max(max_frame, fr)
        seq_info[seq_dir.name] = max(1, max_frame)
    return seq_info


def copy_results(src_dir: Path, dst_dir: Path, seq_names: list[str]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for seq in seq_names:
        src = src_dir / f"{seq}.txt"
        if not src.exists():
            raise FileNotFoundError(f"Missing tracker result for sequence {seq}: {src}")
        shutil.copyfile(src, dst_dir / f"{seq}.txt")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_trackeval(seq_root: Path, trackers_root: Path, out_root: Path, seq_info: Dict[str, int]) -> Dict[str, Any]:
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "DISPLAY_LESS_PROGRESS": True,
        "PLOT_CURVES": False,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PRINT_RESULTS": True,
        "PRINT_ONLY_COMBINED": True,
    })

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(seq_root),
        "TRACKERS_FOLDER": str(trackers_root),
        "OUTPUT_FOLDER": str(out_root),
        "TRACKERS_TO_EVAL": ["baseline", "gatingnet"],
        "TRACKER_DISPLAY_NAMES": ["baseline", "gatingnet"],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "INPUT_AS_ZIP": False,
        "PRINT_CONFIG": False,
        "DO_PREPROC": True,
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "",
        "SEQ_INFO": seq_info,
        "SKIP_SPLIT_FOL": True,
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
    })

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    metrics_list = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    output_res, output_msg = evaluator.evaluate([dataset], metrics_list, show_progressbar=False)
    return {"output_res": output_res, "output_msg": output_msg}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full TrackEval metrics from joint tuning best baseline/gating outputs.")
    ap.add_argument("--joint-summary", type=Path, required=True)
    ap.add_argument("--seq-root", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    args = ap.parse_args()

    obj = json.loads(args.joint_summary.read_text(encoding="utf-8"))
    best = obj["best"]
    tcfg = best["tracker"]
    gcfg = best["gate"]

    ttag = tracker_tag(tcfg)
    gtag = gate_tag(gcfg)

    tune_root = args.joint_summary.parent
    baseline_src = tune_root / "full" / "baseline" / ttag
    gating_src = tune_root / "full" / "gating" / ttag / gtag

    if not baseline_src.exists():
        raise FileNotFoundError(f"Baseline dir not found: {baseline_src}")
    if not gating_src.exists():
        raise FileNotFoundError(f"Gating dir not found: {gating_src}")

    seq_info = read_seq_info(args.seq_root)
    seq_names = sorted(seq_info.keys())

    trackers_root = args.report_dir / args.label / "trackers"
    baseline_dst = trackers_root / "baseline" / "data"
    gating_dst = trackers_root / "gatingnet" / "data"
    copy_results(baseline_src, baseline_dst, seq_names)
    copy_results(gating_src, gating_dst, seq_names)

    out_root = args.report_dir / args.label / "trackeval_output"
    out_root.mkdir(parents=True, exist_ok=True)
    eval_data = run_trackeval(args.seq_root, trackers_root, out_root, seq_info)

    out_json = args.report_dir / args.label / "trackeval_full_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(to_jsonable(eval_data), indent=2), encoding="utf-8")

    quick = {
        "label": args.label,
        "tracker_tag": ttag,
        "gate_tag": gtag,
        "seq_count": len(seq_names),
        "baseline_src": str(baseline_src),
        "gating_src": str(gating_src),
        "metrics_json": str(out_json),
    }
    (args.report_dir / args.label / "trackeval_run_info.json").write_text(json.dumps(quick, indent=2), encoding="utf-8")
    print(json.dumps(quick, indent=2))


if __name__ == "__main__":
    main()
