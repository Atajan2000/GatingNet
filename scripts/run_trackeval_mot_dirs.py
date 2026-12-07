from __future__ import annotations

import argparse
import configparser
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import trackeval


def read_seq_info(data_root: Path, seqs: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for seq in seqs:
        ini = data_root / seq / "seqinfo.ini"
        if ini.exists():
            cp = configparser.ConfigParser()
            cp.read(ini)
            out[seq] = int(float(cp["Sequence"].get("seqLength", 0)))
            continue
        gt = data_root / seq / "gt" / "gt.txt"
        max_frame = 0
        if gt.exists():
            for line in gt.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                max_frame = max(max_frame, int(float(line.split(",", 1)[0])))
        out[seq] = max(1, max_frame)
    return out


def copy_tracker_results(src_result_dir: Path, dst_tracker_dir: Path, seqs: Iterable[str]) -> None:
    data_dir = dst_tracker_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        src = src_result_dir / "data" / f"{seq}.txt"
        if not src.exists():
            src = src_result_dir / f"{seq}.txt"
        if not src.exists():
            raise FileNotFoundError(f"Missing result file for {seq}: {src_result_dir}")
        shutil.copyfile(src, data_dir / f"{seq}.txt")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_trackeval(data_root: Path, trackers_root: Path, output_root: Path, seq_info: Dict[str, int]) -> Dict[str, Any]:
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        {
            "USE_PARALLEL": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "DISPLAY_LESS_PROGRESS": True,
            "PLOT_CURVES": False,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": True,
            "PRINT_RESULTS": True,
            "PRINT_ONLY_COMBINED": True,
        }
    )

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(data_root),
            "TRACKERS_FOLDER": str(trackers_root),
            "OUTPUT_FOLDER": str(output_root),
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
        }
    )

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    output_res, output_msg = evaluator.evaluate([dataset], metrics, show_progressbar=False)
    return {"output_res": output_res, "output_msg": output_msg}


def read_summary(path: Path) -> Dict[str, float]:
    text = path.read_text(encoding="utf-8").splitlines()
    header = text[0].split()
    values = [float(v) for v in text[1].split()]
    return dict(zip(header, values))


def write_markdown_summary(output_root: Path, out_file: Path) -> None:
    rows = []
    for tracker in ["baseline", "gatingnet"]:
        summary = read_summary(output_root / tracker / "pedestrian_summary.txt")
        rows.append(
            {
                "Tracker": tracker,
                "HOTA": summary["HOTA"],
                "DetA": summary["DetA"],
                "AssA": summary["AssA"],
                "MOTA": summary["MOTA"],
                "IDF1": summary["IDF1"],
                "IDSW": int(summary["IDSW"]),
                "Frag": int(summary["Frag"]),
                "CLR_Pr": summary["CLR_Pr"],
                "CLR_Re": summary["CLR_Re"],
            }
        )
    out_file.write_text(pd.DataFrame(rows).to_markdown(index=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TrackEval for baseline and GatingNet MOT result folders.")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--gatingnet-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seqs", nargs="+", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    trackers_root = args.out_dir / "trackers"
    output_root = args.out_dir / "trackeval_output"
    if trackers_root.exists():
        raise FileExistsError(f"Use a fresh --out-dir; already present: {trackers_root}")
    trackers_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    copy_tracker_results(args.baseline_dir, trackers_root / "baseline", args.seqs)
    copy_tracker_results(args.gatingnet_dir, trackers_root / "gatingnet", args.seqs)
    seq_info = read_seq_info(args.data_root, args.seqs)
    result = run_trackeval(args.data_root, trackers_root, output_root, seq_info)
    (args.out_dir / "trackeval_metrics.json").write_text(json.dumps(to_jsonable(result), indent=2), encoding="utf-8")
    write_markdown_summary(output_root, args.out_dir / "trackeval_summary.md")
    print((args.out_dir / "trackeval_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
