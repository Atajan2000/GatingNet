from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_ocsort_with_gatingnet import run_tracker_on_sequence, evaluate_run  # type: ignore

OCSORT_ROOT = ROOT / "OC_SORT-master"
if str(OCSORT_ROOT) not in sys.path:
    sys.path.insert(0, str(OCSORT_ROOT))

from trackers.ocsort_tracker.ocsort import OCSort  # noqa: E402


@dataclass(frozen=True)
class TrackerCfg:
    track_thresh: float
    iou_thresh: float
    inertia: float
    delta_t: int
    use_byte: bool
    asso: str

    def tag(self) -> str:
        ub = "b1" if self.use_byte else "b0"
        return (
            f"tt{self.track_thresh:.2f}_it{self.iou_thresh:.2f}_in{self.inertia:.2f}_dt{self.delta_t}_{ub}_{self.asso}"
            .replace("-", "n")
            .replace("+", "p")
        )


@dataclass(frozen=True)
class GateCfg:
    mode: str
    threshold: float
    margin_weight: float
    rescue_iou: float
    rescue_best: bool

    def tag(self) -> str:
        rb = "rb1" if self.rescue_best else "rb0"
        return f"m{self.mode}_th{self.threshold:+.2f}_mw{self.margin_weight:+.2f}_ri{self.rescue_iou:.2f}_{rb}".replace("+", "p").replace("-", "n")


def _f_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _i_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _s_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _b_list(s: str) -> List[bool]:
    out = []
    for x in s.split(","):
        x = x.strip().lower()
        if not x:
            continue
        if x in {"1", "true", "t", "yes", "y"}:
            out.append(True)
        elif x in {"0", "false", "f", "no", "n"}:
            out.append(False)
        else:
            raise ValueError(f"invalid bool token: {x}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Joint OC-SORT + GatingNet tuning (tracker+gate) with baseline delta tracking.")
    p.add_argument("--seq-root", type=Path, required=True)
    p.add_argument("--seq-pattern", type=str, default="*")
    p.add_argument("--gatingnet-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gatingnet-device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=7)

    p.add_argument("--track-threshes", type=str, default="0.3,0.4,0.5,0.6")
    p.add_argument("--iou-threshes", type=str, default="0.2,0.3,0.4")
    p.add_argument("--inertias", type=str, default="0.1,0.2,0.3")
    p.add_argument("--delta-ts", type=str, default="1,2,3")
    p.add_argument("--use-byte-options", type=str, default="false,true")
    p.add_argument("--asso-options", type=str, default="iou,diou")

    p.add_argument("--gate-modes", type=str, default="soft,hybrid")
    p.add_argument("--gate-thresholds", type=str, default="-0.8,-0.4,-0.2,0.0")
    p.add_argument("--gate-margin-weights", type=str, default="-0.3,-0.2,-0.1,0.0")
    p.add_argument("--gate-rescue-ious", type=str, default="0.1,0.2,0.3")
    p.add_argument("--gate-rescue-best-options", type=str, default="true")

    p.add_argument("--max-tracker-cfgs", type=int, default=80)
    p.add_argument("--max-gate-cfgs", type=int, default=40)
    p.add_argument("--quick-frames", type=int, default=180)
    p.add_argument("--topk-full", type=int, default=12)
    p.add_argument("--max-seqs", type=int, default=0)
    return p.parse_args()


def build_tracker_cfgs(args: argparse.Namespace) -> List[TrackerCfg]:
    tts = _f_list(args.track_threshes)
    its = _f_list(args.iou_threshes)
    ins = _f_list(args.inertias)
    dts = _i_list(args.delta_ts)
    ubs = _b_list(args.use_byte_options)
    assos = _s_list(args.asso_options)
    cfgs = [TrackerCfg(tt, it, inn, dt, ub, asso) for tt, it, inn, dt, ub, asso in itertools.product(tts, its, ins, dts, ubs, assos)]
    return cfgs


def build_gate_cfgs(args: argparse.Namespace) -> List[GateCfg]:
    modes = _s_list(args.gate_modes)
    ths = _f_list(args.gate_thresholds)
    mws = _f_list(args.gate_margin_weights)
    ris = _f_list(args.gate_rescue_ious)
    rbs = _b_list(args.gate_rescue_best_options)
    cfgs: List[GateCfg] = []
    for mode in modes:
        mode = mode.lower()
        if mode not in {"soft", "hybrid", "hard"}:
            continue
        for mw in mws:
            if mode == "soft":
                cfgs.append(GateCfg(mode, 0.0, mw, 0.0, True))
            elif mode == "hard":
                for th, rb in itertools.product(ths, rbs):
                    cfgs.append(GateCfg(mode, th, mw, 0.0, rb))
            else:
                for th, ri, rb in itertools.product(ths, ris, rbs):
                    cfgs.append(GateCfg(mode, th, mw, ri, rb))
    dedup = {}
    for c in cfgs:
        dedup[(c.mode, round(c.threshold, 6), round(c.margin_weight, 6), round(c.rescue_iou, 6), c.rescue_best)] = c
    return list(dedup.values())


def run_tracker(seq_dirs: List[Path], out_dir: Path, tcfg: TrackerCfg, gcfg: GateCfg | None, ckpt: Path, device: str, max_frames: int) -> Dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq_dir in seq_dirs:
        kwargs = dict(
            det_thresh=tcfg.track_thresh,
            iou_threshold=tcfg.iou_thresh,
            delta_t=tcfg.delta_t,
            asso_func=tcfg.asso,
            inertia=tcfg.inertia,
            use_byte=tcfg.use_byte,
        )
        if gcfg is not None:
            kwargs.update(
                use_gatingnet=True,
                gatingnet_ckpt=str(ckpt),
                gatingnet_device=device,
                gatingnet_threshold=gcfg.threshold,
                gatingnet_margin_weight=gcfg.margin_weight,
                gatingnet_mode=gcfg.mode,
                gatingnet_rescue_iou=gcfg.rescue_iou,
                gatingnet_rescue_best=gcfg.rescue_best,
            )
        trk = OCSort(**kwargs)
        run_tracker_on_sequence(seq_dir, trk, out_dir / f"{seq_dir.name}.txt", max_frames=max_frames)
    return evaluate_run(seq_dirs, out_dir)


def score(g: Dict[str, float], b: Dict[str, float]) -> float:
    gidf1 = float(g.get("idf1", -1.0))
    gmota = float(g.get("mota", -1.0))
    didf1 = gidf1 - float(b.get("idf1", -1.0))
    dmota = gmota - float(b.get("mota", -1.0))
    return gidf1 + 0.25 * gmota + 1.0 * max(0.0, didf1) + 0.5 * max(0.0, dmota)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    seq_dirs = sorted([p for p in args.seq_root.glob(args.seq_pattern) if p.is_dir()])
    if args.max_seqs > 0:
        seq_dirs = seq_dirs[: args.max_seqs]
    if not seq_dirs:
        raise FileNotFoundError(f"No sequences found in {args.seq_root} pattern={args.seq_pattern}")

    tcfgs = build_tracker_cfgs(args)
    gcfgs = build_gate_cfgs(args)
    random.shuffle(tcfgs)
    random.shuffle(gcfgs)
    tcfgs = tcfgs[: max(1, args.max_tracker_cfgs)]
    gcfgs = gcfgs[: max(1, args.max_gate_cfgs)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quick_root = args.out_dir / "quick"
    full_root = args.out_dir / "full"

    baseline_cache_quick: Dict[str, Dict[str, float]] = {}
    candidates: List[dict] = []

    print(f"[joint] sequences={len(seq_dirs)} tracker_cfgs={len(tcfgs)} gate_cfgs={len(gcfgs)}")

    total = len(tcfgs) * len(gcfgs)
    idx = 0
    for tcfg in tcfgs:
        ttag = tcfg.tag()
        bq = baseline_cache_quick.get(ttag)
        if bq is None:
            bq = run_tracker(seq_dirs, quick_root / "baseline" / ttag, tcfg, None, args.gatingnet_ckpt, args.gatingnet_device, args.quick_frames)
            baseline_cache_quick[ttag] = bq
        for gcfg in gcfgs:
            idx += 1
            if idx % 20 == 0 or idx == 1 or idx == total:
                print(f"[joint] quick {idx}/{total}")
            gq = run_tracker(seq_dirs, quick_root / "gating" / ttag / gcfg.tag(), tcfg, gcfg, args.gatingnet_ckpt, args.gatingnet_device, args.quick_frames)
            cand = {
                "tracker": asdict(tcfg),
                "gate": asdict(gcfg),
                "quick_baseline": bq,
                "quick_gating": gq,
                "quick_score": score(gq, bq),
                "quick_delta_idf1": float(gq.get("idf1", -1.0) - bq.get("idf1", -1.0)),
                "quick_delta_mota": float(gq.get("mota", -1.0) - bq.get("mota", -1.0)),
            }
            candidates.append(cand)

    candidates.sort(key=lambda x: x["quick_score"], reverse=True)
    finalists = candidates[: max(1, args.topk_full)]

    full_results = []
    baseline_cache_full: Dict[str, Dict[str, float]] = {}
    for i, cand in enumerate(finalists, start=1):
        tcfg = TrackerCfg(**cand["tracker"])
        gcfg = GateCfg(**cand["gate"])
        ttag = tcfg.tag()
        print(f"[joint] full {i}/{len(finalists)} tracker={ttag} gate={gcfg.tag()}")
        bf = baseline_cache_full.get(ttag)
        if bf is None:
            bf = run_tracker(seq_dirs, full_root / "baseline" / ttag, tcfg, None, args.gatingnet_ckpt, args.gatingnet_device, 0)
            baseline_cache_full[ttag] = bf
        gf = run_tracker(seq_dirs, full_root / "gating" / ttag / gcfg.tag(), tcfg, gcfg, args.gatingnet_ckpt, args.gatingnet_device, 0)
        full_results.append({
            "tracker": cand["tracker"],
            "gate": cand["gate"],
            "baseline": bf,
            "gating": gf,
            "delta_idf1": float(gf.get("idf1", -1.0) - bf.get("idf1", -1.0)),
            "delta_mota": float(gf.get("mota", -1.0) - bf.get("mota", -1.0)),
            "score": score(gf, bf),
        })

    full_results.sort(key=lambda x: x["score"], reverse=True)
    best = full_results[0]

    report = {
        "seq_root": str(args.seq_root),
        "seq_pattern": args.seq_pattern,
        "num_sequences": len(seq_dirs),
        "num_tracker_cfgs": len(tcfgs),
        "num_gate_cfgs": len(gcfgs),
        "quick_frames": args.quick_frames,
        "topk_full": args.topk_full,
        "best": best,
        "full_results": full_results,
    }
    out = args.out_dir / "joint_tune_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))
    print(f"[joint] summary written: {out}")


if __name__ == "__main__":
    main()
