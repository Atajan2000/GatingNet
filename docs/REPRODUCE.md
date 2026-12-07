# Reproduce the experiments

Run commands from the artifact root. Shell examples use Bash. The association metrics can run on CPU; GPU is recommended for training. The local verification used Python 3.13, PyTorch 2.11.0+cu128, SciPy matching fallbacks (no LAP or cython_bbox), and TrackEval 1.3.0.

## Association pairs and checkpoints

Obtain MOT17-SDP, MOT20, DanceTrack and KITTI from their dataset providers under their respective terms. Supply the original detector inputs for exact replay. The directory layout expected by the pair builder is:

```text
datasets/
  MOT17/MOT17-<id>-SDP/{gt/gt.txt,det/det.txt,seqinfo.ini}
  MOT20/MOT20-<id>/{gt/gt.txt,det/det.txt,seqinfo.ini}
  DanceTrack/{train,val}/dancetrack<id>/{gt/gt.txt,seqinfo.ini}
  KITTI/labels/<id>.txt
  KITTI/detections from yolo.csv
```

Use the labeled MOT training sets, not the unlabeled official test sets. Original DanceTrack pair construction has no detector files and generates pseudo detections; adding real detections changes the experiment. The KITTI CSV must supply zero-based `frame`, `sequence`, `x1`, `y1`, `x2`, `y2`, `confidence`, and, for pedestrian tracker preparation, `class_name`. The original CSV generation command and detector checkpoint have not been established.

```bash
python scripts/prepare_paper_pairs.py --datasets-root datasets
```

This prepares the four paper splits, with candidate caps and frame strides matching the historical runners. This release includes neither the original pair CSVs nor their source data. Regenerated data can differ if input files, RNG behavior, or software versions change.

For exact association replay, place the paper checkpoints beside their original `pairs_train.csv` and `pairs_val.csv` as follows. The checksums identify the local originals, not newly trained equivalents.

| Dataset | Directory under `experiments/` | Filename |
| --- | --- | --- |
| MOT17-SDP | `realworld_smoke/MOT17_SDP/` | `gatingnet.pt` |
| MOT20 | `realworld_mot20_smoke2/MOT20/` | `gatingnet.pt` |
| DanceTrack | `realworld_dance_smoke/DanceTrack/` | `gatingnet.pt` |
| KITTI | `realworld_kitti_smoke/KITTI/` | `gatingnet.pt` |

The tensors remain local pending author approval for weight redistribution; see [checksums](../configs/paper/sha256.json). If the originals are unavailable, train new models:

```bash
for run in realworld_smoke/MOT17_SDP realworld_mot20_smoke2/MOT20 \
           realworld_dance_smoke/DanceTrack realworld_kitti_smoke/KITTI; do
  dir="experiments/$run"
  python scripts/train_gatingnet.py --pair-csv "$dir/pairs_train.csv" \
    --val-csv "$dir/pairs_val.csv" --out-ckpt "$dir/gatingnet.pt" \
    --epochs 80 --early-stop-patience 15 --seed 7
done
```

Use a separate experiment root if retaining the archived checkpoints. Training is not guaranteed bitwise deterministic. This command selects the checkpoint on the same validation split used for reporting, as in the original runs.

```bash
python scripts/compare_gates.py --datasets MOT17_SDP MOT20 DanceTrack KITTI \
  --device auto --target-recall 0.97 --target-reduction 0.745 \
  --runtime-repeats 1 --runtime-warmup 0 --out-dir runs/association
```

Compare the metric columns (not timing) to [the archived rerun](../results/association/). Per-dataset F1 gains are computed from `table_default.csv`, selecting the largest F1 among the four fixed methods for each dataset.

## Ablation

The full row is a checkpoint evaluation, not a fifth ablation retraining. First write the full-model metrics for each run:

```bash
for run in realworld_smoke/MOT17_SDP realworld_mot20_smoke2/MOT20 \
           realworld_dance_smoke/DanceTrack realworld_kitti_smoke/KITTI; do
  dir="experiments/$run"
  python scripts/eval_gatingnet.py --pair-csv "$dir/pairs_val.csv" \
    --ckpt "$dir/gatingnet.pt" --out-json "$dir/metrics_long_earlystop.json"
done
python scripts/run_ablation_study.py --out-root runs/ablation
```

The four ablations remove the geometry correction and its loss, disable the priority hard-negative quota during train-pair construction, remove the age/crowd-density/camera-motion fields, or replace the gate with a direct keep classifier. Use a fresh output directory to prevent loading results cached by a prior run.

To evaluate the original variants without retraining, supply the saved `model.pt` files at `<checkpoint-root>/<variant>/<dataset>/model.pt` and run:

```bash
python scripts/replay_ablation.py --checkpoint-root experiments/ablation_study \
  --out-json runs/ablation_replay.json
```

## ByteTrack diagnostic

Install `requirements-trackers.txt`. The selected checkpoint is distinct from the association-pair MOT17-SDP checkpoint. Set `CKPT` to the archived runtime-pair model or to a newly trained equivalent. The runtime-pair data builder and training entry point are included; exact archived replay uses the original checkpoint.

```bash
CKPT=checkpoints/gatingnet_bytetrack_runtime_lightgeo.pt
python scripts/run_bytetrack_gatingnet_publicdet.py --gatingnet-mode none \
  --out-dir runs/byte/base
python scripts/run_bytetrack_gatingnet_publicdet.py --gatingnet-mode fuse \
  --gatingnet-ckpt "$CKPT" --gatingnet-score-source validity --gatingnet-weight 0.10 \
  --out-dir runs/byte/plugin
python scripts/run_bytetrack_single_stage_gatingnet.py --gatingnet-ckpt "$CKPT" \
  --single-cost-mode fuse --gatingnet-score-source validity --gatingnet-weight 0.12 \
  --track-thresh 0.60 --det-low-thresh 0.10 --single-match-thresh 0.80 --out-dir runs/byte/single
for mode in plugin single; do
  python scripts/run_trackeval_mot_dirs.py --data-root datasets/MOT17 \
    --baseline-dir runs/byte/base/data --gatingnet-dir "runs/byte/$mode/data" \
    --out-dir "runs/byte/eval_$mode" \
    --seqs MOT17-04-SDP MOT17-05-SDP MOT17-09-SDP MOT17-10-SDP
done
```

The archived runtime checkpoint uses `lambda_keep=0.8`, `lambda_geo=0`, positive class weights 3/5 for validity/keep, `lambda_fn=1`, and patience 10. See `build_bytetrack_runtime_pairs.py --help` for the collector flags.

## OC-SORT diagnostic

Install `requirements-trackers.txt`. Prepare the historical detector inputs. **This preparation uses exact GT boxes for DanceTrack**; the script does not run a detector. Do not use it for detector-driven benchmarking. KITTI uses cached YOLO detections.

```bash
python scripts/prepare_dancetrack_kitti_for_ocsort.py
python scripts/run_ocsort_diagnostic.py --dataset DanceTrack \
  --seq-root datasets/DanceTrack_OCSORT/val --out-dir runs/ocsort/dance \
  --gatingnet-ckpt experiments/realworld_dance_smoke/DanceTrack/gatingnet.pt
python scripts/run_trackeval_mot_from_joint.py \
  --joint-summary runs/ocsort/dance/joint_tune_summary.json \
  --seq-root datasets/DanceTrack_OCSORT/val --report-dir runs/ocsort/metrics --label DanceTrack
python scripts/run_ocsort_diagnostic.py --dataset KITTI \
  --seq-root datasets/KITTI_MOT --out-dir runs/ocsort/kitti \
  --gatingnet-ckpt experiments/realworld_kitti_smoke/KITTI/gatingnet.pt
python scripts/run_trackeval_kitti2d_from_joint.py \
  --joint-summary runs/ocsort/kitti/joint_tune_summary.json \
  --kitti-labels datasets/KITTI/labels --report-dir runs/ocsort/metrics/KITTI
```

Both commands were verified with the original prepared detector inputs and the checkpoint paths shown. See [verification status](VERIFICATION.md).
