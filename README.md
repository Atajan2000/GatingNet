# GatingNet

Research code for **GatingNet: Learned Probabilistic Pre-Association Gating for Multi-Object Tracking**. Given candidate track/detection pairs, GatingNet predicts an adaptive ellipse and a pair-conditioned keep decision before assignment.

[Read the final manuscript (PDF)](paper/GatingNet.pdf).

This artifact preserves the implementation used for the reported results. See [implementation notes](docs/IMPLEMENTATION.md) for differences from the manuscript equations and evaluation limitations.

## Quickstart

Use Python 3.13 in a virtual environment. From the repository root:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

The smoke test generates synthetic MOT sequences, builds pairs, trains for one epoch and evaluates on CPU. It requires no benchmark data. For GPU training, use a PyTorch 2.11.0 build compatible with your CUDA driver instead of the CPU wheel.

## Reproduction map

| Paper result | Entry point | Evidence |
| --- | --- | --- |
| Tables I and IV: default and per-dataset pair-level results | `scripts/compare_gates.py` | [Default summary](results/association/macro_default.csv), [per-dataset rows](results/association/table_default.csv); rerun on original pairs and checkpoints |
| Table V: matched operating points | `scripts/compare_gates.py` | [Matched recall](results/association/macro_matched_recall.csv), [matched reduction](results/association/macro_matched_reduction.csv); rerun on original pairs and checkpoints |
| Table VI: ablations | `scripts/replay_ablation.py`, `scripts/run_ablation_study.py` | [Ablation results](results/ablation/ablation_macro_percent.csv); replayed all four variants |
| Table II: ByteTrack on MOT17-SDP | ByteTrack runners + `scripts/run_trackeval_mot_dirs.py` | [Plugin](results/trackeval/bytetrack-plugin.md), [single stage](results/trackeval/bytetrack-single-stage.md); rerun |
| Table III: OC-SORT on DanceTrack and KITTI | `scripts/run_ocsort_diagnostic.py` + TrackEval runners | [Tracker summaries](results/trackeval/ocsort.csv); rerun on the historical input boxes |

The association rerun yields **97.33% macro F1**, **99.00% recall**, **95.73% precision**, and **73.98% candidate reduction** at the default operating point. Association CSVs use fractions; the ablation and tracker summaries report percentages except for counts.

See [reproduction instructions](docs/REPRODUCE.md) for data layout, checkpoint locations and commands, and [verification status](docs/VERIFICATION.md) for what was rerun. No datasets, pretrained weights, detector outputs, raw tracks, or qualitative images are bundled. The tracker results are local diagnostics, not test-server results. In particular, the DanceTrack OC-SORT run uses ground-truth boxes as detections.

## Code layout

- `src/gatingnet/`: feature schema, pair building, model, training and evaluation.
- `scripts/`: experiment entry points and synthetic smoke test.
- `configs/paper/`: recorded sequence splits and selected tracker settings.
- `ByteTrack-main/` and `OC_SORT-master/`: tracker-only source snapshots and GatingNet adapters, not full upstream detector stacks.
- `results/`: aggregate metrics with no per-image or per-person data.

## Citation and licensing

See [CITATION.cff](CITATION.cff) for the manuscript title and author list. No publication DOI or venue is asserted.

The tracker snapshots retain their upstream notices; see [third-party notices](THIRD_PARTY_NOTICES.md). **A license for the original GatingNet code has not been selected.** The authors should confirm the code and weight redistribution terms before making the repository public.
