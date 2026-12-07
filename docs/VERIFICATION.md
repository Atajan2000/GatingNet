# Local verification

Target: the six-page manuscript [*GatingNet: Learned Probabilistic Pre-Association Gating for Multi-Object Tracking*](../paper/GatingNet.pdf). The original reruns were checked against the earlier PDF (SHA-256 `7e622faedc5f9f6262ef3b792c0dff3fc39cbb9e7fc7e71709429a2f1991afbd`). The bundled final PDF (SHA-256 `ba70cc642393ce58ea5aed1625239f7f54bbe03e205f36e78e15caad7717c020`) has the same values in Tables I–VI, with TrackEval percentages shown to two decimal places rather than three.

| Check | Outcome |
| --- | --- |
| Synthetic CPU smoke test | Passed: pair extraction, one training epoch, and pair/assignment metrics. |
| Tables I, IV, V | Reran all four datasets with the original pair CSVs and model checkpoints; matched the reported values at their displayed precision. Default macro F1 97.33%; matched-recall macro F1 97.44%; matched-reduction macro F1 97.40%. |
| Table VI | Replayed all 16 saved variant checkpoints on their validation pair CSVs and reproduced the four archived macro rows. The full row matches the Table I rerun. Did not retrain the variants. |
| Table II | Regenerated the baseline, plugin and single-stage ByteTrack tracks from SDP detections and reran TrackEval. All reported metrics matched. |
| Table III | Regenerated baseline and GatingNet OC-SORT tracks from the historical DanceTrack oracle boxes and KITTI detector boxes. Reran TrackEval; all reported metrics matched. |
| Figures | The figures appear in the bundled PDF; standalone overlays are not included and were not reproduced by this verification. |

These checks use locally available historical inputs. They do not establish reproducibility from freshly obtained datasets, retrained weights, or an official test server. See [implementation notes](IMPLEMENTATION.md) before interpreting the results. The included workflow tests the data-free CPU path; it does not download benchmarks or weights.

## Before making the repository public

1. Confirm the authors' code license and approval to release. Do not assume the third-party MIT notices license the original project.
2. If permitted, publish the checkpoints as release assets with hashes. The code-only package contains no weights or data.
3. Disclose the score-space formulation, sampled association-pair protocol, and DanceTrack oracle-box inputs in the paper. Keep the release private if required by double-blind review.
