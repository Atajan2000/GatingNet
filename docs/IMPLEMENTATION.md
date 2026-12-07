# Implementation and evaluation notes

The paper's numerical results and the precise formulas printed in the manuscript are distinct claims. The artifact preserves the numerical implementation; it does not silently swap in the equations printed in the PDF.

| Topic | Implementation used for the reported results |
| --- | --- |
| Adaptive ellipse | Radius is softplus plus 0.25; log anisotropy is clamped to [-1.2, 1.2]; angle is pi times tanh, not pi/2 times tanh. Raw covariance proxies are clamped before square root, epsilon is added to the axes, and epsilon remains inside the distance square root. |
| Keep probability | `sigmoid((sigmoid(z) - sigmoid(tau_logit)) / T)`, not a logit-space sigmoid. The default keep decision is equivalent to comparing the two logits in exact arithmetic, but training probabilities and nonzero sweep thresholds are not equivalent. Matched-point sweeps use the validity-minus-threshold margin. |
| Training loss | Weighted focal BCE clamps probabilities before computing BCE. The false-negative term is a mean over all pairs of `y * (1 - p_keep)`, not a positive-only conditional mean. |
| Hard negatives | The priority pool contains labeled wrong-identity negatives that satisfy the IoU or Mahalanobis criterion. Remaining slots use close negatives and a hardness-weighted tail. Confidence affects ranking, not pool admission. The historical "w/o hard-negative mining" variant disables the reserved priority quota, not all hardness-aware selection. |
| Track features | Pair-mode motion uses annotated trajectories, one-step velocity extrapolation and heuristic uncertainty, not an actual tracker Kalman covariance. The 18-column feature schema is in `constants.py`; the historical appearance slot is zero in pair construction. Geometry inputs to the ellipse are raw; encoder inputs are standardized using training statistics. |
| Baselines | The paper's DIoU row comes from `IoU - alpha * sqrt(M) / (1 + sqrt(M))`, where M is the stored squared Mahalanobis proxy. It is not the canonical bounding-box DIoU formula. |
| Pair selection | Pair sets are capped, prefiltered and negative-sampled, including on validation. Reduction is relative to these constructed pairs, not to every Cartesian track/detection edge in a running tracker. |
| Matched points | Fixed default settings and matched-point thresholds are selected on training scores and evaluated on validation. Targets are 97.0% recall and 74.5% reduction, not guarantees on each validation dataset. |
| Model selection | Sequence splits are disjoint, but validation F1 also selects the early-stopping checkpoint. These are validation results, not an additional independent test. Reported tracker variants include validation-selected settings. |

## Tracker inputs and interpretation

- **ByteTrack:** uses public SDP detections, a separate runtime-pair-trained checkpoint, and a cost fused with the **validity** score. The single-stage diagnostic replaces staged matching but retains the geometric component of the cost. The baseline has fewer identity switches and fragments than either GatingNet variant in the archived runs.
- **DanceTrack:** the pair-level pipeline uses jittered and cluttered ground-truth-derived pseudo detections when no detector file is supplied. The OC-SORT diagnostic uses unjittered oracle boxes copied from the validation ground truth. Do not compare these numbers to detector-driven leaderboard results.
- **KITTI:** local OC-SORT TrackEval evaluates pedestrian 2D tracking over 21 labeled sequences using the saved YOLO detection CSV. This is not restricted to the 11-sequence association validation split. Detector weights and generation configuration are not bundled.
- **OC-SORT:** historical joint summaries did not record checkpoint hashes. The experiment was replayed using each dataset's association checkpoint and the selected tracker/gate settings. Both datasets match the archived TrackEval metrics to the reported precision.
- **Qualitative overlays:** omitted. The package does not treat conceptual or manually recolored panels as empirical outputs.

Before journal or conference release, align the manuscript with these distinctions or rerun the experiments using the manuscript formulas and a documented benchmark protocol.
