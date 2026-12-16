# Cross-hand attention ablation

All four wICE jobs completed with exit code zero. Training (63214418) reached 20,000 steps. Prediction (63214452) used the lowest saved validation loss (0.051775 at step 8,000) and verified all 197 clip IDs in order. Evaluation (63214463) produced comparison.csv. Its SHA-256 matches the cluster copy.

## Results for the report

To test the contribution of cross-hand exchange, we trained a two-stream control that replaced cross-hand attention with self-attention at the bottleneck. Both models retained shared weights, hand identity embeddings and the same wrist guidance. Motion errors were averaged over 45,549 valid right-hand frames from 196 clips. Key hit rates were averaged over 147 clips with a reliable keyboard fit.

| Metric | Self-attention | HCAA | HCAA minus self, 95% paired bootstrap interval |
|---|---:|---:|---:|
| Overall rotation error (degrees) | 15.67 | 15.79 | +0.12 [−0.06, +0.31] |
| Finger rotation error (degrees) | 15.20 | 15.06 | −0.14 [−0.30, +0.02] |
| Wrist XY error (cm) | 4.88 | 4.88 | 0.00 [0.00, 0.00] |
| Root-relative MPJPE (mm) | 28.76 | 31.46 | +2.71 [+1.65, +3.80] |
| Key hit rate | 44.76% | 44.92% | +0.16 pp [−1.28, +1.57] |

The hit-rate difference was small and its interval included zero. Root-relative joint error was higher with cross-hand attention. Although HCAA outscored the original single-stream Model 2 on key hits, the matched control provides no clear evidence that cross-hand exchange accounted for this gain. The intervals reflect 5,000 paired resamples of clips and exclude variability across training runs.

## Wrist diagnostic

Job 63214595 found identical parameter tensors in the standalone and embedded wrist predictors. Using the original feature loader reproduced the cached XY trajectories within 0.001 mm. Across 196 clips, mean within-clip wrist Y standard deviation was 14.42 mm in the reference and 1.16 mm in the prediction. Removing the singleton attention mask reduced it further to 0.86 mm. This rules out a checkpoint mismatch in this comparison. The cause of the limited wrist motion remains unresolved.
