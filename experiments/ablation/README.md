# Does exchanging hand features improve piano motion?

The four-system evaluation is in ../Matched_results.csv. Comparing Model 2 with HCAA changes channel grouping, hand identity and attention together. The added control keeps both streams, shared weights, identity embeddings and the same number of parameters. In hcaa_unet.py the attention keys and values come from the query hand itself. Shared conditioning still includes both wrists. This tests direct feature exchange at the bottleneck. A single training run per condition cannot measure variation across training seeds.

## Run record

The working directory on wICE is /scratch/leuven/394/vsc39484/playing_eval.99qYWb/control. Use sacct -M wice -X -j 63214418,63214452,63214463,63214595 to check progress. These jobs are already submitted. There is no need to launch duplicates.

* 63214418 trains m2_selfattn for 20,000 steps. Its wall time is 110 minutes. The inherited header comments describe HCAA. The actual variant flag is selfattn.
* 63214452 runs after successful training and selects the checkpoint with lowest saved validation loss. It checks all 197 clip IDs in order. The wall time is 65 minutes.
* 63214463 runs evaluate.py followed by report.py after successful prediction. Read comparison.csv only after success. The console motion summary is unweighted. Use the CSV for frame-weighted motion scores. Key hit is in percent. Differences are HCAA minus self-attention. Negative error differences and positive hit differences favour HCAA. The intervals use 5,000 paired clip bootstrap draws.
* 63214595 is a separate wrist diagnostic. It compares the standalone and embedded predictors and uses the same feature loader as the prediction cache.

## Reproduction requirements

Use the team's patched PianoMotion10M checkout, frozen wrist checkpoint, HuBERT features, shared caches and project evaluation modules. These scripts assume the team's wICE paths. Keep the original m2_hcaa and m2_selfattn directories separate. The training script can resume existing checkpoints. For an independent run use a fresh log directory in both scripts. The private MANO coefficients in tips.npz are excluded. Generate them locally with prepare_tips.py from the project root using the licensed MANO file and place the result in the private evaluation directory. Do not redistribute that file.

## Wrist check

Job 63214429 used the first 240 cached feature rows directly. On 196 valid clips, right-wrist Y standard deviation averaged 1.162 mm with the singleton mask, 0.866 mm without it and 14.418 mm for the reference. The unmasked singleton agreed with duplicate batch inference to within 0.001 mm. The singleton failed to reproduce every stored prediction, so these numbers are diagnostic only. The deployed predictor remains unchanged.
