# Where each number in the report comes from

| Report location | Source |
|---|---|
| Table III, Section VI-A (all accuracy, FGD, key hit, timing lift, sensitivity, cross-fit) | `/mnt/project-files/eval_speed/results_v1/tables.md`, `summary.csv`, `FINDINGS.md` (wICE jobs 63336078, 63336212; `experiments/unified_eval` @ dca79cb, branch yumin/project-thread-qq65zm) |
| Fig. 1, Fig. 2 | `results_v1/keyhit_lift.png`, `results_v1/amplitude.png` |
| Section VI-B amplitude ratios (0.31/0.17, 0.87/0.73, speed 0.52) | `results_v1/tables.md`, movement amplitude tables |
| Section VI-B candidate causes, configurations | `/mnt/project-files/wrist/REPORT_NOTES.md` (branch yumin/project-thread-foubtd) |
| Table IV, mirror test (23.9° vs 169.6°), copy β, HCAA − Self contrasts | `/mnt/project-files/hcaa/HCAA_methods_and_findings.md` §4, §6.1 (branch yumin/project-thread-djrlag) |
| Table II parameter counts | `model2/README.md`, branch yumin/project-thread-djrlag |
| Section VI-E December S2C contrasts, H1–H6 design | `results_v1/FINDINGS.md` §4; `experiments/s2c_finetune/README.md` (branch yumin/project-thread-s0mx1o) |
| Fig. 3, toy sampler numbers | `/mnt/project-files/eval_speed/toy/toy_sd.csv`, `toy_sd.png` |
| Table I (decoder study), 1.16 → 0.86 mm mask observation, Unity 148 s | December report, branch claude/final-report-demo (`report/Playing_by_Ear_Report.pdf`) |
| Data split sizes, audit | Coordinator's data audit (23 Dec); PianoMotion10M paper (8,399 test clips, 14 uploaders) |
| References | checked online 24 Dec; `/mnt/project-files/report_review/verified_references.md` |
- VI-F paired differences vs 1000-step reference: /mnt/project-files/eval_speed/results_sampling/paired_vs_1000.md
- VI-F spread split at 2 Hz + Self confirmation + measured CPU times: results_sampling/spread_ratios.md, FINDINGS.md §1b
- VI-D S2C mask, VI-E H1/H4/H7: /mnt/project-files/s2c_finetune/REPORT_NOTES.md (A final, 24 Dec 11:05)
- VI-E H5: REPORT_NOTES.md row H5 (final 24 Dec 11:38)
- VI-C seeded study (seeds 1+2): /mnt/project-files/hcaa/seed_contrasts_s12.md, HCAA_methods_and_findings.md §6.5, fig_hcaa_seeds_s12.png
- VI-C Self seed1 finger speed 0.93x / jerk 1.25x: /mnt/project-files/eval_speed/results_interim1/FINDINGS.md item 5
- VI-C accuracy/key hit/lift over seeds: /mnt/project-files/eval_speed/results_final/FINDINGS.md (interim final, job 63344228)
- VI-E H3 (C2-C4 validation curves, pose stats): s2c_finetune/REPORT_NOTES.md row H3, SECTION_DRAFT.md (24 Dec 16:50)
- VI-E C1 and H2 legacy-val noise: SECTION_DRAFT.md / REPORT_NOTES.md (24 Dec 16:56), figs fig_s2c_finetune_curves.png
- VI-B retrained on B: wrist/REPORT_NOTES.md §7.6 (final_early2 24 Dec 19:09) + wrist thread message 24 Dec 18:11Z
- VI-F S2C sampling: results_sampling/FINDINGS.md §4 (H100 run 63337245_0, eval 63354165)
- Discussion seen/unseen uploaders: eval_speed/results_final/uploader_split.md (early eval 2, 24 Dec)
- Discussion new wrists vs S2C by uploader group: eval_speed/results_final/uploader_split.md, uploader_split_vs_s2c.md
- Train videos per test uploader: /mnt/project-files/train_uploader_counts.csv (pianomotion_8020 lists)
- VI-E S2C held-out TEST: s2c_finetune/REPORT_NOTES.md H3 (25 Dec 05:01 Brussels)
- VI-F Model 2 GPU timing: results_sampling/FINDINGS.md §1c, gpu_timing_a100.csv (job 63344329)
- Final evaluation set: eval_speed/results_final (job 63362553, 95 models); sampling A100 times, S2C DDPM-100/250, S2C TEST key/lift
