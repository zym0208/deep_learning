# Playing by Ear

Run Demo/PianoHandsDemo.exe on this PC. Select Clip 1 and press Play. For Clips 1 through 14, HCAA is our shared-weight dual-stream model, S2C is the released baseline, and Reference shows video-derived MANO. Clip 15 only has the S2C baseline and reference. The scene uses the same fitted keyboard for each version of a prepared clip. The sleeves are procedural extensions for display. Only the hands are predicted.

## Live inference

My music > Open audio runs Live/generate.py with D:/PianoDemo/py/Scripts/python.exe. Keep this folder in place on this PC. The prepared examples can play without a cluster. Generation requires the local Python environment, NVIDIA GPU, transcription weights, MANO asset, and D:/PianoDemo/fetched including code and weights. Model 2 uses m2_hcaa at step 14000, including the wrist predictor, with HuBERT-base. Live inference does not call S2C. Input is padded to 8-second windows, up to 32 seconds. Window joins can jump.

Two_passages.wav combines seconds 1 to 5 from BV1CK411U7yT_seq_0011 and BV1du411X7Su_seq_0003 with short fades. It tests generation, not unseen-data performance. The Unity test supplied this file by command line to the same GenerateFile method used after the file picker. In one test it took 148 seconds to generate 240 frames and 120 estimated notes. The new recording is in My music. The final player enforces ascending pitch to the right. See newclip.log for the final fit and liveRun.log for the initial generation before that display fix. Live keyboard alignment is fitted to predictions so its percentage is not comparable to the test table.

## Evidence and limitations

Local tables are in D:/PianoDemo/fetched/eval. Clip_audit.csv reports a selected 14-clip diagnostic from D:/PianoDemo/fetched/clips. Each clip uses valid frames only. Coordinates come from raw prediction files, before display transforms. Matched_results.csv contains the four systems evaluated on the same 197 test clips. Motion errors use 45,549 valid right-hand frames in 196 clips. Key hit is the mean over 147 clips with a reference keyboard fit below one key width RMS. Paired_results.csv reports paired differences. These tables supersede the exploratory subset. The Unity renderer levels average finger tilt and stabilizes camera depth for display. It does not enforce physical contact.

The current report is Playing_by_Ear_Report.docx and its PDF. Use Playing_by_Ear_updated.pdf and Poster_talk_updated.pdf for the poster session. The separate Ablation directory contains the self-attention control. Its training and evaluation are independent of the four-system table.

Source is the Unity project copy for Unity 2022.3.62f3c1. BuildDemo.Build writes the local Demo folder. The original D:/PianoDemo/app is unchanged.
