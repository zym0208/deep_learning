"""Let stage 2 use a stage 1 run that has the CQT pitch input (train_wrist.py --extra cqt).

Stage 2 only ever gives Piano2Posi the cached feature tensor of a clip. So the CQT rides along in
the features: make_feat_cqt.py writes a second feature folder whose rows are [HuBERT 768 | CQT 88]
(one row per annotation frame, like extract_features.py), and PianoPose resamples both together
to 30 fps exactly as it does for the HuBERT features alone. Here Piano2Posi is patched so that, for 856-d inputs, it adds extra_map(CQT) to the projected HuBERT features (as WristNet
does) and returns only the 768 HuBERT dimensions as the stage 2 condition, so the U-Net sees
exactly what it sees in the baseline. For 768-d inputs it behaves like Piano2Posi.

Run from the PianoMotion10M folder:
  python posi_cqt.py <script.py> [script args]      e.g. run_variant.py ... / cache_predictions_m2.py ...
Other scripts can call apply() before they import models.piano2posi users.
"""
import os
import runpy
import sys

HUBERT, CQT = 768, 88


def apply():
    sys.path.insert(0, os.getcwd())
    import torch
    import torch.nn as nn
    import models.piano2posi as mp
    from models.utils import enc_dec_mask

    base = mp.Piano2Posi
    if getattr(base, "_wrist_cqt", False):
        return
    # patched in place (not a subclass): Piano2Posi.__init__ calls super(Piano2Posi, self) by name
    orig_init, orig_forward = base.__init__, base.forward

    def __init__(self, args):
        orig_init(self, args)
        self.extra_map = nn.Linear(CQT, self.feature_dim)

    def forward(self, audio, frame_num, return_hidden=False, gt=None):
        if not (audio.dim() == 3 and audio.shape[-1] == HUBERT + CQT):
            return orig_forward(self, audio, frame_num, return_hidden=return_hidden, gt=gt)
        assert gt is None and self.encoder_type == "transformer" and self.hidden_type == "audio_f"
        feat, extra = audio[..., :HUBERT], audio[..., HUBERT:]
        h = self.audio_feature_map_cont(feat) + self.extra_map(extra)
        T = h.shape[1]
        tgt_mask = None
        if audio.shape[0] == 1:               # same batch-size-1 rule as Piano2Posi
            tgt_mask = self.biased_mask1[:, :T, :T].clone().detach().to(device=audio.device)
        memory_mask = enc_dec_mask(audio.device, T, T)
        out = self.transformer_decoder(h.clone(), self.transformer_encoder(h), tgt_mask=tgt_mask,
                                       memory_mask=memory_mask)
        bs_output = self.bs_map_r(out)
        if return_hidden:
            return bs_output, feat.clone().detach()
        return bs_output

    base.__init__, base.forward, base._wrist_cqt = __init__, forward, True
    print("posi_cqt: Piano2Posi accepts [HuBERT | CQT] features", flush=True)


if __name__ == "__main__":
    apply()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
