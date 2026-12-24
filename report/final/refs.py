"""IEEE-style reference strings. Each entry was checked against the publisher, the proceedings
page or arXiv on 24 Dec 2026 (see report/final/README.md for the links)."""

REFS = {
    "kong2021": "Q. Kong, B. Li, X. Song, Y. Wan, and Y. Wang, “High-resolution piano transcription with pedals by regressing onset and offset times,” "
                "*IEEE/ACM Trans. Audio, Speech, Lang. Process.*, vol. 29, pp. 3707–3717, 2021, doi: 10.1109/TASLP.2021.3121991.",
    "mano": "J. Romero, D. Tzionas, and M. J. Black, “Embodied hands: Modeling and capturing hands and bodies together,” "
            "*ACM Trans. Graph.*, vol. 36, no. 6, Art. no. 245, 2017, doi: 10.1145/3130800.3130883.",
    "pm10m": "Q. Gan, S. Wang, S. Wu, and J. Zhu, “PianoMotion10M: Dataset and benchmark for hand motion generation in piano performance,” "
             "in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.",
    "hubert": "W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and A. Mohamed, “HuBERT: Self-supervised speech representation learning "
              "by masked prediction of hidden units,” *IEEE/ACM Trans. Audio, Speech, Lang. Process.*, vol. 29, pp. 3451–3460, 2021, doi: 10.1109/TASLP.2021.3122291.",
    "s2c": "Z. Liu, M. Ou, Z. Xu, J. Huang, H. Han, R. Li, and X. Li, “Separate to collaborate: Dual-stream diffusion model for coordinated piano hand "
           "motion synthesis,” in *Proc. 33rd ACM Int. Conf. Multimedia (MM)*, 2025, pp. 9743–9752, doi: 10.1145/3746027.3755097.",
    "salimans2022": "T. Salimans and J. Ho, “Progressive distillation for fast sampling of diffusion models,” in *Proc. ICLR*, 2022.",
    "ddpm": "J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 6840–6851.",
    "ddim": "J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in *Proc. ICLR*, 2021.",
    "dpmpp": "C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu, “DPM-Solver++: Fast solver for guided sampling of diffusion probabilistic models,” "
             "*Mach. Intell. Res.*, vol. 22, pp. 730–751, 2025.",
    "theis2016": "L. Theis, A. van den Oord, and M. Bethge, “A note on the evaluation of generative models,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016, arXiv:1511.01844.",
    "nichol2021": "A. Q. Nichol and P. Dhariwal, “Improved denoising diffusion probabilistic models,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR 139, 2021, pp. 8162–8171.",
    "lin2024": "S. Lin, B. Liu, J. Li, and X. Yang, “Common diffusion noise schedules and sample steps are flawed,” in *Proc. IEEE/CVF Winter Conf. "
               "Appl. Comput. Vis. (WACV)*, 2024.",
    "alibi": "O. Press, N. A. Smith, and M. Lewis, “Train short, test long: Attention with linear biases enables input length extrapolation,” "
             "in *Proc. ICLR*, 2022.",
    "difftrans": "T. Ye, L. Dong, Y. Xia, Y. Sun, Y. Zhu, G. Huang, and F. Wei, “Differential Transformer,” in *Proc. ICLR*, 2025.",
    "flamingo": "J.-B. Alayrac *et al.*, “Flamingo: A visual language model for few-shot learning,” in *Proc. NeurIPS*, vol. 35, 2022, pp. 23716–23736.",
    "vaswani2017": "A. Vaswani *et al.*, “Attention is all you need,” in *Proc. NeurIPS*, vol. 30, 2017, pp. 5998–6008.",
    "unet": "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Proc. MICCAI*, LNCS 9351, 2015, pp. 234–241.",
    "yoon2020": "Y. Yoon, B. Cha, J.-H. Lee, M. Jang, J. Lee, J. Kim, and G. Lee, “Speech gesture generation from the trimodal context of text, audio, "
                "and speaker identity,” *ACM Trans. Graph.*, vol. 39, no. 6, Art. no. 222, 2020, doi: 10.1145/3414685.3417838.",
    "martinez2017": "J. Martinez, M. J. Black, and J. Romero, “On human motion prediction using recurrent neural networks,” in *Proc. IEEE Conf. "
                    "Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 2891–2900.",
    "shlizerman2018": "E. Shlizerman, L. Dery, H. Schoen, and I. Kemelmacher-Shlizerman, “Audio to body dynamics,” in *Proc. IEEE/CVF CVPR*, 2018, pp. 7574–7583.",
    "edge": "J. Tseng, R. Castellon, and C. K. Liu, “EDGE: Editable dance generation from music,” in *Proc. IEEE/CVF CVPR*, 2023, pp. 448–458.",
    "mdm": "G. Tevet, S. Raab, B. Gordon, Y. Shafir, D. Cohen-Or, and A. H. Bermano, “Human motion diffusion model,” in *Proc. ICLR*, 2023.",
    "furelise": "R. Wang, P. Xu, H. Shi, E. Schumann, and C. K. Liu, “FürElise: Capturing and physically synthesizing hand motion of piano "
                "performance,” in *Proc. SIGGRAPH Asia 2024 Conf. Papers*, 2024, pp. 1–11, doi: 10.1145/3680528.3687703.",
    "tipiano": "J. Bae *et al.*, “Tipiano: Cascaded piano hand motion synthesis via fingertip priors,” arXiv:2604.09692, 2026.",
    "robopianist": "K. Zakka *et al.*, “RoboPianist: Dexterous piano playing with deep reinforcement learning,” in *Proc. Conf. Robot Learn. (CoRL)*, PMLR 229, 2023, pp. 2975–2994.",
    "pianomime": "C. Qian, J. Urain, K. Zakka, and J. Peters, “PianoMime: Learning a generalist, dexterous piano player from internet demonstrations,” "
                 "in *Proc. CoRL*, 2024.",
    "efron1993": "B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.",
    "bouthillier2021": "X. Bouthillier *et al.*, “Accounting for variance in machine learning benchmarks,” in *Proc. Mach. Learn. Syst. (MLSys)*, 2021.",
    "l2sp": "X. Li, Y. Grandvalet, and F. Davoine, “Explicit inductive bias for transfer learning with convolutional networks,” in *Proc. ICML*, PMLR 80, 2018, pp. 2825–2834.",
    "adamw": "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *Proc. ICLR*, 2019.",
    "gru": "K. Cho *et al.*, “Learning phrase representations using RNN encoder–decoder for statistical machine translation,” in *Proc. EMNLP*, 2014, pp. 1724–1734.",
    "brown1991": "J. C. Brown, “Calculation of a constant Q spectral transform,” *J. Acoust. Soc. Am.*, vol. 89, no. 1, pp. 425–434, 1991.",
    "karras2022": "T. Karras, M. Aittala, T. Aila, and S. Laine, “Elucidating the design space of diffusion-based generative models,” in *Proc. NeurIPS*, "
                  "vol. 35, 2022, pp. 26565–26577.",
    "pianoflow": "X. Wang, K. Ruan, J. Han, K. Zhou, and G. Wang, “PianoFlow: Music-aware streaming piano motion generation with bimanual coordination,” "
                 "arXiv:2604.12856, 2026.",
}
