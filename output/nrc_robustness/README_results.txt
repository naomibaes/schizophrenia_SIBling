NRC-VAD robustness analysis
===========================
Years: 1985-2025
Outcomes compared on their normalized 0-1 scales.

Annual lexicon agreement (Pearson r)
------------------------------------
schizophrenia, arousal: r=0.9034, p=6.392e-16
schizophrenia, valence: r=0.9685, p=3.729e-25
schizophrenic, arousal: r=0.7486, p=1.822e-08
schizophrenic, valence: r=0.9291, p=1.937e-18

NRC linear-versus-quadratic comparisons
-----------------------------------------
schizophrenia, arousal: LR=11.5233, p=0.0006873, delta AIC=-9.523; comparison favors quadratic; primary paper specification=quadratic.
schizophrenia, valence: LR=13.7302, p=0.000211, delta AIC=-11.730; comparison favors quadratic; primary paper specification=quadratic.
schizophrenic, arousal: LR=3.7899, p=0.05156, delta AIC=-1.790; comparison favors linear; primary paper specification=quadratic.
schizophrenic, valence: LR=0.0148, p=0.9032, delta AIC=1.985; comparison favors linear; primary paper specification=linear.

Media-attention-adjusted primary specifications: fitted

Important interpretation note
-----------------------------
The principal robustness question is whether direction, shape, and inferential
conclusions are consistent across lexicons. Raw Warriner and NRC-VAD scores
are on different scales and should not be compared directly.
