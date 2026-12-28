Test loss (nats/char, lower is better), 10 seeds per arm

| Arm | Test loss mean +- std | Diverged | s / run |
|---|---|---|---|
| ln_adamw | 1.1277 +- 0.0239 | 0 | 48 |
| ln_muon | 1.1092 +- 0.0269 | 0 | 91 |
| scaled_res_adamw | 1.5750 +- 0.0354 | 0 | 30 |

Confirmatory contrasts, paired by seed (Holm over 2)

| Contrast | Mean difference [95% CI] (nats/char) | p | p (Holm) | Shown? |
|---|---|---|---|---|
| C1: loss(ln_adamw) - loss(ln_muon) > 0.02 (Muon better) | +0.0185 [+0.0143, +0.0228] | 0.773 | 1 | no |
| C2: loss(scaled_res_adamw) - loss(ln_adamw) within +-0.02 (paired TOST; 90% CI [+0.4307, +0.4637]) | +0.4472 [+0.4269, +0.4676] | 1 | 1 | no |

H1 (C1 and C2 both shown): **not supported**

Exploratory (uncorrected): paired loss(scaled_res_adamw) - loss(ln_muon) = +0.4657 [+0.4433, +0.4882]; unpaired Welch versions for comparison: C1 +0.0185 [-0.0054, +0.0424], C2 +0.4472 [+0.4186, +0.4758]

Tuning (mean validation loss of 2 tuning seeds): ln_adamw best 1.1299, median 1.2990; ln_muon best 1.1131, median 1.1189; scaled_res_adamw best 1.5755, median 2.4396
