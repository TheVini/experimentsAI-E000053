# E000053 — Do the Muon and normalization-free findings of Tiny Shakespeare repeat on a second text? Pride and Prejudice with the 4-layer character-level GPT

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000053 |
| Techniques | Muon optimizer (Newton-Schulz orthogonalized Nesterov momentum), AdamW, fixed scaled residual without normalization, pre-LayerNorm transformer, paired equivalence testing (paired TOST, Holm), independent tuning draws per arm, same-length tuning with two tuning seeds |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds, a PAIRED analysis chosen in advance (the lesson of E000047), three independently tuned arms at the same length as the final runs, 10 seeds per arm each with its own held-out passage shared by the arms, no divergence; A second, unrelated corpus (public-domain novel, downloaded from Project Gutenberg) tests whether the Muon and normalization findings depend on the first text; Reports both an effect that is consistent in every seed but below the pre-registered threshold (Muon, +0.0185) and an equivalence failure by a wide margin (scaled residual, +0.447), and the cost of Muon in seconds / − Reduced exploratory protocol: 6 trials of 2 tuning seeds per arm; the scaled-residual arm is hyperparameter-sensitive (median tuning loss 2.44), so the best of 6 draws can still be far from its optimum and the +0.447 gap may partly reflect tuning; One additional corpus, one width (4 layers) and 3000 steps; the Muon effect is compared with the first text only descriptively (E000005 used other steps and protocol); Muon is compared at equal steps, not equal clock (1.9 times slower); the 0.02 nats/char threshold was chosen before the run and C1 misses it by a small amount (the interval [0.0143, 0.0228] contains it) |
| Potential benefits | Evidence that the Muon advantage on a small character-level GPT is text-dependent (0.0185 nats/char on a second novel against 0.094 on the first text) while still positive in every seed, and that removing LayerNorm in favour of a fixed scaled residual is much worse on this text (0.447 nats/char) than at 4 layers and 10 000 steps in E000016, so the equivalence there should not be generalised |
| Processing time | 01:01:52 |
| Conclusion | H1 is not supported: on a second text (Pride and Prejudice, Project Gutenberg) with a 4-layer character-level GPT (3000 steps, 10 seeds per arm, paired by seed, each arm tuned with 6 independent trials of 2 tuning seeds) Muon lowers the test loss of the pre-LayerNorm model by 0.0185 nats/char [0.0143, 0.0228] and is better in all 10 seeds, but the difference is not shown to exceed the pre-registered 0.02 threshold (Holm p = 1; the interval contains 0.02), and the fixed scaled residual without normalization is 0.4472 nats/char [0.4269, 0.4676] worse than LayerNorm in all 10 seeds, nowhere near the +-0.02 equivalence margin. So Muon helps on this text by far less than the 0.094 nats/char found on the first text (E000005, different steps) and the normalization-free model is clearly not equivalent here. Exploratory: Muon is 1.9 times slower per run (91 s against 48 s; scaled residual 30 s); the scaled residual is the arm most sensitive to its hyperparameters (median validation loss over the 6 random draws 2.44 against 1.30 for LayerNorm). Limits: one second text, one width and depth, 3000 steps, a reduced tuning protocol (6 trials per arm), Muon compared at equal steps and not at equal clock. |
| Concluded on | 2026-12-28 |
| Fields that may benefit | optimization, language modelling, normalization |
| Relevance at conclusion | 2.10N 1.5 · E 3 · R 3 · T 1.25 · A 1 · C 2.5 |
| Relevance at last commit | 2.10N 1.5 · E 3 · R 3 · T 1.25 · A 1 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25722042](https://doi.org/10.5281/zenodo.25722042) (all versions); v1.0.0: [10.5281/zenodo.25722043](https://doi.org/10.5281/zenodo.25722043) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000053](https://huggingface.co/datasets/Vigomba/experimentsAI-E000053) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-28 · ERS at conclusion: 2.10 · ERS at last commit: 2.10 · Total processing time: 01:01:52 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000053` before the first run. `derived_from`: E000005. Exploratory tier with a reduced protocol (6 tuning trials, 2 tuning seeds, 3000 steps), logged in the approval log.

## 1. Intention and hypothesis

The Muon and normalization-free results of this repository (E000005: Muon better than tuned AdamW by 0.094 nats/char; E000008-r2 and E000016: a fixed scaled residual inconclusive at 4000 steps and equivalent to LayerNorm at 10000) come from one corpus, Tiny Shakespeare, and E000047 (8 layers) showed that the design of the comparison matters. This experiment repeats the two comparisons on a second text, Pride and Prejudice (Project Gutenberg eBook 1342, public domain in the United States; 728 750 characters after removing the Gutenberg header and licence, 91 distinct characters), with the 4-layer GPT of E000005 and three arms: `ln_adamw`, `ln_muon`, `scaled_res_adamw` (no normalization, fixed tuned residual scale).

- **Data:** one text file downloaded on first use from `gutenberg.org` (about 0.77 MB, outside git, free official source, logged in the approval log); 90/5/5 split rotated by `shift`; the final run of seed s holds out the passage obtained by rotating the corpus by s/10 of its length (every arm sees the same passage for the same seed); tuning uses shift 0.
- **Model and schedule:** 4 pre-norm blocks (d 128, 4 heads, context 128, about 0.84M parameters), batch 64, dropout 0.1, bf16 autocast, 3000 steps, 5% warm-up then cosine to 10% of the peak. Muon (5 Newton-Schulz steps, Nesterov momentum 0.95) on the 16 hidden matrices, AdamW (no weight decay) on the rest with its own tuned learning rate; the AdamW arms use decoupled weight decay on the hidden matrices only. The scaled-residual arm removes every normalization including the final one and multiplies both residual branches by a tuned constant in [0.1, 1].
- **Tuning (equal budget per arm, same length as the final runs):** 6 independent random-search trials per arm (own random stream), each trained with two tuning seeds (1000, 1001), scored by the mean validation loss; ranges as in E000047.
- **Confirmatory, PAIRED by seed (a lesson of E000047):** C1 loss(ln_adamw) - loss(ln_muon) > 0.02 nats/char (one-sided paired t-test); C2 loss(scaled_res_adamw) - loss(ln_adamw) within +-0.02 (paired TOST); Holm over the two; **H1** = both shown. The margin 0.02 is the one of E000005, E000008-r2, E000016 and E000047.
- **Exploratory (uncorrected):** paired loss(scaled_res_adamw) - loss(ln_muon), the unpaired Welch versions of C1 and C2 for comparison, seconds per run, divergences, and a descriptive comparison with the Shakespeare numbers.
- **Adaptation of the queue entry:** the entry asks for two corpora and a proxy as long as the final run; here one second corpus is used (a second would double the cost), the tuning proxy has the same length as the final run, and the protocol is reduced to fit the exploratory tier; logged in the approval log.
- **Expectation written before the run:** C1 probably holds (about 75%: the gain was 0.094 at 4 layers and 0.052 paired at 8 layers on Shakespeare); C2 is uncertain (about 35%: the scaled residual was +0.06 worse than LayerNorm at 1500 steps and 8 layers in E000047); I put H1 at about 25%.
- **Disclosure:** the analysis script was tested on synthetic data (checking the direction of all p-values); before the pre-registration commit I ran a 100-step smoke test of the three arms with one untuned configuration, not used for any decision; I know the results of E000005, E000008-r2, E000016 and E000047.
- **Literature (two real searches, 2026-12-28):** [1], [2], [3].

## 2. Methodology

### 2.1 Data
Pride and Prejudice, Project Gutenberg eBook 1342, downloaded on first use (about 0.77 MB).

### 2.2 Models and schedule
As described above (`src/model.py`, `src/optim.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000053-second-text-muon-norm-free
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 30 final runs (10 seeds in each of 3 arms), 0 diverged; 18 tuning trials (3 arms x 6 trials, each trained with 2 tuning seeds). The tuned configurations are in `configs/best_<arm>.yaml`.

### 3.1 Test loss and the confirmatory contrasts (paired by seed)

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


**Reading by the pre-registered rule:** C1 is **not shown**: Muon is better by 0.0185 nats/char [+0.0143, +0.0228] in all 10 seeds, but the one-sided paired test of 'difference > 0.02' gives p = 0.77 (Holm 1), because the interval contains 0.02. C2 is **not shown**: the scaled residual is 0.4472 nats/char [+0.4269, +0.4676] worse than LayerNorm in all 10 seeds, far outside +-0.02 (so equivalence is rejected, not merely unproven). **H1 is not supported** (my expectation was about 25%).

### 3.2 Exploratory comparisons (uncorrected)
- Seconds per run: AdamW 48, Muon 91 (1.9 times slower), scaled residual 30.
- Tuning: the median validation loss over the 6 random draws was 1.30 (LayerNorm, AdamW), 1.12 (LayerNorm, Muon) and 2.44 (scaled residual); the best draws were 1.1299, 1.1131 and 1.5755. The scaled residual is the arm most sensitive to its hyperparameters (selected scale 0.39, learning rate 0.0012); its best of 6 draws may be below its potential, so the 0.447 gap may be partly a tuning effect.
- Unpaired Welch versions of the same contrasts (shown in the table above) are wider because of the passage difficulty shared by the arms (C1 [-0.0054, +0.0424]); the paired analysis is the pre-registered one.
- Comparison with the first text (descriptive; E000005 used another step count and protocol): Muon better by 0.094 nats/char there, 0.0185 here.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the dropout draws, and each seed holds out a different passage of the corpus (the train, validation and test split of the corpus is rotated with the seed, so the training text differs accordingly); the three arms share the passage of each seed, hence the paired analysis. The tuning seeds vary the same things on the fixed validation passage. The intervals cover other seeds and passages of this one text, not other corpora.
- **Tuning.** Each arm has its own 6 independent tuning draws with two tuning seeds; the best of 6 can sit far from the optimum, the scaled-residual arm was hyperparameter-sensitive in E000047 (median tuning loss 1.99 against 1.56), and an arm difference mixes the method with its tuned configuration; the Muon arm has a different search space.
- **One text.** A single second text of 0.73M characters, a different genre and vocabulary but the same language and the same character-level setup; no claim about other corpora, tokenizations or model sizes.
- **Training length.** 3000 steps is shorter than the 10000 of E000016, where the scaled residual became equivalent; C2 is a statement about this schedule. Muon is compared at equal steps, not at equal clock (it is about 2.8 times slower per run in E000047).
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) The 0.02 threshold for C1 was fixed before the run and the observed difference of 0.0185 is a small miss, with the interval containing the threshold; I do not move the threshold. (2) The scaled-residual arm had a median tuning loss of 2.44, so with only 6 random draws its tuned configuration may be well below its potential. (3) Muon is not compared at equal clock.

### 3.5 Findings registered
- **F-227 (inconclusive):** H1 not supported; Muon better by 0.0185 nats/char in all 10 seeds but not shown above 0.02; the scaled residual is 0.447 worse than LayerNorm and not equivalent.
- **F-228 (exploratory):** Muon takes 1.9 times the time per run; the scaled-residual arm is hyperparameter-sensitive; the Muon gain is smaller than on the first text.

## 4. Paper draft

**Abstract.** Two findings of this repository come from character-level GPTs trained on Tiny Shakespeare: Muon beats AdamW and a fixed scaled residual can replace LayerNorm. We repeated them on a second text, Pride and Prejudice (4 layers, 3000 steps, 10 seeds per arm, paired by seed, each arm tuned with 6 independent trials). Muon lowered the test loss of the LayerNorm model by 0.0185 nats/char (95% CI [0.0143, 0.0228], better in all 10 seeds), which is not shown to exceed the pre-registered 0.02 threshold, and the scaled residual without normalization was 0.447 nats/char [0.427, 0.468] worse than LayerNorm, far outside the +-0.02 equivalence margin. Muon cost 1.9 times the time per run.

**Discussion.** The paired design removes the passage difficulty and gives tight intervals. On this text Muon still helps in every seed, but by about a fifth of the gain seen on the first text, so the size of the Muon advantage depends on the text (or on the step count, which differs); the pre-registered 0.02 threshold is missed by a small margin. The fixed scaled residual that matched LayerNorm at 4 layers and 10 000 steps in E000016 is far worse here at 3000 steps (0.447 nats/char), with a tuning that suggests sensitivity; whether it would close the gap with longer training or more tuning is not tested here.

**Conclusion.** By the pre-registered rule H1 is not supported: Muon is better but not shown above 0.02, and the normalization-free model is clearly not equivalent.



## 5. Relevance score

Both dates: 2026-12-28. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a repeat of my own two comparisons on a second text, so 1.5; E: "abs(d) >= 0.5 and p < 0.05 (or equivalence shown)" = 3, here a paired design with 10 seeds and consistent signs but the confirmatory rule is not met and one arm may be under-tuned, so 3.0; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1, scored 1.0; C: "active topic" = 3, a side replication of an active topic, scored 2.5). Hand computation: 0.25*1.5 + 0.25*3.0 + 0.15*3.0 + 0.10*1.25 + 0.15*1.0 + 0.10*2.5 = 0.375 + 0.750 + 0.450 + 0.125 + 0.150 + 0.250 = 2.100. ERS = **2.10** (N 1.5, E 3.0, R 3.0, T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | The two 2026-12-28 searches (snippet-level) found work on whether the benefit of Muon depends on the data and on reproducibility of optimizer comparisons (arXiv:2509.02046), a study of gated removal of normalization (arXiv:2602.10408) and related normalization-free and residual-scaling work (Fixup, SkipInit lines); none repeats a Muon against AdamW and a fixed scaled residual against LayerNorm comparison on a second small corpus, but the experiment repeats my own two comparisons with only the text changed: 1.5. |
| E evidence | 3.0 | H1 is not confirmed: the paired design is sound, 10 seeds, the scaled residual is clearly not equivalent (0.447 nats/char worse in all 10 seeds) and Muon is better in all 10 seeds, but the Muon difference misses the pre-registered threshold and the scaled-residual arm may be under-tuned (6 random draws, median validation loss 2.44), on one extra corpus and one width, so 3.0. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 0e1238db); one-command script; the corpus downloads from Project Gutenberg (eBook 1342); 01:01:52 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small language model; no application. |
| A applicability | 1.0 | No practical conclusion: Muon lowers the loss by about 0.02 nats/char at 1.9 times the time and the normalization-free model is much worse, in one small character-level GPT on two novels: 1.0. |
| C timeliness | 2.5 | Whether the gain of a new optimizer and the removal of normalization layers carry over to other corpora is an open question in 2025 and 2026 work (both searches returned recent papers), though a replication on one more novel is peripheral to the main debates: 2.5. |

Search queries: "Muon optimizer benefit depends on dataset small character-level transformer multiple corpora reproducibility of optimizer comparisons"; "removing LayerNorm from small transformers across datasets residual scaling Fixup SkipInit comparison language modeling generalization".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-28: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000047 | 1.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.85 |
| E000048 | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.03 |
| E000050 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| **E000053 (this)** | 1.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.10 |

- WARN: R: sentence identical to E000047: "no clean-clone run and no third-party reproduction...."  [+3 more previous experiments]
- WARN: T: justification text identical to E000047

<!-- END:ers-validation -->

## 6. References
1. Fantastic Pretraining Optimizers and Where to Find Them (arXiv:2509.02046).
2. When Does Muon Actually Win? A Paired Data-, Time-, and Tuning-Budget Benchmark (arXiv:2610.21555).
3. Gated Removal of Normalization in Transformers Enables Stable Training and Efficient Inference (arXiv:2602.10408).
4. E000005, E000008-r2, E000016 and E000047 (this repository).
