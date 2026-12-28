"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test loss in nats per character (lower is better), 10 seeds per arm; seed s holds out the same passage in every arm, so every contrast is PAIRED by seed.
Confirmatory (paired t-test on the per-seed differences, Holm over 2):
  C1 (superiority of Muon): loss(ln_adamw) - loss(ln_muon) > 0.02 nats  (one-sided test of H0: mean difference <= 0.02)
  C2 (equivalence of the normalization-free arm): loss(scaled_res_adamw) - loss(ln_adamw) within +-0.02 nats (paired TOST)
H1 = C1 and C2 both shown. Exploratory (uncorrected, paired): loss(scaled_res_adamw) - loss(ln_muon), seconds per run, divergences, and an unpaired Welch version of C1 and C2 for comparison."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ["ln_adamw", "ln_muon", "scaled_res_adamw"]
M = 0.02


def load(arm, key="loss"):
    return np.array([json.loads((RES / "final" / f"{arm}_seed{s}.json").read_text(encoding="utf-8"))[key] for s in range(10)], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    d = a - b; n = len(d)
    se = d.std(ddof=1) / math.sqrt(n); df = n - 1
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return d.mean(), se, df, [d.mean() - t95 * se, d.mean() + t95 * se], [d.mean() - t90 * se, d.mean() + t90 * se]


def welch(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    d = a.mean() - b.mean(); t = stats.t.ppf(0.975, df)
    return d, [d - t * se, d + t * se]


def main():
    out = {"arms": {}, "confirmatory": {}}
    L = ["Test loss (nats/char, lower is better), 10 seeds per arm", "", "| Arm | Test loss mean +- std | Diverged | s / run |", "|---|---|---|---|"]
    for a in ARMS:
        x = load(a)
        out["arms"][a] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "diverged": int(load(a, "diverged").sum()), "sec": float(load(a, "train_seconds").mean())}
        L.append(f"| {a} | {x.mean():.4f} +- {x.std(ddof=1):.4f} | {out['arms'][a]['diverged']} | {out['arms'][a]['sec']:.0f} |")
    A, Mu, S = load("ln_adamw"), load("ln_muon"), load("scaled_res_adamw")
    d1, se1, df1, ci1, _ = paired(A, Mu)
    p1 = stats.t.sf((d1 - M) / se1, df1)                                  # H0: d1 <= M
    d2, se2, df2, ci2, ci2_90 = paired(S, A)
    p2 = max(stats.t.sf((d2 + M) / se2, df2), stats.t.cdf((d2 - M) / se2, df2))   # paired TOST
    adj = holm(np.array([p1, p2]))
    out["confirmatory"] = {"C1": {"diff": d1, "ci95": ci1, "p": float(p1), "p_holm": float(adj[0]), "shown": bool(adj[0] < 0.05)},
                           "C2": {"diff": d2, "ci95": ci2, "ci90": ci2_90, "p": float(p2), "p_holm": float(adj[1]), "shown": bool(adj[1] < 0.05)}}
    L += ["", "Confirmatory contrasts, paired by seed (Holm over 2)", "", "| Contrast | Mean difference [95% CI] (nats/char) | p | p (Holm) | Shown? |", "|---|---|---|---|---|",
          f"| C1: loss(ln_adamw) - loss(ln_muon) > {M} (Muon better) | {d1:+.4f} [{ci1[0]:+.4f}, {ci1[1]:+.4f}] | {p1:.3g} | {adj[0]:.3g} | {'yes' if adj[0] < 0.05 else 'no'} |",
          f"| C2: loss(scaled_res_adamw) - loss(ln_adamw) within +-{M} (paired TOST; 90% CI [{ci2_90[0]:+.4f}, {ci2_90[1]:+.4f}]) | {d2:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}] | {p2:.3g} | {adj[1]:.3g} | {'yes' if adj[1] < 0.05 else 'no'} |"]
    h1 = bool(all(adj < 0.05)); out["h1"] = h1
    d3, _, _, ci3, _ = paired(S, Mu)
    w1, wc1 = welch(A, Mu); w2, wc2 = welch(S, A)
    out["exploratory"] = {"scaled_res_adamw-ln_muon_paired": {"diff": d3, "ci95": ci3}, "welch_C1": {"diff": w1, "ci95": wc1}, "welch_C2": {"diff": w2, "ci95": wc2}}
    L += ["", "H1 (C1 and C2 both shown): " + ("**supported**" if h1 else "**not supported**"), "",
          f"Exploratory (uncorrected): paired loss(scaled_res_adamw) - loss(ln_muon) = {d3:+.4f} [{ci3[0]:+.4f}, {ci3[1]:+.4f}]; "
          f"unpaired Welch versions for comparison: C1 {w1:+.4f} [{wc1[0]:+.4f}, {wc1[1]:+.4f}], C2 {w2:+.4f} [{wc2[0]:+.4f}, {wc2[1]:+.4f}]"]
    tune = {}
    for p in (RES / "tune").glob("*_trial*.json"):
        j = json.loads(p.read_text(encoding="utf-8")); tune.setdefault(j["arm"], []).append(j["loss"])
    out["tuning"] = {k: {"best_val": min(v), "median_val": float(np.median(v)), "trials": len(v)} for k, v in sorted(tune.items())}
    L += ["", "Tuning (mean validation loss of 2 tuning seeds): " + "; ".join(f"{k} best {v['best_val']:.4f}, median {v['median_val']:.4f}" for k, v in out["tuning"].items())]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
