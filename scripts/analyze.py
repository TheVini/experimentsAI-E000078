"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Arms at EQUAL TOTAL BITS (budget = dense CNN at width 0.5, 16 bits per counted weight): dense (1 member), single (one ternary CNN of width ~1.59), ens2 / ens4 / ens8 (2, 4, 8 ternary CNNs of
width ~1.12 / 0.79 / 0.56, softmax outputs averaged). 8 seeds per arm, test accuracy in %. A diverged member is counted (n_diverged).
Confirmatory (Holm over 6), for N in {2, 4, 8}:
  A_N  acc(ens_N) - acc(dense)  > +0.5 pp   (one-sided Welch-Satterthwaite, H0: difference <= +0.5)
  B_N  acc(ens_N) - acc(single) > -0.5 pp   (non-inferiority, one-sided, H0: difference <= -0.5)
H1 = A_4 and B_4 both shown (N = 4 is the pre-registered primary ensemble size); the other N are confirmatory within the Holm family but do not decide H1.
Exploratory (uncorrected): superiority of each ensemble over the single wide ternary CNN (95% CI), single against dense, member accuracy, ensemble gain over its members, NLL, bits, seconds."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS = SP["arms"]
NS = [2, 4, 8]


def cell(arm, field):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def diff(a, b):
    est = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    return {"est": float(est), "se": se, "df": float(df), "ci95": [float(est - t * se), float(est + t * se)]}


def p_greater(c, shift):
    return float(stats.t.sf((c["est"] - shift) / c["se"], c["df"]))


def fmt(c):
    return f"{c['est']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"


def main():
    out = {"cells": {}, "confirmatory": {}, "exploratory": {}}
    L = ["Test accuracy (%) of the ensemble (mean of member softmax outputs), mean +- std over 8 seeds; member = mean accuracy of one member; NLL in nats; bits in Mbit (counted weights; other parameters at 16 bits in brackets)", "",
         "| Arm | Members | Ensemble acc. | Member acc. | NLL | Counted Mbit (other) | Train s / seed | Diverged members | Tuning best val / median val |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        acc, mem, nll, sec = cell(a, "acc"), cell(a, "member_acc_mean"), cell(a, "nll"), cell(a, "train_seconds")
        cb, ob = cell(a, "counted_bits")[0], cell(a, "other_bits")[0]; k = int(cell(a, "members")[0]); nd = int(cell(a, "n_diverged").sum())
        cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}.yaml", encoding="utf-8"))
        out["cells"][a] = {"mean": float(acc.mean()), "std": float(acc.std(ddof=1)), "member_mean": float(mem.mean()), "nll": float(nll.mean()), "counted_bits": cb, "other_bits": ob, "members": k, "seconds": float(sec.mean()), "n_diverged": nd}
        L.append(f"| {a} | {k} | {acc.mean():.2f} +- {acc.std(ddof=1):.2f} | {mem.mean():.2f} | {nll.mean():.3f} | {cb / 1e6:.3f} ({ob / 1e6:.3f}) | {sec.mean():.0f} | {nd} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    cs, ps, names = [], [], []
    for n in NS:
        e = cell(f"ens{n}", "acc")
        A = diff(e, cell("dense", "acc")); B = diff(e, cell("single", "acc"))
        cs += [("A", n, A), ("B", n, B)]; ps += [p_greater(A, 0.5), p_greater(B, -0.5)]
    adj = holm(np.array(ps))
    L += ["", "Confirmatory contrasts (Holm over 6)", "",
          "| Contrast | Estimate [95% CI] (pp) | p (one-sided) | p (Holm) | Shown? |", "|---|---|---|---|---|"]
    for (kind, n, c), p, ph in zip(cs, ps, adj):
        desc = f"A_{n}: ens{n} - dense > +0.5" if kind == "A" else f"B_{n}: ens{n} - single > -0.5 (non-inferior)"
        out["confirmatory"][f"{kind}_{n}"] = {**c, "p": p, "p_holm": float(ph), "shown": bool(ph < 0.05)}
        L.append(f"| {desc} | {fmt(c)} | {p:.4g} | {ph:.4g} | {'yes' if ph < 0.05 else 'no'} |")
    h1 = bool(out["confirmatory"]["A_4"]["shown"] and out["confirmatory"]["B_4"]["shown"])
    out["h1"] = h1
    L += ["", "H1 (A_4 and B_4 both shown): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected, 95% CI, pp)", "",
          "| Comparison | Estimate [95% CI] |", "|---|---|"]
    ex = {"single_vs_dense": diff(cell("single", "acc"), cell("dense", "acc"))}
    for n in NS:
        ex[f"ens{n}_vs_single"] = diff(cell(f"ens{n}", "acc"), cell("single", "acc"))
        ex[f"ens{n}_vs_dense"] = diff(cell(f"ens{n}", "acc"), cell("dense", "acc"))
        ex[f"ens{n}_gain_over_members"] = diff(cell(f"ens{n}", "acc"), cell(f"ens{n}", "member_acc_mean"))
    for k, c in ex.items():
        out["exploratory"][k] = c
        L.append(f"| {k.replace('_', ' ')} | {fmt(c)} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
