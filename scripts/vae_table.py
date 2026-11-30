"""Accuracy, ECE and AUROC per calibration method, training loss and confidence measure.

ECE is 15 equal-mass bins, as in the report. VIPER rows are the mean ± sd over head seeds 0-2;
the sequence measure exists only for seed 0. Writes a long-format CSV next to the npz.

Usage: python scripts/vae_table.py [path/to/vae_semantic_trivia_qa_3seeds.npz]
"""
import csv
import sys

import numpy as np

sys.path.insert(0, "src")
from madcal.metrics import auroc  # noqa: E402
from madcal.metrics.ece import ece_equal_mass  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "vae_semantic_trivia_qa_3seeds.npz"
z = np.load(path)
arms = list(z["arms"])
measures = list(z["measures"])
C, Y = z["confidence"], z["correct"]

ROWS = [
    ("Base", "—", ["base"]),
    ("VIPER (VAE4LLM, Amazon passages)", "paper: token NLL on passages", ["vae4llm_amz"]),
    ("Global T (1.262)", "Brier", ["temp_brier"]),
    ("Global T (1.320)", "log loss", ["temp_nll"]),
    ("Global T (1.366)", "token NLL", ["temp_answer_nll"]),
    ("VIPER, answer-trained", "Brier", ["vae_brier", "vae_brier_s1", "vae_brier_s2"]),
    ("VIPER, answer-trained", "log loss", ["vae_nll", "vae_nll_s1", "vae_nll_s2"]),
    ("VIPER, answer-trained", "token NLL", ["vae_answer_nll", "vae_answer_nll_s1", "vae_answer_nll_s2"]),
]


def fmt(v):
    v = np.asarray(v)
    return f"{v[0]:.3f}" if len(v) == 1 else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


records = []
for method, loss, names in ROWS:
    idx = [arms.index(n) for n in names]
    acc = [Y[a].mean() for a in idx]
    for j, m in enumerate(measures):
        ok = [a for a in idx if not np.isnan(C[a, j]).all()]
        if not ok:
            continue
        ece = [ece_equal_mass(C[a, j], Y[a], n_bins=15) for a in ok]
        auc = [auroc(C[a, j], Y[a]) for a in ok]
        records.append(dict(method=method, loss=loss, measure=m, n_seeds=len(ok),
                            accuracy=np.mean([Y[a].mean() for a in ok]),
                            accuracy_sd=np.std([Y[a].mean() for a in ok], ddof=1) if len(ok) > 1 else 0.0,
                            ece=np.mean(ece), ece_sd=np.std(ece, ddof=1) if len(ok) > 1 else 0.0,
                            auroc=np.mean(auc), auroc_sd=np.std(auc, ddof=1) if len(ok) > 1 else 0.0))
    print(f"| {method} | {loss} | {len(idx)} | {fmt(acc)} |", end="")
    print("".join(
        f" {fmt([ece_equal_mass(C[a, j], Y[a], n_bins=15) for a in idx if not np.isnan(C[a, j]).all()])}"
        f" / {fmt([auroc(C[a, j], Y[a]) for a in idx if not np.isnan(C[a, j]).all()])} |"
        if any(not np.isnan(C[a, j]).all() for a in idx) else " — |"
        for j in range(len(measures))))

out = path.replace(".npz", "_table.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
print(f"\nwrote {out}")
