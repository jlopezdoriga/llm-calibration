"""Print the 3-seed semantic VAE vs temperature results from the exported npz.

Usage: python scripts/print_vae_results.py [path/to/vae_semantic_trivia_qa_3seeds.npz]
"""
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "vae_semantic_trivia_qa_3seeds.npz"
z = np.load(path)
arms = list(z["arms"])
measures = list(z["measures"][:5])
metrics = list(z["metrics"])
losses = list(z["losses"])
am = z["arm_metrics"]  # (A, M5, K, [est, lo, hi])
ss = z["seed_stats"]  # (L, M5, K, [mean, sd])
cv = z["comparison_values"]  # (C, M5, K, [diff, lo, hi, seeds_same_sign])

SHOW = ["accuracy", "brier", "ece", "smooth_ece", "auroc"]
BETTER = {"accuracy": "higher", "brier": "lower", "ece": "lower", "smooth_ece": "lower", "auroc": "higher"}
SINGLE = ["base", "vae4llm_amz", "temp_brier", "temp_nll", "temp_answer_nll"]

for metric in SHOW:
    k = metrics.index(metric)
    print(f"\n=== {metric} ({BETTER[metric]} is better) ===")
    print(f"{'arm':<22}" + "".join(f"{m:>16}" for m in measures))
    for arm in SINGLE:
        a = arms.index(arm)
        print(f"{arm:<22}" + "".join(f"{am[a, j, k, 0]:>16.4f}" for j in range(5)))
    for l, loss in enumerate(losses):
        cells = "".join(f"{ss[l, j, k, 0]:>9.4f} ±{ss[l, j, k, 1]:.3f}" for j in range(5))
        print(f"{'vae_' + loss + ' (3 seeds)':<22}" + cells)

print("\n=== Paired differences (3-seed mean), 95% CI over questions; * = CI excludes 0; [n/3 seeds same sign] ===")
for c, name in enumerate(z["comparisons"]):
    print(f"\n{name}")
    print(f"{'metric':<12}" + "".join(f"{m:>28}" for m in measures))
    for metric in ["brier", "smooth_ece", "auroc"]:
        k = metrics.index(metric)
        cells = ""
        for j in range(5):
            d, lo, hi, n = cv[c, j, k]
            star = "*" if lo > 0 or hi < 0 else " "
            cells += f"{d:>+8.4f}{star}[{lo:+.3f},{hi:+.3f}] {int(n)}/3"
        print(f"{metric:<12}" + cells)
