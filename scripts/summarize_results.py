from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
models = ["baseline", "robust", "robust_v2", "robust_v2_nocons"]
labels = ["Baseline", "V1", "V2-C", "V2-N"]
conditions = pd.read_csv(ROOT / "results/robustness/ablation_comparison_4models.csv")
assert len(conditions) == 25 and conditions.condition.is_unique
transformed = conditions[conditions.condition != "clean"]
means = transformed.groupby("condition_group")[models].mean()
assert transformed.groupby("condition_group").size().to_dict() == {"codec_channel": 10, "combined": 5, "noise_reverb": 9}
means = means.loc[["noise_reverb", "codec_channel", "combined"]]
means.to_csv(OUT / "group_means.csv")
print(means.round(3))
ax = means.set_axis(labels, axis=1).plot.bar(rot=0, figsize=(9, 4), color=["#64748b", "#2563eb", "#e49b36", "#168477"])
ax.set_ylabel("Mean EER (%)")
ax.set_xlabel("")
ax.set_xticklabels(["Noise / Reverb", "Codec / Channel", "Combined"])
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
ax.figure.tight_layout()
ax.figure.savefig(OUT / "group_eer.png", dpi=180, bbox_inches="tight")
repeat = pd.read_csv(ROOT / "results/repeat_seed/seed_repeat_comparison.csv")
assert set(repeat.condition) == set(conditions.condition)
rows = []
for name, frame in [("clean", repeat[repeat.condition == "clean"]), *list(repeat[repeat.condition != "clean"].groupby("group")), ("all_transformed", repeat[repeat.condition != "clean"])]:
    a = frame[["seed1234_eer_pct", "seed2026_eer_pct"]].mean().to_numpy()
    rows.append([name, *a, a.mean(), a.std(ddof=1)])
pd.DataFrame(rows, columns=["group", "seed1234", "seed2026", "mean", "sample_sd"]).to_csv(OUT / "repeat_summary.csv", index=False)
