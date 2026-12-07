"""Chart of the ViT-S result against chance level, from results/vit_s_dada_result.json (fields: res[mode] = [AUROC, AP], n[split] = [frames, positives])."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/vit_s_dada_result.json"))
frames, pos = r["n"]["test"]
prev = pos / frames
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
modes = ["normal", "dark"]
for ax, (k, name, chance) in zip(axes, [(0, "AUROC", 0.5), (1, "average precision", prev)]):
    vals = [r["res"][m][k] for m in modes]
    ax.bar(modes, vals, color=["#1f6fb2", "#d98a2b"], width=0.5)
    ax.axhline(chance, color="#c0392b", ls="--", lw=1.2)
    ax.text(-0.45, chance + 0.012, f"chance {chance:.3f}", color="#c0392b", fontsize=8, ha="left")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_title(name, fontsize=10); ax.grid(axis="y", alpha=0.25)
fig.suptitle(f"ViT-S on DADA-2000 road crashes: {r['seqs']['test']} held-out sequences, {frames} frames, {pos} anomalous", fontsize=10)
fig.text(0.5, 0.01, "This is road-accident video, not in-cabin driver video. 'dark' = test frames x0.15, gamma 2.2, noise.", ha="center", fontsize=7.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig("media/vit_s_vs_chance.png", dpi=140)
