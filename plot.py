"""Draw convergence.png from `./build/cfr converge > results.csv`. Needs pandas and matplotlib."""
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"sampled": ("Sampled", "#8a94a0"), "vanilla": ("Vanilla CFR", "#1c6dd0"),
          "plus": ("CFR+", "#d9480f"), "discount": ("DCFR", "#0b7a55")}

df = pd.read_csv("results.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
for key, (label, color) in LABELS.items():
    d = df[df.variant == key]
    ax.loglog(d.nodes_visited, d.exploitability, color=color, lw=2)
    ax.annotate(label, (d.nodes_visited.iloc[-1], d.exploitability.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", color=color, va="center", weight="bold")
ax.set(xlabel="Tree nodes visited", ylabel="Exploitability (chips per hand)", title="Leduc poker: work needed to approach equilibrium")
ax.spines[["top", "right"]].set_visible(False)
ax.margins(x=0.02)
ax.set_xlim(right=df.nodes_visited.max() * 4)
fig.tight_layout()
fig.savefig("convergence.png", dpi=150)
