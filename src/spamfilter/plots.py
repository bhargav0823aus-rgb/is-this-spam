"""Show why the filter decided what it did, and how it compares with simpler rules."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .evaluate import load, split  # noqa: E402
from .model import NaiveBayes  # noqa: E402
from .text import clues  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
EXAMPLES = ["Claim your £500 prize! Call 09061 701461", "Sorry, I missed your call. Are you home now?"]


def main():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    train, _, test = split(load()[0])
    model = NaiveBayes(m["extra_count"]).fit([clues(t) for t, _ in train], [y for _, y in train])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, text in zip(axes, EXAMPLES):
        rows = [("start: spam is rare", model.start)] + [(w, model.push(w)) for w in clues(text)]
        rows.append(("total", model.score(clues(text))))
        rows = rows[::-1]
        bars = ax.barh(range(len(rows)), [v for _, v in rows], color=[ORANGE if v > 0 else BLUE for _, v in rows], height=0.7)
        ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=9)
        ax.set_yticks(range(len(rows)), [w for w, _ in rows])
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.axvline(0, color="#444", lw=1)
        ax.axhline(0.5, color="#999", lw=0.8, ls=":")
        ax.margins(x=0.18)
        ax.set_title(f"“{text}”", fontsize=10)
        ax.set_xlabel("← normal          spam →")
    fig.tight_layout()
    fig.savefig("results/why.png")

    rows = list(m["test_results"].items())[1:][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    total, left = m["spam_in_test"], [0] * len(rows)
    for key, colour, name in (("caught", GREEN, "spam caught"), ("missed", "#d9d9d9", "spam missed"), ("wrongly_blocked", ORANGE, "real messages blocked by mistake")):
        values = [v[key] for _, v in rows]
        bars = ax.barh([k for k, _ in rows], values, left=left, color=colour, label=name, height=0.6)
        if key == "wrongly_blocked":
            ax.bar_label(bars, padding=4, color=ORANGE, fontsize=9)
        else:
            ax.bar_label(bars, label_type="center", color="white" if key == "caught" else "black", fontsize=9)
        left = [a + b for a, b in zip(left, values)]
    ax.set(xlabel=f"Messages ({total} spam and {m['test'] - total} normal in the test)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.4, 1.2), fontsize=9)
    fig.tight_layout()
    fig.savefig("results/scores.png")

    fig, ax = plt.subplots(figsize=(8.5, 3))
    edges = range(-60, 52, 2)  # totals further out are counted at the edge
    for spam, colour, name in ((False, BLUE, "normal"), (True, ORANGE, "spam")):
        ax.hist([min(max(model.score(clues(t)), -60), 49) for t, y in test if y == spam], edges, color=colour, alpha=0.75, label=name)
    ax.axvline(0, color="#222", lw=1.5)
    ax.text(0.8, ax.get_ylim()[1] * 0.93, "the bar", fontsize=9.5)
    ax.set(xlabel="Total of all pushes", ylabel="Messages", title="Totals of the 1,026 test messages")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/bar.png")


if __name__ == "__main__":
    main()
