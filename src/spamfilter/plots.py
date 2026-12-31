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
TINY = [("win cash now", True), ("cash prize win", True), ("lunch at noon", False), ("see you at lunch", False), ("are you home now", False)]
EXAMPLES = ["Claim your £500 prize! Call 09061 701461", "Sorry, I missed your call. Are you home now?"]


def bags(path):
    """The worked example of the README: five tiny messages, poured into two bags of words."""
    marks, fig = {"cash": ORANGE, "now": GREEN}, plt.figure(figsize=(10.4, 3.5))
    model = NaiveBayes(1).fit([t.split() for t, _ in TINY], [spam for _, spam in TINY])
    for spam, left, title in ((True, 0.02, "All words from spam"), (False, 0.52, "All words from normal messages")):
        ax = fig.add_axes((left, 0.02, 0.46, 0.96))
        ax.set(xlim=(0, 10), ylim=(0, 7.4))
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.05, 2.5), 9.9, 4.1, facecolor="#fdf3ee" if spam else "#eef4fb", edgecolor=ORANGE if spam else BLUE, lw=1.5))
        ax.text(5, 7.0, title, ha="center", va="center", fontsize=12, fontweight="bold", color=ORANGE if spam else BLUE)
        words = [w for t, s in TINY if s == spam for w in t.split()]
        for i, w in enumerate(words):
            x, y = 1.35 + 2.43 * (i % 4), 5.75 - 1.25 * (i // 4)
            ax.text(x, y, w, ha="center", va="center", fontsize=12, color="white" if w in marks else "#333333",
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": marks.get(w, "white"), "edgecolor": marks.get(w, "#cccccc")})
        for row, w in enumerate(marks):
            seen, size = words.count(w), len(words)
            ax.text(0.2, 1.75 - 1.05 * row, w, fontsize=12, fontweight="bold", color=marks[w], va="center")
            ax.text(1.7, 1.75 - 1.05 * row, f"{seen} of {size}, with the pretend sightings {model.count[spam][w] + 1:.0f} of {model.size[spam]:.0f}", fontsize=11.5, va="center")
    fig.savefig(path)


def main():
    bags("images/two-bags.png")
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
