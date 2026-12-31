"""Split the messages, choose settings on one part, and measure on another."""
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from .model import NaiveBayes
from .text import clues

DATA = Path(os.environ.get("DATA_DIR", "data"))


def load():
    """Returns unique messages. The file repeats hundreds of them, and a copy in both training and test would be cheating."""
    table = pd.read_parquet(DATA / "sms_spam.parquet")
    seen, rows = set(), []
    for text, label in zip(table["sms"], table["label"]):
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if key not in seen:
            seen.add(key)
            rows.append((text.strip(), bool(label)))
    return rows, len(table)


def split(rows, seed=0):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    a, b = int(len(rows) * 0.6), int(len(rows) * 0.8)
    return rows[:a], rows[a:b], rows[b:]


def measure(truth, guess):
    pairs = Counter(zip(truth, guess))
    tp, fp, fn, tn = (pairs[k] for k in ((True, True), (False, True), (True, False), (False, False)))
    p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": round((tp + tn) / len(truth), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "caught": tp, "missed": fn, "wrongly_blocked": fp, "passed": tn}


def f1_interval(truth, guess, rounds=1000, seed=0):
    rng, n = random.Random(seed), len(truth)
    scores = []
    for _ in range(rounds):
        pick = rng.choices(range(n), k=n)
        scores.append(measure([truth[i] for i in pick], [guess[i] for i in pick])["f1"])
    scores.sort()
    return [scores[int(rounds * 0.025)], scores[int(rounds * 0.975)]]


def main():
    rows, before = load()
    train, val, test = split(rows)
    (xt, yt), (xv, yv), (xs, ys) = (([clues(t) for t, _ in part], [y for _, y in part]) for part in (train, val, test))
    extra = max((0.01, 0.03, 0.1, 0.3, 1.0, 3.0), key=lambda e: _f1(NaiveBayes(e).fit(xt, yt), xv, yv))
    model = NaiveBayes(extra).fit(xt, yt)

    # Losing a real message is worse than seeing some spam. Find the lowest bar that blocks no real message in validation.
    careful = max(model.score(x) for x, y in zip(xv, yv) if not y) + 1e-9
    guesses = {
        "always say normal": [False] * len(ys),
        "block if it has a long number": ["<long_number>" in x for x in xs],
        "Naive Bayes": [model.score(x) > 0 for x in xs],
        "Naive Bayes, careful": [model.score(x) > careful for x in xs]}
    report = {"messages_in_file": before, "unique_messages": len(rows), "train": len(train), "validation": len(val), "test": len(test),
              "spam_in_test": sum(ys), "extra_count": extra, "careful_score_needed": round(careful, 2),
              "test_results": {k: measure(ys, g) for k, g in guesses.items()}}
    report["test_results"]["Naive Bayes"]["f1_95ci"] = f1_interval(ys, guesses["Naive Bayes"])
    # Two shortcuts that would make the test less honest, to see how much they change the score.
    marks = NaiveBayes(extra).fit([clues(t, True) for t, _ in train], yt)
    report["if_hidden_marks_were_used"] = measure(ys, [marks.score(clues(t, True)) > 0 for t, _ in test])
    table = pd.read_parquet(DATA / "sms_spam.parquet")
    a, _, c = split([(t.strip(), bool(y)) for t, y in zip(table["sms"], table["label"])])
    leaky = NaiveBayes(extra).fit([clues(t) for t, _ in a], [y for _, y in a])
    report["if_repeats_were_kept"] = measure([y for _, y in c], [leaky.score(clues(t)) > 0 for t, _ in c])
    report["messages_with_hidden_marks"] = {"spam": sum("&lt;" in t and y for t, y in rows), "normal": sum("&lt;" in t and not y for t, y in rows)}

    often = [w for w in model.vocab if model.count[True][w] + model.count[False][w] >= 15]
    ranked = sorted(often, key=lambda w: (model.push(w), w))  # the word settles ties, so every run gives the same list
    report["strongest_words"] = {"spam": [[w, round(model.push(w), 2)] for w in ranked[::-1][:12]],
                                 "normal": [[w, round(model.push(w), 2)] for w in ranked[:12]]}
    sure = [model.probability(x) for x in xs]
    wrong = [i for i, (y, g) in enumerate(zip(ys, guesses["Naive Bayes"])) if y != g]
    report["very_sure"] = {"answers_above_99.9_percent_sure": sum(p > 0.999 or p < 0.001 for p in sure),
                           "of_those_wrong": sum((sure[i] > 0.999 or sure[i] < 0.001) for i in wrong)}
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    for i in wrong:
        print("SPAM MISSED" if ys[i] else "BLOCKED BY MISTAKE", round(sure[i], 3), "|", test[i][0][:150], "|",
              [(w, round(p, 1)) for w, p in model.explain(xs[i])[:5]])


def _f1(model, x, y):
    return measure(y, [model.score(m) > 0 for m in x])["f1"]


if __name__ == "__main__":
    main()
