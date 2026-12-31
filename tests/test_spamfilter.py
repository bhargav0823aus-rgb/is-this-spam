import math

import pytest

from spamfilter.evaluate import measure
from spamfilter.model import NaiveBayes
from spamfilter.text import clues

TRAIN = [("win cash now", True), ("cash prize win", True), ("lunch at noon", False), ("see you at lunch", False), ("are you home now", False)]


@pytest.fixture
def model():
    return NaiveBayes().fit([t.split() for t, _ in TRAIN], [y for _, y in TRAIN])


def test_clues():
    assert clues("WIN £500 now! Call 09061701461") == ["win", "<capitals>", "<money>", "<number>", "now", "<shout>", "call", "<long_number>"]
    assert clues("Don't go to www.example.com") == ["don't", "go", "to", "<link>"]
    assert clues("") == []


def test_marks_left_by_the_data_collectors_are_removed():
    assert clues("Call me at &lt;TIME&gt; or on &lt;#&gt; ok &amp; bye") == ["call", "me", "at", "or", "on", "ok", "bye"]


def test_one_push_by_hand(model):
    # 11 different words. "cash" is 2 of the 6 spam words, and 0 of the 11 normal words.
    assert len(model.vocab) == 11
    assert model.push("cash") == pytest.approx(math.log((3 / 17) / (1 / 22)))
    assert model.start == pytest.approx(math.log(2 / 3))


def test_score_is_the_sum_of_the_pushes(model):
    words = ["win", "lunch", "zebra"]
    assert model.score(words) == pytest.approx(model.start + sum(p for _, p in model.explain(words)))
    assert model.push("zebra") == 0


def test_predictions(model):
    assert model.probability(["win", "cash"]) > 0.9 and model.probability(["lunch", "at", "home"]) < 0.1


def test_word_probabilities_add_up_to_one(model):
    for label in (True, False):
        assert sum((model.count[label][w] + 1) / model.size[label] for w in model.vocab) == pytest.approx(1)


def test_long_messages_do_not_run_out_of_digits(model):
    assert model.probability(["win"] * 5000) == 1 and model.probability(["lunch"] * 5000) == 0
    assert (2 / 17) ** 5000 == 0  # multiplying the probabilities directly gives zero


def test_matches_scikit_learn():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    texts, labels = [t for t, _ in TRAIN], [y for _, y in TRAIN]
    counter = CountVectorizer(analyzer=str.split)
    other = MultinomialNB(alpha=0.5).fit(counter.fit_transform(texts), labels)
    mine = NaiveBayes(0.5).fit([t.split() for t in texts], labels)
    for t in ["win lunch now", "you win a prize", "home at noon", "unknown words only"]:
        assert mine.probability(t.split()) == pytest.approx(other.predict_proba(counter.transform([t]))[0, 1])


def test_measure():
    m = measure([True, True, False, False], [True, False, True, False])
    assert (m["precision"], m["recall"], m["caught"], m["wrongly_blocked"]) == (0.5, 0.5, 1, 1)
