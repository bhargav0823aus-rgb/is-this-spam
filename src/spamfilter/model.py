"""Naive Bayes: start from how common spam is, then let every word push the answer one way or the other."""
import math
from collections import Counter


class NaiveBayes:
    def __init__(self, extra=1.0):
        self.extra = extra  # pretend every word was seen this many more times, so nothing is impossible

    def fit(self, messages, labels):
        """messages: lists of clues. labels: True for spam."""
        self.count = {True: Counter(), False: Counter()}
        for words, label in zip(messages, labels):
            self.count[label].update(words)
        self.vocab = set(self.count[True]) | set(self.count[False])
        self.size = {k: sum(c.values()) + self.extra * len(self.vocab) for k, c in self.count.items()}
        spam = sum(labels)
        self.start = math.log(spam / (len(labels) - spam))
        return self

    def push(self, word):
        """How far this word moves the answer. Above 0 points to spam, below 0 points to a normal message.

        It is log( P(word | spam) / P(word | normal) ).
        """
        if word not in self.vocab:
            return 0.0
        return (math.log((self.count[True][word] + self.extra) / self.size[True])
                - math.log((self.count[False][word] + self.extra) / self.size[False]))

    def score(self, words):
        """Add up the pushes. Adding logs is the same as multiplying probabilities, but never runs out of digits."""
        return self.start + sum(self.push(w) for w in words)

    def probability(self, words):
        s = self.score(words)
        return 1 / (1 + math.exp(-s)) if s > -700 else 0.0

    def explain(self, words):
        """Every word with its push, strongest first."""
        return sorted(((w, self.push(w)) for w in words), key=lambda r: -abs(r[1]))
