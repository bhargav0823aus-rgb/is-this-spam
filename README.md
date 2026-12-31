# Is This Spam?

<!-- series -->
*Project 6 of 20 in my NLP from scratch series. Previous: [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word) · next: [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review)*
<!-- /series -->

You can usually spot a spam message from a few words: *claim*, *prize*, a long phone number. **Naive Bayes** does the same thing with counting. Every word pushes the answer a little towards "spam" or towards "normal", and the pushes are added up.

It is one of the oldest methods in the field, it learns in a fraction of a second, and it can explain every decision it makes. This version is written from scratch in plain Python.

![How it works](images/how-it-works.png)

## A worked example

Learn from five tiny messages:

| Message | |
|---|---|
| win cash now | spam |
| cash prize win | spam |
| lunch at noon | normal |
| see you at lunch | normal |
| are you home now | normal |

Is **cash now** spam?

1. **Start with how common spam is.** Two spam against three normal: `log(2 / 3) = -0.41`. A small push towards normal.
2. ***cash*** is 2 of the 6 spam words and 0 of the 11 normal words. We pretend that every one of the 11 different words was seen once more, so that nothing is impossible: `log((3 / 17) / (1 / 22)) = +1.36`
3. ***now*** appears once on each side, but there is less spam text, so it is still a small clue: `+0.26`
4. **Add them up:** `-0.41 + 1.36 + 0.26 = 1.21`. Above zero means spam. As a probability, 77%.

## See it decide

These are real numbers from the trained filter:

![Why it decided](results/why.png)

The word *call* is a spam clue (+1.2) in both messages. In the second one, *sorry*, *I* and *home* easily outweigh it.

## How the code works

### 1. Turn the message into clues

[text.py](src/spamfilter/text.py) keeps the words, and swaps some things for a tag:

```python
clues("WIN £500 now! Call 09061701461")
# ['win', '<capitals>', '<money>', '<number>', 'now', '<shout>', 'call', '<long_number>']
```

Every spam message has a different phone number, so the number itself teaches nothing. *Having* one is the strongest clue of all.

### 2. Measure each word's push

This is the whole model, in [model.py](src/spamfilter/model.py):

```python
def push(self, word):
    return (math.log((self.count[True][word] + self.extra) / self.size[True])
            - math.log((self.count[False][word] + self.extra) / self.size[False]))

def score(self, words):
    return self.start + sum(self.push(w) for w in words)
```

**Why logs?** The textbook formula multiplies probabilities. Multiply a few hundred small numbers and the computer rounds the answer to zero. Adding logs gives the same answer and never runs out of digits.

**Why "naive"?** It treats every word as separate evidence. In real messages, *prize* and *claim* come together, so counting both is a bit like asking the same witness twice.

## Results

Tested on 1,026 text messages that were kept aside: 103 spam and 923 normal.

![Results](results/scores.png)

| Method | Spam caught | Real messages blocked | F1 |
|---|---|---|---|
| Always say "normal" | 0 of 103 | 0 | 0 |
| Block anything with a long number | 85 | 1 | 0.900 |
| **Naive Bayes** | **93** | 5 | **0.925** |
| Naive Bayes, careful setting | 86 | 1 | 0.905 |

- **"Always say normal" is 90% accurate and completely useless.** That is why accuracy is not the number to look at here.
- **One simple rule gets most of the way.** Naive Bayes is better, but its 95% interval (0.888 to 0.961) includes the simple rule's score. On a test this size, I cannot be sure the gap is real.
- **Losing a real message is worse than seeing some spam.** The careful setting only blocks when the score is higher than that of any real message in the validation set. It blocks one real message and lets more spam through.

A test checks that this code gives exactly the same probabilities as scikit-learn.

## Two traps in the data

**Repeats.** The file has 5,574 messages, but 444 are repeats. If one copy is used for training and another for testing, the test is too easy. I removed them all.

**A hidden giveaway.** At first, two of the strongest signs of a *normal* message were `lt` and `gt`. Those are not words. The people who built the data set hid private details by replacing them with `&lt;#&gt;`. It appears in **221 normal messages and in no spam at all**. The filter had learned who edited the message, not what spam looks like. I removed the marks, and the F1 went from 0.930 to 0.925: slightly lower, and more honest.

## Where it goes wrong

- **Spam that sounds like a friend.** *"Sorry I missed your call let's talk when you have the time. I'm on 07090201529"* is spam, and the filter was sure that it was not. Every word except the number is what a friend would say.
- **Friends who talk about money.** A chat comparing prices was blocked, because it had three dollar signs.
- **It is far too sure of itself.** It was more than 99.9% certain about 837 messages, and 4 of those were wrong. If it knew its own limits, there would be fewer than one. This comes from the "naive" assumption: the same evidence is counted more than once.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 16 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # less than 1 MB
python -m spamfilter.evaluate
python -m spamfilter.plots
```

## Limits

- The messages are from around 2006 to 2011, mostly from the UK and Singapore. Spam has changed a lot since then.
- 103 spam messages is a small test. One message more or less moves the result by about half a point.

## Credits

Almeida, Gómez Hidalgo and Yamakami, *Contributions to the Study of SMS Spam Filtering: New Collection and Results* (2011), for the [SMS Spam Collection](https://huggingface.co/datasets/ucirvine/sms_spam)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. **Is This Spam?**: Naive Bayes (you are here)
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
