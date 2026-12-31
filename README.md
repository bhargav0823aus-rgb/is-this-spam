# Spam Detection Using Naive Bayes

You can usually spot a spam message from a few words: *claim*, *prize*, a long phone number. **Naive Bayes** does the same thing with counting. Every word pushes the answer a little towards "spam" or towards "normal", and the pushes are added up.

It is one of the oldest methods in the field, it learns in a fraction of a second, and it can explain every decision it makes. This version is written from scratch in plain Python.

![How it works](images/how-it-works.png)

## Where this is used

Email filters made this method famous. In 2002 the programmer Paul Graham described how well simple word counting worked against the spam in his own mailbox, and soon many mail programs had such a filter built in.

The same method sorts support requests into departments, recognises the language of a text, and files news articles by topic. It is still a good first thing to try on any new text problem. It takes minutes to build, and it gives you a score that everything more complicated has to beat.

**The rule behind it** goes back to Thomas Bayes in the 18th century, and it turns a question around. By counting, we can find out how often spam contains the word *prize*. But we want to know the opposite: if a message contains *prize*, how likely is it to be spam? Bayes' rule says that two things matter:

- how much more often the word appears in spam than in normal messages, and
- how common spam is in the first place.

### The words used on this page

| Term | Meaning |
|---|---|
| Clue | one thing that the filter counts: a word, or a tag such as `<money>` |
| Push | how far one clue moves the answer. Above zero points to spam, below zero to a normal message |
| Bar | the total that a message has to reach before it is blocked |
| Validation set | messages kept aside for choosing the settings |
| Test set | other messages kept aside, used once, for the final score |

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

The program does not remember the messages. It pours all their words into two bags and counts:

![Two bags of words](images/two-bags.png)

With these counts, the answer takes four steps:

1. **Start with how common spam is.** Two spam against three normal: `log(2 / 3) = -0.41`. A small push towards normal.
2. ***cash*** is 2 of the 6 spam words and 0 of the 11 normal words. We pretend that every one of the 11 different words was seen once more, so that nothing is impossible: `log((3 / 17) / (1 / 22)) = +1.36`
3. ***now*** appears once on each side, but there is less spam text, so it is still a small clue: `+0.26`
4. **Add them up:** `-0.41 + 1.36 + 0.26 = 1.21`. Above zero means spam. As a probability, 77%.

**Why pretend that every word was seen once more?** *Cash* never appears in the three normal messages. Taken literally, its chance there would be zero. Then a single *cash* would settle the matter, whatever else the message says. The pretend sighting keeps every door open a little.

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

The tags are worth the effort. Here are the pushes that the filter learned for some of them, next to ordinary words:

| Points to spam | Push | Points to a normal message | Push |
|---|---|---|---|
| `<long_number>` | +5.0 | but | −3.3 |
| claim | +3.8 | my | −2.9 |
| `<link>` | +3.6 | | |
| prize | +3.5 | | |
| `<money>` | +3.0 | | |

*But* and *my* are a surprise at first. Friends write whole sentences about themselves, and advertising hardly ever does.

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

### What these numbers mean

The filter blocked 98 messages. 93 of them were spam and 5 were not.

- **Precision** asks: when it blocks something, is it right? 93 of 98, which is 95%.
- **Recall** asks: how much of the spam does it catch? 93 of 103, which is 90%.
- **F1** balances the two and gives 0.925. It is only high if both are high.

### Where to put the bar

A message is blocked if its total is above zero. But zero is only a choice. This is how the totals of the test messages are spread out:

![Totals of normal messages and spam](results/bar.png)

Most messages are far away from the middle, and the difficult ones are close to it. Moving the bar trades one kind of mistake for the other:

| Bar | Spam caught (of 103) | Real messages blocked (of 923) |
|---|---|---|
| −2 | 96 | 22 |
| **0** | **93** | **5** |
| 4 | 88 | 1 |
| 8 | 81 | 0 |

There is no best answer in general. It depends on what is worse: reading some spam, or missing a message from your bank.

## Two traps in the data

**Repeats.** The file has 5,574 messages, but 444 are repeats. If one copy is used for training and another for testing, the test is too easy. I removed them all.

**A hidden giveaway.** At first, two of the strongest signs of a *normal* message were `lt` and `gt`. Those are not words. The people who built the data set hid private details by replacing them with `&lt;#&gt;`. It appears in **221 normal messages and in no spam at all**. The filter had learned who edited the message, not what spam looks like. I removed the marks, and the F1 went from 0.930 to 0.925: slightly lower, and more honest.

## Where it goes wrong

- **Spam that sounds like a friend.** *"Sorry I missed your call let's talk when you have the time. I'm on 07090201529"* is spam, and the filter was sure that it was not. Every word except the number is what a friend would say.
- **Friends who talk about money.** A chat comparing prices was blocked, because it had three dollar signs.
- **It is far too sure of itself.** It was more than 99.9% certain about 837 messages, and 4 of those were wrong. If it knew its own limits, there would be fewer than one. This comes from the "naive" assumption: the same evidence is counted more than once.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 17 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # less than 1 MB
python -m spamfilter.evaluate
python -m spamfilter.plots
```

## Questions you might ask

**What does "learning" mean here?** Only counting. The program goes through the 3,078 training messages once and writes down how often each clue appears on each side. There is nothing to repeat or adjust, and that is why it is so fast.

**Does the order of the words matter?** No. *You won* and *won you* look the same to the filter. For spam this is fine, because the choice of words gives it away. For questions such as "is this review positive?" it is a real weakness.

**How were the settings chosen?** I tried six values for the number of pretend sightings on the validation messages, and 3 worked best. The example above uses 1 because that is easier to follow.

**What would come next?** Spam changes all the time, so a real filter has to keep learning from the messages that people mark. After that I would try pairs of words, because *call now* says more than *call* and *now* alone.

## Limits

- The messages are from around 2006 to 2011, mostly from the UK and Singapore. Spam has changed a lot since then.
- 103 spam messages is a small test. One message more or less moves the result by about half a point.

## Credits

Almeida, Gómez Hidalgo and Yamakami, *Contributions to the Study of SMS Spam Filtering: New Collection and Results* (2011), for the [SMS Spam Collection](https://huggingface.co/datasets/ucirvine/sms_spam)
