# Code map: Spam Detection Using Naive Bayes

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [text.py](../src/spamfilter/text.py) | Turns a raw message into a list of clues the filter can count. | nothing else here |
| [model.py](../src/spamfilter/model.py) | The Naive Bayes filter itself. | nothing else here |
| [evaluate.py](../src/spamfilter/evaluate.py) | Splits the messages, picks the settings, and measures the filter. | [model.py](#modelpy), [text.py](#textpy) |
| [plots.py](../src/spamfilter/plots.py) | Draws the pictures. | [evaluate.py](#evaluatepy), [model.py](#modelpy), [text.py](#textpy) |
| [download.py](../download.py) | Fetches the public data. | nothing else here |

## text.py

Turns a raw message into a list of clues the filter can count.

One long pattern finds everything that could be a clue. Each part of it has a name, such as `money` or `long_number`. If the part called `word` matched, the word itself is kept. If any other part matched, only its name is kept, as a tag.

`HIDDEN` removes the marks that the makers of the data set left behind. You can switch this off with `keep_marks=True`, to see how much the filter would have gained from them.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`clues()`](../src/spamfilter/text.py#L14) | Splits a message into lower-case words and tags such as &lt;long_number&gt;<br>*Takes* `message`, `keep_marks=False` | Every spam message has a different phone number, so the tag lets the filter learn that having one matters | `main` in evaluate.py, `main` in plots.py |

## model.py

The Naive Bayes filter itself.

After `fit`, the model consists of two tables of counts, their sizes, and one starting number. Everything else is worked out from these when it is needed. `push` is the heart of it, and `score`, `probability` and `explain` are three ways to look at the same pushes.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class NaiveBayes`](../src/spamfilter/model.py#L6) | Learns how often each word appears in spam and in normal messages | It is the whole model: a few tables of counts | `bags` in plots.py, `main` in evaluate.py, `main` in plots.py |
| [`.__init__()`](../src/spamfilter/model.py#L7) | Stores how many pretend sightings to add to every word<br>*Takes* `extra=1.0` | Without them, one unseen word would make a message impossible | runs when you create one |
| [`.fit()`](../src/spamfilter/model.py#L10) | Counts the words in both kinds of message and how common spam is<br>*Takes* `messages`, `labels` | This is all the learning there is, and it takes a fraction of a second | `main` in evaluate.py, `bags` in plots.py, `main` in plots.py |
| [`.push()`](../src/spamfilter/model.py#L21) | Works out how far one word moves the answer towards spam or normal<br>*Takes* `word` | It is the heart of the method: the log of how much likelier the word is in spam | `.score()`, `.explain()`, `main` in evaluate.py, `main` in plots.py |
| [`.score()`](../src/spamfilter/model.py#L31) | Adds the starting point and every word's push<br>*Takes* `words` | Adding logs gives the same answer as multiplying chances, without running out of digits | `.probability()`, `_f1` in evaluate.py, `main` in evaluate.py, `main` in plots.py |
| [`.probability()`](../src/spamfilter/model.py#L35) | Squashes the score into a chance between 0 and 1<br>*Takes* `words` | People find 97% easier to read than a score of 3.5 | `main` in evaluate.py |
| [`.explain()`](../src/spamfilter/model.py#L39) | Lists the words with their pushes, strongest first<br>*Takes* `words` | Shows why a message was blocked | `main` in evaluate.py |

## evaluate.py

Splits the messages, picks the settings, and measures the filter.

The messages are cut into three parts: 60% to learn from, 20% to choose the settings, and 20% for the final score. The simple rules are tested on exactly the same messages as the filter, so the comparison is fair.

At the end, it prints every mistake together with the strongest clues. Reading those is how both traps described in the README were found.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/spamfilter/evaluate.py#L18) | Reads the file and removes repeated messages | A copy in both training and test would make the test too easy | `main`, `main` in plots.py |
| [`split()`](../src/spamfilter/evaluate.py#L30) | Shuffles the messages and cuts them into training, validation and test parts<br>*Takes* `rows`, `seed=0` | Settings are chosen on one part and scored on another | `bags` in plots.py, `main`, `main` in plots.py |
| [`measure()`](../src/spamfilter/evaluate.py#L37) | Counts what was caught, missed and wrongly blocked, and works out precision, recall and F1<br>*Takes* `truth`, `guess` | Accuracy alone is misleading when 90% of messages are normal | `_f1`, `f1_interval`, `main` |
| [`f1_interval()`](../src/spamfilter/evaluate.py#L45) | Re-draws the test messages 1,000 times to see how much the F1 could vary<br>*Takes* `truth`, `guess`, `rounds=1000`, `seed=0` | Shows whether a small gap between two methods means anything | `main` |
| [`main()`](../src/spamfilter/evaluate.py#L55) | Runs the whole experiment and saves the results | Produces every number in the README | you, from the command line |
| [`_f1()`](../src/spamfilter/evaluate.py#L99) | Scores a filter on a set of messages<br>*Takes* `model`, `x`, `y` | A short helper for trying out settings | `main` |

## plots.py

Draws the pictures.

It trains the filter once more, because the pictures need the pushes and totals of single messages, and these are not in the results file.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`bags()`](../src/spamfilter/plots.py#L20) | Draws the worked example as two bags of words<br>*Takes* `path` | Shows where the numbers in the example come from | `main` |
| [`main()`](../src/spamfilter/plots.py#L42) | Draws why two messages were judged as they were, compares the methods, and shows how the totals are spread out | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L12) | Downloads each file once, with a size limit | The data is not stored in this repo | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_spamfilter.py](../tests/test_spamfilter.py)**

- Clues
- Marks left by the data collectors are removed
- One push by hand
- Score is the sum of the pushes
- Predictions
- Word probabilities add up to one
- Long messages do not run out of digits
- Matches scikit learn
- Measure
