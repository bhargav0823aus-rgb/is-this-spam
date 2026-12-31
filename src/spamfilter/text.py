"""Turn a message into a list of clues."""
import html
import re

CLUE = re.compile(r"(?P<link>https?://\S+|www\.\S+)|(?P<long_number>\+?\d[\d ]{4,}\d|\d{5,})|(?P<money>[£$€])|(?P<number>\d+)"
                  r"|(?P<word>[^\W\d_]+(?:'[^\W\d_]+)?)|(?P<shout>!)")


# The people who made this data set hid private details as &lt;#&gt; or &lt;TIME&gt;, almost only in normal messages.
# Those marks say who edited the message, not whether it is spam, so they must not be used as a clue.
HIDDEN = re.compile(r"&lt;.*?&gt;")


def clues(message, keep_marks=False):
    """Words in lower case, plus tags such as <long_number> that stand for a whole group of things.

    Every spam message has a different phone number. The tag lets the filter learn that having one matters.
    """
    out = []
    message = message if keep_marks else html.unescape(HIDDEN.sub(" ", message))
    for m in CLUE.finditer(message):
        if m.lastgroup == "word":
            out.append(m[0].lower())
            if len(m[0]) > 2 and m[0].isupper():
                out.append("<capitals>")
        else:
            out.append(f"<{m.lastgroup}>")
    return out
