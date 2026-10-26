"""The layouts of a value cited in the notebook's text: how it is printed, never what it is.

One definition for the two places that need it: build.py, which prints the value into the text, and numbers_check.py,
which reads it again from its source and compares. A cited name ends with its layouts, applied left to right,
e.g. [[cfg:SIMSUR_LEVELS@item:1@thousands]].

    first        the first element of a tuple or list
    item:K       element K of a tuple or list, or the value of key K of a dict
    thousands    an integer with a thousands separator
    neg          the value with its sign changed (the digits as they are)
    pct          a share as a percentage (x 100)
    r1, r2, r3   rounded to 1, 2 or 3 decimals
    list         a sequence in words: "a, b and c"; integers with thousands separators; a pair of dates "from X to Y";
                 pairs of numbers inside it as "a-b"
"""
import ast
import re

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _number(v):
    """A number as the text prints it: integral values without decimals and with a thousands separator."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return f"{int(v):,}"
    return f"{v:g}"


def _element(v):
    """One element of a sequence in words: a pair of numbers as "a-b", a string as it is, a number by _number."""
    if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
        return f"{_number(v[0])}-{_number(v[1])}"
    return v if isinstance(v, str) else _number(v)


def as_words(seq):
    """A tuple or list in words (the 'list' layout)."""
    seq = list(seq)
    if len(seq) == 2 and all(isinstance(x, str) and DATE.fullmatch(x) for x in seq):
        return f"from {seq[0]} to {seq[1]}"
    parts = [_element(x) for x in seq]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def layout(val, mods):
    """Apply the layouts `mods` (left to right) to `val`, the value as str() prints it."""
    for m in mods:
        if m == "first":
            val = str(ast.literal_eval(val)[0])
        elif m.startswith("item:"):
            obj, key = ast.literal_eval(val), m[5:]
            item = obj[key] if isinstance(obj, dict) else obj[int(key)]
            val = item if isinstance(item, str) else str(item)
        elif m == "thousands":
            val = f"{int(float(val.replace(',', ''))):,}"
        elif m == "neg":
            float(val)                                      # a number, or this raises
            val = val[1:] if val.startswith("-") else "-" + val.lstrip("+")
        elif m == "pct":
            val = f"{100 * float(val):g}"
        elif m in ("r1", "r2", "r3"):
            val = f"{float(val):.{m[1]}f}"
        elif m == "list":
            val = as_words(ast.literal_eval(val))
        else:
            raise ValueError(f"unknown layout {m}")
    return val
