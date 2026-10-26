"""How the notebook shows a docstring: without the notes on how its script is run, where it saves and how it is checked.

The setup cell imports described() and without_notes() for show_code. Dropped: the paragraphs of a script's stages and
outputs; in a paragraph on the command-line options, the sentences that name an option, a results path or "option";
anywhere, the sentences on the preregistration file, the commits, the checksums, numbers.json and the byte-for-byte
checks (NOTE). Elsewhere the adjective "preregistered" is dropped from the phrase it qualifies (ADJECTIVE). A sentence
ends at ".", "?" or "!" followed by white space. A paragraph that loses a sentence is joined and wrapped again at its
original width (the length of its longest line), if all its lines have the same indentation; a list, with hanging lines,
keeps its lines as they are.
"""
import ast
import re
import textwrap

NOTE = re.compile(r"preregistered in|Plan in results/|committed alone|\bcommit [0-9a-f]{7}|\bmd5\b|numbers\.json"
                  r"|byte for byte|against (?:that|its preregistered) table", re.I)
ADJECTIVE = re.compile(r"\bnot preregistered,?\s*|\bpreregistered\s+", re.I)
RUN_BLOCK = re.compile(r"\s*(?:Stages\b|Outputs:)")
OPTIONS = re.compile(r"\s*(?:--|\w+: --)")                    # a paragraph on the command-line options
OPTION = re.compile(r"(?<![\w-])--[a-z]|results/|\boption\b")


def rewrapped(text, width):
    """`text` joined and wrapped again at `width`, if all its lines have the same indentation; otherwise as it is.
    "S&P 500" and an equation "a = b" are not broken across two lines."""
    lines = [l for l in text.splitlines() if l.strip()]
    indents = {len(l) - len(l.lstrip()) for l in lines}
    if len(indents) != 1:
        return text
    pad = " " * indents.pop()
    joined = re.sub(r"S&P 500| = ", lambda m: m.group(0).replace(" ", "\0"), " ".join(l.strip() for l in lines))
    return textwrap.fill(joined, width=width, initial_indent=pad, subsequent_indent=pad, break_long_words=False,
                         break_on_hyphens=False).replace("\0", " ")


def described(doc):
    """`doc` without the paragraphs that match RUN_BLOCK and the sentences that match NOTE, or OPTION in a paragraph on
    the options; then without ADJECTIVE. A paragraph that lost a sentence goes through rewrapped()."""
    kept = []
    for par in re.split(r"\n[ \t]*\n", doc):
        if RUN_BLOCK.match(par):
            continue
        options = OPTIONS.match(par)
        parts = re.split(r"(?<=[.?!])(\s+)", par)             # sentence, white space, sentence, ...
        out, gap, cut = "", None, False                       # gap: the white space before the sentences just cut
        for i in range(0, len(parts), 2):
            ws = parts[i - 1] if i else ""
            if NOTE.search(parts[i]) or (options and OPTION.search(parts[i])):
                gap, cut = (ws if gap is None else gap), True
                continue
            # after a cut, a line break before it is kept (for a list, which rewrapped() leaves as it is)
            out += ((gap if gap is not None and "\n" in gap else ws) if out else "") + parts[i]
            gap = None
        if re.search(r"\w", out):
            out = ADJECTIVE.sub("", out)
            kept.append(rewrapped(out, max(len(l) for l in par.splitlines())) if cut else out)
    return "\n\n".join(kept)


def without_notes(src):
    """The source of a function or class, its docstring passed through described() if it has a note."""
    node = ast.parse(textwrap.dedent(src)).body[0]
    first = node.body[0] if getattr(node, "body", None) else None
    if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)):
        return src
    lines = src.splitlines(keepends=True)
    m = re.fullmatch(r'(\s*[rRuU]?""")(.*?)("""\s*)', "".join(lines[first.lineno - 1:first.end_lineno]), re.S)
    if not m or not (NOTE.search(m.group(2)) or ADJECTIVE.search(m.group(2))):
        return src
    return ("".join(lines[:first.lineno - 1]) + m.group(1) + described(m.group(2)).lstrip() + m.group(3)
            + "".join(lines[first.end_lineno:]))
