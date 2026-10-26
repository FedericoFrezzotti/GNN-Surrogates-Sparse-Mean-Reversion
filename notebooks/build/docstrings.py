"""How the notebook shows a docstring: without the notes on how its script is run, where it saves and how it is checked.

The setup cell imports described() and without_notes() for show_code. Dropped: the paragraphs of a script's stages and
outputs; in a paragraph on the command-line options, the sentences that name an option, a results path or "option";
anywhere, the sentences on the preregistration file, the commits, the checksums, numbers.json and the byte-for-byte
checks (NOTE). Elsewhere the adjective "preregistered" is dropped from the phrase it qualifies (ADJECTIVE). A sentence
ends at ".", "?" or "!" followed by white space; it is cut with the white space before it (at the start of a paragraph,
with the white space after it), so the lines around it keep their wrapping.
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


def described(doc):
    """`doc` without the paragraphs that match RUN_BLOCK and the sentences that match NOTE, or OPTION in a paragraph on
    the options; then without ADJECTIVE."""
    kept = []
    for par in re.split(r"\n[ \t]*\n", doc):
        if RUN_BLOCK.match(par):
            continue
        options = OPTIONS.match(par)
        parts = re.split(r"(?<=[.?!])(\s+)", par)             # sentence, white space, sentence, ...
        out, gap = "", None                                   # gap: the white space before the sentences just cut
        for i in range(0, len(parts), 2):
            ws = parts[i - 1] if i else ""
            if NOTE.search(parts[i]) or (options and OPTION.search(parts[i])):
                gap = ws if gap is None else gap
                continue
            # after a cut, a line break before it is kept, so that a line does not grow by the next one
            out += ((gap if gap is not None and "\n" in gap else ws) if out else "") + parts[i]
            gap = None
        if re.search(r"\w", out):
            kept.append(ADJECTIVE.sub("", out))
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
