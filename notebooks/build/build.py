"""Builds notebooks/thesis_notebook.ipynb from the content files c*.py of this folder (notebooks/build/).

Run from anywhere: python notebooks/build/build.py; then, in notebooks/,
jupyter nbconvert --to notebook --execute --inplace thesis_notebook.ipynb and jupyter nbconvert --to html thesis_notebook.ipynb.
NB_OUT=<path> writes the notebook elsewhere (a trial build).

Markdown text may cite numbers only through placeholders: [[MacroName]] (a macro of manuscript/numbers.json),
[[cfg:NAME]] (a parameter of config.py), [[mod:script.NAME]] (a constant of an experiment script) or
[[csv:file|filters|column]] (a value of a results CSV), with optional layouts (layouts.py). They are replaced here by the
value as the notebook prints it, and every citation is recorded. Before the notebook is written, numbers_check.py reads
every cited value again from its source, in its own process, and the build stops if one differs.

points() writes the short points under a table or figure of results: a markdown cell like md(), in which a digit outside
the placeholders stops the build unless it is part of a name (exp38, S2, variant 7, S&P 500, $\\Gamma_0$). Every cell
carries its section in metadata.section, which timings.py uses to sum the times of the executed notebook per section.
"""
import json, os, re, sys, subprocess, textwrap
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[2]          # notebooks/build/build.py -> the project root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import config as cfg
from layouts import layout          # the layouts of a cited value, shared with numbers_check.py

MACROS = json.loads((ROOT / "manuscript" / "numbers.json").read_text(encoding="utf-8"))
CELLS, CITED, SECTION = [], [], ["setup"]


def shown(value):
    """A macro as the notebook prints it: thousands separators and LaTeX wrappers removed."""
    return value.replace("{,}", ",").replace(r"\ensuremath{<}", "<").replace(r"\_", "_")


_SCRIPTS = {}


def script_const(dotted):
    """A module constant of an experiment script, e.g. exp01_premise.N_TOP (the script imported once)."""
    import importlib.util
    name, attr = dotted.split(".", 1)
    if name not in _SCRIPTS:
        spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SCRIPTS[name] = mod
    return getattr(_SCRIPTS[name], attr)


def csv_value(spec):
    """A value of a results CSV, "file|col=value,col=value|column": the one row matching the filters (string
    comparison), or "#count" for the number of matching rows. Integral values are printed without decimals.
    numbers_check.py reads it again with the same rule."""
    import pandas as pd
    name, filters, col = spec.split("|")
    d = pd.read_csv(ROOT / "results" / f"{name}.csv", low_memory=False)
    for f in filter(None, filters.split(",")):
        k, v = f.split("=")
        d = d[d[k].astype(str) == v]
    if col == "#count":
        return str(len(d))
    assert len(d) == 1, f"{spec}: {len(d)} rows"
    v = d[col].iloc[0]
    return str(int(v)) if float(v).is_integer() else str(v)


def render(text):
    """Placeholders: [[Macro]], [[cfg:NAME]], [[mod:script.NAME]], [[csv:file|filters|column]], each optionally followed
    by layouts, e.g. [[Macro@thousands]] or [[mod:exp41_covnet.STOP_GAIN@pct]]."""
    def sub(m):
        key = m.group(1)
        base, *mods = key.split("@")
        if base.startswith("mod:"):
            kind, name, val = "script", base[4:], str(script_const(base[4:]))
        elif base.startswith("cfg:"):
            kind, name, val = "config", base[4:], str(getattr(cfg, base[4:]))
        elif base.startswith("csv:"):
            kind, name, val = "csv", base[4:], csv_value(base[4:])
        else:
            if base not in MACROS:
                raise KeyError(f"unknown macro {base} in section {SECTION[0]}")
            kind, name, val = "macro", base, shown(MACROS[base])
        val = layout(val, mods)
        CITED.append((SECTION[0], kind, "@".join([name, *mods]), val))
        return val
    return re.sub(r"\[\[([A-Za-z0-9_:.|,=#@-]+)\]\]", sub, text)


def md(text):
    text = render(textwrap.dedent(text).strip())
    # a p-value printed as "<0.001": "p = <0.001" -> "p < 0.001", "p <0.001" -> "p < 0.001" (layout only, values unchanged)
    text = re.sub(r"=\s*<(?=\d)", "< ", text)
    text = re.sub(r"(?<=\s)<(?=\d)", "< ", text)
    CELLS.append(new_markdown_cell(text, metadata={"section": SECTION[0]}))


# Digits that a points() cell may hold outside the placeholders: parts of names, not numbers
NAME_DIGITS = re.compile(r"\bexp\d+[a-z]?\b|\b[A-Z]\d[a-z]?\b|(?i:\bvariants? \d+\b)|S&P 500|Euro Stoxx 50|_0\b|\^2\b")


def points(text):
    """Short points under a table or figure of results: md(), after checking that every number is a placeholder."""
    bare = NAME_DIGITS.sub(" ", re.sub(r"\[\[[A-Za-z0-9_:.|,=#@-]+\]\]", " ", text))
    typed = re.findall(r"\S*\d\S*", bare)
    if typed:
        raise ValueError(f"number written by hand in the points of section {SECTION[0]}: {typed}")
    md(text)


def code(src):
    src = textwrap.dedent(src).strip()
    if "[[" in src and "]]" in src and re.search(r"\[\[[A-Za-z0-9_:.|,=#@-]+\]\]", src):
        raise ValueError(f"placeholder inside a code cell in section {SECTION[0]}")
    CELLS.append(new_code_cell(src, metadata={"section": SECTION[0]}))


def section(name):
    SECTION[0] = name


NS = dict(md=md, points=points, code=code, section=section, cfg=cfg, MACROS=MACROS, shown=shown)
for f in sorted(HERE.glob("c[0-9]*.py")):
    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), NS)

# Every cited number read again from its source in a separate process; the notebook is written only if all match
check = subprocess.run([sys.executable, str(HERE / "numbers_check.py")], input=json.dumps(CITED), capture_output=True,
                       text=True, encoding="utf-8", cwd=ROOT)
print(check.stdout.rstrip())
if check.returncode != 0:
    sys.exit(f"build stopped: a cited number does not match its source\n{check.stderr.rstrip()}")

nb = new_notebook(cells=CELLS, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(os.environ["NB_OUT"]) if os.environ.get("NB_OUT") else ROOT / "notebooks" / "thesis_notebook.ipynb"
nbformat.write(nb, str(out))
print(f"{len(CELLS)} cells, {len(CITED)} numbers cited ({sum(1 for c in CITED if c[1] == 'macro')} macros) -> {out}")
