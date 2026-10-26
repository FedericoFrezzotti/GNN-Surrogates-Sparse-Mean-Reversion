"""Builds notebooks/thesis_notebook.ipynb from the content files c*.py of this folder (notebooks/build/).

Run from anywhere: python notebooks/build/build.py; then, in notebooks/,
jupyter nbconvert --to notebook --execute --inplace thesis_notebook.ipynb and jupyter nbconvert --to html thesis_notebook.ipynb.
NB_OUT=<path> writes the notebook elsewhere (a trial build).

Markdown text may cite numbers only through placeholders: [[MacroName]] (a macro of manuscript/numbers.json),
[[cfg:NAME]] (a parameter of config.py), [[mod:script.NAME]] (a constant of an experiment script) or
[[csv:file|filters|column]] (a value of a results CSV), with optional layouts (render). They are replaced here by the
value as the notebook prints it, and every citation is recorded; the notebook re-checks all of them against their
sources when it runs (appendix C).
"""
import json, os, re, sys, subprocess, textwrap
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[2]          # notebooks/build/build.py -> the project root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg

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
    The notebook's appendix C reads it again with the same rule."""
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


def layout(val, mods):
    """The layout of a cited value in the text, never its content: "first" (first element of a tuple), "thousands"
    (a thousands separator), "pct" (a share as a percentage), "r1"-"r3" (rounded to 1-3 decimals). The notebook's
    appendix C applies the same."""
    import ast
    for m in mods:
        if m == "first":
            val = str(ast.literal_eval(val)[0])
        elif m == "thousands":
            val = f"{int(float(val.replace(',', ''))):,}"
        elif m == "pct":
            val = f"{100 * float(val):g}"
        elif m in ("r1", "r2", "r3"):
            val = f"{float(val):.{m[1]}f}"
        else:
            raise ValueError(f"unknown layout {m}")
    return val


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
    CELLS.append(new_markdown_cell(text))


def code(src):
    src = textwrap.dedent(src).strip()
    if "[[" in src and "]]" in src and re.search(r"\[\[[A-Za-z0-9_:.|,=#@-]+\]\]", src):
        raise ValueError(f"placeholder inside a code cell in section {SECTION[0]}")
    CELLS.append(new_code_cell(src))


def section(name):
    SECTION[0] = name


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def prereg(exp):
    """Commit that added results/<exp>_preregistration.md (short hash), or ''."""
    out = git("log", "--diff-filter=A", "--format=%h", "--", f"results/{exp}_preregistration.md")
    return out.splitlines()[-1] if out else ""


NS = dict(md=md, code=code, section=section, git=git, prereg=prereg, cfg=cfg, MACROS=MACROS, shown=shown)
for f in sorted(HERE.glob("c*.py")):
    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), NS)

# The check of every cited number, as the second-to-last code cell before the appendix (content file decides where:
# it calls NS["spot_check"]() via the marker cell "<<SPOT_CHECK>>")
cited_src = "CITED = [\n" + "".join(f"    {c!r},\n" for c in CITED) + "]"
for i, c in enumerate(CELLS):
    if c.cell_type == "code" and c.source.startswith("# <<CITED>>"):
        CELLS[i] = new_code_cell(c.source.replace("# <<CITED>>", cited_src, 1))

nb = new_notebook(cells=CELLS, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(os.environ["NB_OUT"]) if os.environ.get("NB_OUT") else ROOT / "notebooks" / "thesis_notebook.ipynb"
nbformat.write(nb, str(out))
print(f"{len(CELLS)} cells, {len(CITED)} numbers cited ({sum(1 for c in CITED if c[1] == 'macro')} macros) -> {out}")
