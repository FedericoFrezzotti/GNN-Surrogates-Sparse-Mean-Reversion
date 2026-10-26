"""Checks every number cited in the notebook's text against its source; build.py runs it before writing the notebook.

The citations come on stdin as JSON, as build.py recorded them: [section, kind, name with its layouts, value printed].
Each value is read again here, in a process of its own: a macro from manuscript/numbers.json, a parameter from config.py,
a constant from its experiment script, a value from its results CSV. The same layouts are applied (layouts.py) and the
result is compared with the value printed. A summary goes to stdout and every mismatch to stderr; the exit status is 1 if
any value differs.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from layouts import layout

MACROS = json.loads((ROOT / "manuscript" / "numbers.json").read_text(encoding="utf-8"))
_SCRIPTS = {}


def macro(name):
    """A macro as the notebook prints it: thousands separators and LaTeX wrappers removed."""
    return MACROS[name].replace("{,}", ",").replace(r"\ensuremath{<}", "<").replace(r"\_", "_")


def script_const(dotted):
    """A module constant of an experiment script (the script imported once)."""
    name, attr = dotted.split(".", 1)
    if name not in _SCRIPTS:
        spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SCRIPTS[name] = mod
    return getattr(_SCRIPTS[name], attr)


def csv_value(spec):
    """A value of a results CSV, "file|col=value,...|column" (or "#count"), with build.py's rule."""
    name, filters, col = spec.split("|")
    d = pd.read_csv(ROOT / "results" / f"{name}.csv", low_memory=False)
    for f in filter(None, filters.split(",")):
        k, v = f.split("=")
        d = d[d[k].astype(str) == v]
    if col == "#count":
        return str(len(d))
    v = d[col].iloc[0]
    return str(int(v)) if float(v).is_integer() else str(v)


def source(kind, base):
    if kind == "macro":
        return macro(base)
    if kind == "config":
        return str(getattr(cfg, base))
    if kind == "csv":
        return csv_value(base)
    return str(script_const(base))


cited = json.loads(sys.stdin.read())
counts, wrong = {}, []
for sec, kind, name, printed in cited:
    base, *mods = name.split("@")
    now = layout(source(kind, base), mods)
    counts[kind] = counts.get(kind, 0) + 1
    if now != printed:
        wrong.append(f"{sec}: {kind} {name}: printed {printed}, source {now}")
print(f"numbers cited: {len(cited)} ({counts.get('macro', 0)} macros, {counts.get('config', 0)} config parameters, "
      f"{counts.get('script', 0)} script constants, {counts.get('csv', 0)} values of results CSVs); "
      f"match their source: {len(cited) - len(wrong)}; do not: {len(wrong)}")
if wrong:
    print("\n".join(wrong), file=sys.stderr)
    sys.exit(1)
