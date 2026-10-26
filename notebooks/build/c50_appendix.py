section("appendixA")
md("""
# Appendix A. The self-tests, run now

Every module with numerical machinery has a self-test, and from exp30 on so does every experiment script (`--self-test`). The
self-tests check the code against known answers. A structure planted in simulated data must be found, and pure noise must give
nothing. An accounting is recomputed independently. For the later experiments there is also a look-ahead check: no decision at day
$t$ may change when the prices after $t$ change, and the check must catch a deliberate one-day leak. The self-tests were started in
the setup (see the cell after it) and are collected here. exp34's self-test runs exp33's inside it. exp36's runs exp35's (whose
look-ahead check is on the US panel) before its own European checks.
""")
code('''
def collect(name):
    """Wait for a background process and return its output."""
    rec = BG[name]
    rec["proc"].wait()
    while rec["seconds"] is None:
        time.sleep(0.1)
    return rec["path"].read_text(encoding="utf-8", errors="replace")


flag = re.compile(r"'([a-z0-9_]+(?:_ok|_seen))': (?:np\\.)?(True|False)")
rows, outputs = [], {}
for name in [n for n in BG if n != "live exp26"]:
    out = collect(name)
    outputs[name] = out
    flags = flag.findall(out)
    if not flags and out.strip() in ("True", "False"):           # test_convention returns a bare boolean
        flags = [("convention_ok", out.strip())]
    failed = sorted({k for k, v in flags if v == "False"})
    rows.append({"self-test": name, "seconds": BG[name]["seconds"], "exit code": BG[name]["proc"].returncode,
                 "checks": len(flags), "passed": sum(v == "True" for _, v in flags), "failed": ", ".join(failed) or "-"})
say(f"All self-tests ran in parallel; the longest took {max(r['seconds'] for r in rows) / 60:.1f} minutes.")
display(table(pd.DataFrame(rows), {"seconds": "{:.0f}"}))
''')
code('''
for name, out in outputs.items():
    print(f"=== {name}\\n{out.strip()}\\n")
''')

section("appendixB")
md("""
# Appendix B. One experiment re-run live: exp26

exp26, the exchange-rate natural experiment, is re-run here from the raw ECB file. It runs in a separate process started in the
setup, with config's output paths pointing to a temporary folder. The experiment is deterministic. Its CSV must therefore be
byte-identical to `results/exp26_fx.csv`, and every macro it writes must equal the one in `manuscript/numbers.json`. The figure it
draws is shown below.
""")
code('''
import filecmp
log = collect("live exp26")
print("\\n".join(log.strip().splitlines()[-12:]))
same_csv = filecmp.cmp(LIVE / "results" / "exp26_fx.csv", cfg.RESULTS / "exp26_fx.csv", shallow=False)
new = json.loads((LIVE / "manuscript" / "numbers.json").read_text(encoding="utf-8"))
different = [k for k in new if MACROS.get(k) != new[k]]
say(f"Re-run in {BG['live exp26']['seconds'] / 60:.1f} minutes. CSV byte-identical to the stored one: **{same_csv}**. "
    f"Macros written: {len(new)}, different from numbers.json: **{len(different)}**{' (' + ', '.join(different[:10]) + ')' if different else ''}.")
pdf = pdfium.PdfDocument(str(LIVE / "figures" / "fx_pegs.pdf"))
buf = io.BytesIO()
pdf[0].render(scale=2.5).to_pil().save(buf, format="PNG")
pdf.close()
display(Image(buf.getvalue(), width=760))
''')

section("appendixC")
md("""
# Appendix C. Every number in the text, checked

Every number written in the text of this notebook was inserted when the notebook was built (`notebooks/build/`). Each comes from
`manuscript/numbers.json` (a macro), from `config.py` (a parameter), from a constant of a script or from a value of a results CSV.
A few are printed with a layout that does not change the value: a thousands separator, a share as a percentage, one element
of a tuple or of a dictionary, a sequence written out in words, or a rounding (`notebooks/build/layouts.py`). Their name then ends with the layout, e.g. `@thousands`. The cell below lists them all as printed and
compares each with its source now, with the same layout. A random sample of the macros is shown, and any mismatch is listed in
full.
""")
code('''
# <<CITED>>
''')
code('''
sys.path.insert(0, str(ROOT / "notebooks" / "build"))
from layouts import layout      # the same layouts build.py printed with


def csv_value(spec):
    """A value of a results CSV, as notebooks/build/build.py reads it: "file|col=value,...|column" (or "#count")."""
    name, filters, col = spec.split("|")
    d = csv(name)
    for f in filter(None, filters.split(",")):
        k, v = f.split("=")
        d = d[d[k].astype(str) == v]
    if col == "#count":
        return str(len(d))
    v = d[col].iloc[0]
    return str(int(v)) if float(v).is_integer() else str(v)


rows = []
for sec, kind, name, shown in CITED:
    base, *mods = name.split("@")
    if kind == "macro":
        now = macro(base)
    elif kind == "config":
        now = str(getattr(cfg, base))
    elif kind == "csv":
        now = csv_value(base)
    else:
        mod, attr = base.split(".", 1)
        now = str(getattr(module(mod), attr))
    now = layout(now, mods)
    rows.append({"section": sec, "source": kind, "name": name, "in the text": shown, "now": now, "match": shown == now})
chk = pd.DataFrame(rows)
say(f"**{len(chk)}** numbers in the text: {(chk.source == 'macro').sum()} macros, {(chk.source == 'config').sum()} config parameters, "
    f"{(chk.source == 'script').sum()} script constants, {(chk.source == 'csv').sum()} values of results CSVs; "
    f"**{int(chk.match.sum())}** match their source, "
    f"**{int((~chk.match).sum())}** do not. Distinct macros cited: {chk[chk.source == 'macro'].name.nunique()}.")
n = 40
display(table(chk[chk.source == "macro"].sample(n, random_state=0).sort_index(), caption=f"A random sample of {n} cited macros"))
if (~chk.match).any():
    display(table(chk[~chk.match], caption="Mismatches"))
assert chk.match.all(), "a number in the text no longer matches its source"
''')

section("appendixD")
md("""
# Appendix D. What each experiment left behind, versions and run time
""")
code('''
rows = []
for f in [*sorted((ROOT / "experiments").glob("exp*.py")), *sorted((ROOT / "experiments").glob("posthoc_*.py")),
          *sorted((ROOT / "experiments").glob("check_*.py"))]:
    exp = f.stem.split("_")[0]
    src = f.read_text(encoding="utf-8")
    # exp41_qis.py is a library of exp41: its results are listed under exp41_covnet.py
    data = [] if f.stem == "exp41_qis" else sorted(p.name for p in cfg.RESULTS.glob(f"{exp}_*") if p.suffix in (".csv", ".parquet"))
    figs = sorted(set(re.findall(r'save_figure\\([^)]*?"([a-z_]+)"', src)))
    rows.append({"experiment": exp, "script": f.name, "results files (csv / parquet)": ", ".join(data) or "-",
                 "figures": ", ".join(f"{g}.pdf" + ("" if (cfg.FIGURES / f"{g}.pdf").exists() else " (missing)") for g in figs) or "-"})
inv = pd.DataFrame(rows)
display(table(inv))
no_csv = inv[(inv["results files (csv / parquet)"] == "-") & (inv.script != "exp41_qis.py")].experiment.tolist()
no_fig = inv[(inv.figures == "-") & (inv.script != "exp41_qis.py")].experiment.tolist()
say(f"**Without a CSV or parquet:** {', '.join(no_csv)}.  \\n**Without a figure:** {', '.join(no_fig)}.")
''')
code('''
from importlib.metadata import version, PackageNotFoundError
pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib", "pyarrow", "lightgbm", "torch",
        "pypdfium2", "jupyter", "nbconvert", "ipykernel"]


def ver(p):
    try:
        return version(p)
    except PackageNotFoundError:
        return "-"


print(f"Python {platform.python_version()} ({platform.system()} {platform.release()})")
print("  ".join(f"{p} {ver(p)}" for p in pkgs))
print(f"commit {git('rev-parse', '--short', 'HEAD')} ({git('log', '-1', '--format=%cd', '--date=iso')}): {git('log', '-1', '--format=%s')}")
# the tree the notebook was built from: clean if nothing but the notebook's own outputs differs from the commit above
# (git() strips the output, so the path is taken after the status code, not at a fixed column)
paths = [l.split(maxsplit=1)[1].strip('"') for l in git("status", "--porcelain").splitlines() if l.strip()]
dirty = [q for q in paths if not q.startswith("notebooks/thesis_notebook.")]
print(f"working tree clean: {'yes' if not dirty else 'no'}" + ("" if not dirty else f" ({len(dirty)} paths: {', '.join(dirty[:5])})"))
print(f"run time of the whole notebook: {(time.perf_counter() - T0) / 60:.1f} minutes")
''')
