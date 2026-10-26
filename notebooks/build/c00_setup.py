section("title")
md("""
# Sparse mean-reverting baskets: the whole work, experiment by experiment

Federico Frezzotti, master's thesis in quantitative finance. Notebook for Prof. Morini.

This notebook goes through every experiment of the thesis, exp01 to exp41, and the two post hoc analyses of 26 October.
For each one it gives the question, the code that matters, the results and a short comment. It reads the outputs that the
experiment scripts have already produced and re-runs nothing. The exceptions are the self-tests (appendix A) and one light
experiment run live (appendix B), which show that the pipeline runs.

**Where the numbers come from.** Tables and figures are read from `results/*.csv`, `results/*.parquet` and
`figures/*.pdf`. Every number in the text is a macro of `manuscript/numbers.json`, the same file the thesis prints
from. A cell near the end checks all of them against that file. Some numbers in the tables (medians, shares, tests)
are recomputed from the CSVs, and those cells show how.

**How to read a section.** Each section has (a) the question and the design; (b) the docstring of the script and the
source of its key functions, taken from the repository as it is; (c) the results table; (d) the figure, where the script
makes one; (e) a comment. The comment says what the result shows and what it does not show, its limits, and the
preregistered predictions where there are any.

**Forecasts in the preregistrations.** From exp38 to exp41 the predictions table has two columns. The first holds my
forecasts, written before the run. The second holds those of Claude, the AI assistant I used to write the code, written
after the pilot or smoke run. The forecasts are recorded to compare with the outcomes and do not enter any rule.
""")

section("readfirst")
md("""
## Read this first

1. **Part I, predicting persistence.** The out-of-sample persistence of equity baskets is not learnable: its split-half
   reliability is [[RelSpxPhiHalfyearWithin]], against [[RelSpxVolHalfyearWithin]] for volatility (exp11). So no surrogate
   (ridge, LightGBM, GCN, GraphSAGE, GAT) beats $\\nu$ or a random support out of sample (exp10, exp24). The criterion $\\nu$
   itself selects noise. The basket it picks has a half-life of [[WfHalfLifeIsBest]] days in sample and [[WfHalfLifeOosBest]]
   out of sample (exp04). The best supports by $\\nu$ have $\\Gamma_0$ blocks [[PremiseCondRatio]] times worse conditioned
   than the median candidate (exp01). Where a structure exists for economic reasons, the same pipeline finds it, but so does
   a one-line rule (exp28).
2. **M4 (exp38).** On the spread the GraphSAGE filter beats the LightGBM filter (S2 holds, Holm p [[SearchStwoSpreadP]]). The
   direction is the same in [[SearchcheckSpreadSageLower]] of the [[csv:exp38b_robustness|part=part1_same_config,obj=spread|#count]]
   configurations of exp38b, though none is significant alone. The GraphSAGE filter also reaches the best known solution with
   fewer exact evaluations than the classical competitor, but not with half as many (S1 fails). In seconds it is slower:
   [[SearchSthreeSpreadSageSeconds]] s against [[SearchSthreeSpreadSageClassical]] s.
3. **Learned pre-selection (exp38b, exp38c, exp40, A2).** It beats the classical search methods on the spread. On the sparse
   minimum-variance portfolio it beats the greedy in [[PosthocAtwoGreedyLearnedAhead]] of
   [[csv:posthoc_2026-10-26_a2|classical=C4|#count]] comparisons. But a correlation rule and the Ledoit-Wolf pre-selection
   tie with it, and simulated annealing on the whole universe beats it given the same time.
4. **Statistical arbitrage (exp33, exp34, A1).** Under the paper's conditions the replication of Guijarro-Ordonez, Pelger and
   Zanotti holds. The CNN+Transformer has a Sharpe ratio of [[ReplCnnPaperSharpe]] against [[ReplOuPaperSharpe]] for OU. The
   paper reports [[ReplPaperCnnSharpe]] and [[ReplPaperOuSharpe]]. With one day of delay, costs and the years after
   [[ReplEnd]], the network cannot be told apart from the 20-day reversal.
5. **exp41.** A network that learns the out-of-sample risk stops in validation, with a volatility of
   [[CovnetValLongonlyNetVol]]% against [[CovnetValLongonlyLwVol]]% for Ledoit-Wolf. My version is simplified: much smaller
   than the paper's network and trained for less time.

**Where to look.** The comparisons you asked for are in [exp18](#exp18) (GNN against LightGBM, M3), [exp24](#exp24) (every
selector on the same layer) and [exp38](#exp38) to [exp38c](#exp38c) (M4). [Part II](#part2) (exp30-exp41) is new since our
last exchange. [Section 5](#evidence) is the summary and [section 6](#questions) lists the open questions.
""")

section("setup")
md("""
## Setup

The cell below defines the helpers used everywhere: reading a CSV, formatting a table, rendering a PDF figure, and
showing the source of a function with `inspect.getsource`.
""")
code('''
# torch first: inside a Jupyter kernel on Windows its DLLs fail to load (fbgemm.dll) once other libraries are in
import torch
import io, os, sys, json, time, inspect, importlib, importlib.util, platform, subprocess, warnings, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
from IPython.display import Code, Image, Markdown, display
import pypdfium2 as pdfium

T0 = time.perf_counter()
# The notebook lives in notebooks/: work from the project root, where config.py is
ROOT = Path.cwd() if (Path.cwd() / "config.py").exists() else Path.cwd().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import config as cfg
from src.diagnostics import sign_test

pd.set_option("display.max_colwidth", 60)
MACROS = json.loads(cfg.NUMBERS_TEX.with_suffix(".json").read_text(encoding="utf-8"))


def macro(name):
    """A macro of manuscript/numbers.json as the notebook prints it."""
    return MACROS[name].replace("{,}", ",").replace(r"\\ensuremath{<}", "<").replace(r"\\_", "_")


def csv(name, **kw):
    return pd.read_csv(cfg.RESULTS / f"{name}.csv", low_memory=False, **kw)


def parquet(name, **kw):
    return pd.read_parquet(cfg.RESULTS / f"{name}.parquet", **kw)


def table(df, fmt=None, index=False, caption=None):
    """Every table goes through here: fixed decimals, a dash for missing values (a single format string applies to the
    numeric columns only)."""
    if isinstance(fmt, str):
        fmt = {c: fmt for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    st = df.style.format(fmt or {}, na_rep="-")
    if caption:
        st = st.set_caption(caption)
    return st if index else st.hide(axis="index")


def pv(p):
    return "-" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def say(text):
    display(Markdown(text))


def show_figure(name, width=760):
    """The thesis figures are PDF only: page 1 rendered to PNG in memory."""
    pdf = pdfium.PdfDocument(str(cfg.FIGURES / f"{name}.pdf"))
    buf = io.BytesIO()
    pdf[0].render(scale=2.5).to_pil().save(buf, format="PNG")
    pdf.close()
    print(f"figures/{name}.pdf")
    display(Image(buf.getvalue(), width=width))


def show_plot(fig, width=760):
    """A figure drawn in this notebook (from a results file), shown as PNG whatever the matplotlib backend."""
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    display(Image(buf.getvalue(), width=width))


_MODS = {}


def module(name):
    """An experiment script (experiments/<name>.py, the post hoc script included) or a src module (src.<name>),
    imported once."""
    if name not in _MODS:
        if (ROOT / "experiments" / f"{name}.py").exists():
            spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod            # registered, so that inspect.getsource finds the file of its classes
            spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(f"src.{name}")
        _MODS[name] = mod
    return _MODS[name]


def show_code(script=None, functions=(), doc=True):
    """The docstring of a script, then the source of the functions that matter: "name" for a function of the
    script, "module.name" for one of src/ (e.g. "selection.nu_weights")."""
    if script and doc:
        print(f"experiments/{script}.py, docstring:\\n")
        print(inspect.getdoc(module(script)))
    for f in functions:
        modname, fname = f.split(".", 1) if "." in f else (script, f)
        obj = getattr(module(modname), fname)
        where = f"experiments/{modname}.py" if (ROOT / "experiments" / f"{modname}.py").exists() else f"src/{modname}.py"
        display(Code(f"# {where}\\n" + inspect.getsource(obj), language="python"))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


# Headings shown corrected (the files are frozen and not changed): exp30's and exp32's read "the authors'"
PREREG_HEADINGS = {"## Predictions (the authors', written before the results)":
                   "## Predictions (the author's, written before the results)"}


def quoted(section):
    """A section of a preregistration as a quotation. The markdown renderer of the HTML export does not render a table
    inside a quotation, so the quotation is interrupted around each table, which is printed as a plain table."""
    out, prev = [], False
    for line in section.split("\\n"):
        tab = line.lstrip().startswith("|")
        if tab != prev and out:
            out.append("")                    # a blank, unquoted line ends the quotation before a table, or the table
        out.append(line if tab else ">" + (" " + line if line else ""))
        prev = tab
    return "\\n".join(out)


def show_prereg(exp, *headings):
    """The commit that added results/<exp>_preregistration.md and the sections of it whose heading starts with
    one of `headings` (e.g. "Predictions"), as written before the results."""
    path = cfg.RESULTS / f"{exp}_preregistration.md"
    commits = git("log", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", "--", str(path.relative_to(ROOT))).splitlines()
    print(f"results/{path.name}: added in commit {commits[-1]}" + (f"; later commits: {len(commits) - 1}" if len(commits) > 1 else ""))
    text = path.read_text(encoding="utf-8")
    for h in headings:
        m = re.search(rf"^## {re.escape(h)}.*?(?=^## |\\Z)", text, flags=re.M | re.S)
        if m:
            sec, note = m.group(0).strip(), ""
            first = sec.split("\\n", 1)[0]
            if first in PREREG_HEADINGS:
                sec = PREREG_HEADINGS[first] + sec[len(first):]
                note = "\\n\\n*In the file this heading reads “the authors’”; it is shown here as in the other preregistrations.*"
            display(Markdown(quoted(sec) + note))


print(f"project root: {ROOT}")
print(f"{len(MACROS):,} macros in manuscript/numbers.json")
''')

md("""
The self-tests (appendix A) and the live re-run of exp26 (appendix B) take several minutes. To keep the whole notebook under a
quarter of an hour, I start them here as separate processes that run while the notebook goes on. The appendices collect their
output. The re-run of exp26 writes into a temporary folder and leaves `results/`, `figures/` and `manuscript/` untouched.
""")
code('''
import tempfile, threading

BG_DIR = Path(tempfile.mkdtemp(prefix="thesis_notebook_"))
BG = {}
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def launch(name, args):
    """Start a process with its output in BG_DIR/<name>.txt; a thread records when it ends."""
    path = BG_DIR / (re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".txt")
    out = open(path, "w", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=ENV)
    rec = BG[name] = dict(proc=proc, start=time.perf_counter(), path=path, seconds=None)

    def finished():
        proc.wait()
        rec["seconds"] = time.perf_counter() - rec["start"]
        out.close()
    threading.Thread(target=finished, daemon=True).start()


# Self-tests of src/ (each a function returning its checks)
SRC_TESTS = {"src/estimation.test_convention": "from src.estimation import test_convention as f",
             "src/backtest.self_test": "from src.backtest import self_test as f",
             "src/rates.self_test": "from src.rates import self_test as f",
             "src/simulate.self_test": "from src.simulate import self_test as f",
             "src/data_io.ecb_fx_self_test": "from src.data_io import ecb_fx_self_test as f"}
for name, imp in SRC_TESTS.items():
    launch(name, [sys.executable, "-W", "ignore", "-c", f"import sys; sys.path.insert(0, '.'); {imp}; print(f())"])
# Self-tests of the scripts that have one; exp34's runs exp33's inside, exp36's runs exp35's inside
for exp in ("exp30_amortisation", "exp32_residual_ltr", "exp34_cost_aware", "exp36_pairs_europe"):
    launch(exp, [sys.executable, "-W", "ignore", f"experiments/{exp}.py", "--self-test"])

# exp26 re-run from the raw ECB file, with config's output paths redirected to a temporary folder
LIVE = BG_DIR / "live_exp26"
LIVE_SRC = """
import sys, time, importlib.util
from pathlib import Path
sys.path.insert(0, '.')
import config as cfg
out = Path(r'OUT_DIR')
cfg.RESULTS, cfg.FIGURES, cfg.NUMBERS_TEX = out / 'results', out / 'figures', out / 'manuscript' / 'numbers.tex'
for p in (cfg.RESULTS, cfg.FIGURES, cfg.NUMBERS_TEX.parent):
    p.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('exp26_fx', 'experiments/exp26_fx.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.main()
""".replace("OUT_DIR", str(LIVE))
launch("live exp26", [sys.executable, "-W", "ignore", "-c", LIVE_SRC])
print(f"{len(BG)} processes started; output in {BG_DIR}")
''')
