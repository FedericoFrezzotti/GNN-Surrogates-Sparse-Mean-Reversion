section("title")
md("""
# Sparse mean-reverting baskets: the whole work, experiment by experiment

Federico Frezzotti, master's thesis in quantitative finance. Notebook for Prof. Morini.

This notebook goes through every experiment of the thesis, exp01 to exp41, and the two post hoc analyses of 26 October.
For each one it gives the question, the code that matters, the results and a short comment.

**How to read a section.** Each section has (a) the question and the design; (b) the docstring of the script and the
source of its key functions; (c) the results table; (d) the figure, where the script makes one; (e) a comment. The
comment says what the result shows and what it does not show, and its limits.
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

The cell below defines the helpers used everywhere: reading a table of results, formatting a table, rendering a PDF
figure, and showing the source of a function with `inspect.getsource`.
""")
code('''
# torch first: inside a Jupyter kernel on Windows its DLLs fail to load (fbgemm.dll) once other libraries are in
import torch
import io, os, sys, json, inspect, importlib, importlib.util, warnings, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
from IPython.display import Code, Image, Markdown, display
import pypdfium2 as pdfium

# The notebook lives in notebooks/: work from the project root, where config.py is
ROOT = Path.cwd() if (Path.cwd() / "config.py").exists() else Path.cwd().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "build"))
warnings.filterwarnings("ignore")
import config as cfg
from src.diagnostics import sign_test
# show_code prints a docstring without its notes on how the script is run and checked (notebooks/build/docstrings.py)
from docstrings import described, without_notes

pd.set_option("display.max_colwidth", 60)
MACROS = json.loads(cfg.NUMBERS_TEX.with_suffix(".json").read_text(encoding="utf-8"))


def macro(name):
    """A number of the thesis, by its name, as the notebook prints it."""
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
    """The docstring of a script (through described()), then the source of the functions that matter: "name" for a
    function of the script, "module.name" for one of src/ (e.g. "selection.nu_weights")."""
    if script and doc:
        print(f"experiments/{script}.py, docstring:\\n")
        print(described(inspect.getdoc(module(script))))
    for f in functions:
        modname, fname = f.split(".", 1) if "." in f else (script, f)
        obj = getattr(module(modname), fname)
        where = f"experiments/{modname}.py" if (ROOT / "experiments" / f"{modname}.py").exists() else f"src/{modname}.py"
        display(Code(f"# {where}\\n" + without_notes(inspect.getsource(obj)), language="python"))
''')
