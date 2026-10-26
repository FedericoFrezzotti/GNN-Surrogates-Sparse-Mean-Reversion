r"""Getting numbers and figures out of Python and into the manuscript, once.

Numbers:  Numbers().set("spearman_premise", 0.013) writes
          \newcommand{\numSpearmanPremise}{0,013}
          into manuscript/numbers.tex, and you type \numSpearmanPremise in the
          prose. Re-run the script, recompile, every occurrence updates.

Figures:  save_figure(fig, "premise_scatter") writes figures/premise_scatter.pdf
          and you \includegraphics it. Never screenshot, never copy-paste.
"""
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as cfg

# palette: one accent against a neutral cloud, legible in greyscale print
ACCENT = "#2a78d6"
CLOUD = "#c9c9c4"
INK = "#16181d"
MUTED = "#6c717a"


# One matplotlib style for every figure of the thesis (call it before plotting).
def use_thesis_style():
    """Set the global matplotlib rcParams of the thesis: figure size, serif font, light grid, muted axes."""
    plt.rcParams.update({
        "figure.figsize": (5.4, 3.4),     # fits \textwidth at 11pt, a4, 2.3cm margins
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e4de",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
    })


# figures/<name>.pdf (and .png on request); the figure is closed to free memory.
def save_figure(fig, name, also_png=False):
    """Save `fig` as figures/<name>.pdf (and figures/<name>.png if also_png), close it, return the pdf path."""
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    path = cfg.FIGURES / f"{name}.pdf"
    fig.savefig(path)
    if also_png:
        fig.savefig(cfg.FIGURES / f"{name}.png")
    plt.close(fig)
    return path


# Macro name from a snake_case key: split on non-alphanumerics, capitalise, join.
def _camel(name):
    """CamelCase macro suffix of a key, e.g. "premise_spearman" -> "PremiseSpearman"."""
    return "".join(w.capitalize() for w in re.split(r"[^0-9a-zA-Z]+", name) if w)


# A TeX control word is ASCII letters only: \numFinalVarExp01 would end at "Exp" and print "01..." as text
# (before \begin{document}, where numbers.tex is read). Refuse such a name instead of writing it.
def _letters_only(names):
    """ValueError listing every name in `names` that is not made of ASCII letters only; None otherwise."""
    bad = [k for k in names if not re.fullmatch(r"[A-Za-z]+", k)]
    if bad:
        raise ValueError(f"macro names must be ASCII letters only (TeX cuts them at the first other character): {bad}")


# Text as is; integers (and integral floats >= 1000) with a thousands separator; other numbers
# with `decimals` digits; decimal comma if cfg.DECIMAL_COMMA.
def _fmt(value, decimals):
    """The string the manuscript prints for `value` (str, int or float), by the rules in the comment above."""
    if isinstance(value, str):
        return value
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()
                                  and abs(value) >= 1000):
        # English: a protected comma, 142{,}506, safe in text and in math mode
        return f"{int(value):,}".replace(",", "." if cfg.DECIMAL_COMMA else "{,}")
    s = f"{value:.{decimals}f}"
    return s.replace(".", ",") if cfg.DECIMAL_COMMA else s


class Numbers:
    """Collects values and writes them as LaTeX macros. Values persist across
    runs of different experiments: the store is a json file next to numbers.tex."""

    # The existing store is loaded, so a run adds or updates its own macros only.
    def __init__(self, store=None, tex=None):
        """tex: the generated file (default cfg.NUMBERS_TEX); store: the json store of the formatted values
        (default the same path with suffix .json, i.e. manuscript/numbers.json)."""
        self.tex = tex or cfg.NUMBERS_TEX
        self.store = store or self.tex.with_suffix(".json")
        self.values = {}
        if self.store.exists():
            self.values = json.loads(self.store.read_text())

    # Formatted now, as the manuscript will print it; returns self so that calls can be chained.
    def set(self, name, value, decimals=3):
        """Store `value`, formatted by _fmt with `decimals` digits, under the macro num + _camel(name)
        (snake_case name -> e.g. numPremiseSpearman in numbers.tex). Nothing is written until write()."""
        key = _camel(name)
        _letters_only([key])
        self.values[key] = _fmt(value, decimals)
        return self

    # The stored string of a value, by its snake_case name (None if absent).
    def get(self, name):
        """The formatted string stored for `name`, or None."""
        return self.values.get(_camel(name))

    # Removes macros from the store (e.g. a renamed one); absent names are ignored.
    def drop(self, *names):
        """Remove the macros of the given snake_case names from the store; returns self. Takes effect at write()."""
        for name in names:
            self.values.pop(_camel(name), None)
        return self

    # Rewrites the json store and the whole numbers.tex (macros sorted), other experiments' values included.
    # Every name in the store is checked first, so a bad one never reaches numbers.tex.
    def write(self):
        """Write the json store and numbers.tex (one newcommand per value); returns the path of numbers.tex."""
        _letters_only(self.values)
        self.tex.parent.mkdir(parents=True, exist_ok=True)
        self.store.write_text(json.dumps(self.values, indent=2, ensure_ascii=False))
        lines = ["% generated by the experiment scripts - do not edit by hand", ""]
        for k in sorted(self.values):
            lines.append(f"\\newcommand{{\\num{k}}}{{{self.values[k]}}}")
        self.tex.write_text("\n".join(lines) + "\n")
        return self.tex


# Floor at 0.001: smaller p-values are printed as <0.001, never as 0.000.
def p_value(p):
    """A p-value as the manuscript prints it: three decimals, or "<0.001"
    (wrapped in ensuremath, so the sign is right in text and in math mode)."""
    s = f"{max(p, 0.001):.3f}"
    s = s.replace(".", ",") if cfg.DECIMAL_COMMA else s
    return s if p >= 0.001 else r"\ensuremath{<}" + s
