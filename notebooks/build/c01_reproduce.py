section("reproduce")
md("""
## 0. How to reproduce, and the rules of the repository

**Environment.** Python with the packages pinned in `requirements.txt` (`pip install -r requirements.txt`;
PyTorch from its CPU wheel). Interpreter used for every result: `python`.

**Data.** `data/` is not in git. The professor's workbook goes in `data/`; `python experiments/exp00_prepare_data.py`
turns it into `data/prices.pkl` once. The control datasets are public files in `data/`: FRED Treasury yields,
EIA futures, ECB reference rates, Yahoo prices of the dual-class shares (`exp28_dual_class.py --download`).

**Order.** Run the scripts from the project root, in numerical order. A script that reuses another one imports it by
path (`_load("expNN_...")`); the table below lists these dependencies, read from the code. Every script writes its
CSV/parquet files to `results/`, its figures to `figures/` and its macros to `manuscript/numbers.json` and
`manuscript/numbers.tex`.

**The two rules.**
1. *Every number in the thesis comes from a macro.* A script calls `Numbers().set("premise_spearman", value)`,
   which writes `\\numPremiseSpearman` into `manuscript/numbers.tex`; the text uses the macro, so a re-run updates
   every occurrence. No number is typed by hand.
2. *One experiment = one script = one results file.* A number that is not in a `results/` file produced by a named
   script does not go in the thesis.

Each experiment has its own random stream, `SEED + k` in `config.py` (`SEED` = [[cfg:SEED]]), and is deterministic:
run twice, a script gives identical numbers (for exp33-exp36 the two full runs were compared byte by byte). From exp28 on, the riskier
experiments were **preregistered**: design, measures and predictions written in `results/expNN_preregistration.md`
and committed alone before any computation on the real data.
""")
code('''
# Dependencies between scripts, read from the code: experiments/expNN.py loading another script with _load("...")
rows = []
for f in [*sorted((ROOT / "experiments").glob("exp*.py")), *sorted((ROOT / "experiments").glob("posthoc_*.py")),
          *sorted((ROOT / "experiments").glob("check_*.py"))]:
    src = f.read_text(encoding="utf-8")
    deps = sorted(set(re.findall(r'_load\\("(exp[0-9a-z_]+)"\\)', src)))
    rows.append({"script": f.name, "lines": len(src.splitlines()),
                 "uses (imports by path)": ", ".join(d.split("_")[0] for d in deps) or "-",
                 "self_test": "yes" if "def self_test" in src else "-"})
display(table(pd.DataFrame(rows), {"lines": "{:,}"}))
''')
