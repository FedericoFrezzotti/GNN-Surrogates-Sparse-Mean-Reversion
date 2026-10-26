"""Build data/prices.pkl from the professor's workbook. Run once.

Put bloomberg_prices.xlsx in data/ first.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as cfg
from src.data_io import xlsx_to_pickle, load_prices

if __name__ == "__main__":
    # Cache every sheet of the workbook as a pickle; report raw vs gap-free columns
    panel = xlsx_to_pickle()
    print(f"sheets: {list(panel)}")
    for name, df in panel.items():
        print(f"  {name:<12} {df.shape[0]:>5} rows  {df.shape[1]:>4} cols  "
              f"{df.dropna(axis=1).shape[1]:>4} complete")
    # Reload the working universe as the experiments see it (complete, non-stale series)
    px = load_prices()
    raw = panel[cfg.UNIVERSE]
    print(f"\n{cfg.UNIVERSE}: {px.shape[1]} complete series, "
          f"{px.index[0].date()} to {px.index[-1].date()}")

    # LaTeX macros that describe the data set in the manuscript
    # (totals from the raw sheet; the complete count and the dates from the cleaned panel, which has
    # the same rows: load_prices drops columns only)
    from src.reporting import Numbers
    (Numbers()
     .set("data_series_total", raw.shape[1], 0)
     .set("data_series_complete", px.shape[1], 0)
     .set("data_days", raw.shape[0], 0)
     .set("data_start", str(px.index[0].date()))
     .set("data_end", str(px.index[-1].date()))
     .set("data_sheets", len(panel), 0)
     .write())
