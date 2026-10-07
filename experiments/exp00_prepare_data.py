"""Build data/prices.pkl from the professor's workbook. Run once.

Put bloomberg_prices.xlsx in data/ first.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as cfg
from src.data_io import xlsx_to_pickle, load_prices

if __name__ == "__main__":
    panel = xlsx_to_pickle()
    print(f"sheets: {list(panel)}")
    for name, df in panel.items():
        print(f"  {name:<12} {df.shape[0]:>5} rows  {df.shape[1]:>4} cols  "
              f"{df.dropna(axis=1).shape[1]:>4} complete")
    px = load_prices()
    print(f"\n{cfg.UNIVERSE}: {px.shape[1]} complete series, "
          f"{px.index[0].date()} to {px.index[-1].date()}")
