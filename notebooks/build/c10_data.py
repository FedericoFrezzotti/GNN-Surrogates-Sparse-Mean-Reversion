section("exp00")
md("""
## 1. Data (exp00)

**What it is.** The professor's Bloomberg workbook, with daily closing prices in [[DataSheets]] sheets and [[DataDays]] rows
from [[DataStart]] to [[DataEnd]]. The main group is the S&P 500 sheet, with [[DataSeriesTotal]] stocks. The others are the
Euro Stoxx 50 and the Euro Stoxx sector indices (utilities, banks, technology, energy, industrials). The last sheet is a
small test sheet, which I did not use. There are no volumes, market capitalisations or sector codes.

**Rules used in Part I.** I work with log prices. I keep only the series that have a price on every day and no stretch of
[[cfg:STALE_RUN]] or more consecutive zero returns. Such stretches are stale prices, due to data errors or a trading
suspension. [[DataSeriesComplete]] S&P 500 stocks remain. **Part II** (exp32-exp36) works on trading days only. The file
repeats the last price when the exchange is closed, so I drop the [[PairsmlHolidays]] US holidays. exp35 uses all
[[PairsmlSeries]] S&P 500 series, with a rule per cohort. exp36 merges the [[PairseuColumns]] columns of the European
sheets into [[PairseuSeries]] stocks and drops the [[PairseuHolidays]] days on which the European exchanges were closed.

**Limits, declared everywhere.** The stocks are the current members of the indices, so they are survivors. If anything,
this favours mean reversion. Prices are adjusted for splits but not for dividends, so an ex-dividend day shows up as a
small negative return.
""")
code('''
show_code("exp00_prepare_data", ["data_io.load_prices", "data_io.flat_runs"])
''')
code('''
# The sheets as the experiments use them (exp00, exp07)
sheets = [("S&P 500", "DataSeriesTotal", "DataSeriesComplete"), ("Euro Stoxx 50", None, "SectorEurostoxxAssets"),
          ("Euro Stoxx utilities", None, "SectorUtilitiesAssets"), ("Euro Stoxx banks", None, "SectorBanksAssets"),
          ("Euro Stoxx technology", None, "SectorTechnologyAssets"), ("Euro Stoxx energy", None, "SectorEnergyAssets"),
          ("Euro Stoxx industrials", None, "SectorIndustrialsAssets")]
rows = [{"sheet": s, "stocks in the sheet": macro(a) if a else "-", "series used in Part I": macro(b)} for s, a, b in sheets]
say(f"Days in the file: {macro('DataDays')}, from {macro('DataStart')} to {macro('DataEnd')}.")
display(table(pd.DataFrame(rows)))
# The control datasets of chapter 7 (exp14, exp23, exp26, exp28)
ctrl = [{"dataset": "US Treasury constant-maturity yields (FRED)", "series": macro("TsySeries"), "days": macro("TsyDays")},
        {"dataset": "Energy futures, contracts 1-4 (EIA)", "series": macro("EnergySeries"), "days": macro("EnergyDays")},
        {"dataset": "Exchange rates in dollars (ECB reference rates)", "series": macro("FxAssets"), "days": macro("FxDays")},
        {"dataset": "Dual-class shares (Yahoo, adjusted)", "series": 2 * len(cfg.DUAL_PAIRS), "days": "panel calendar"}]
display(table(pd.DataFrame(ctrl), caption="Control datasets"))
''')
points("""
- The file has [[DataDays]] days, from [[DataStart]] to [[DataEnd]].
- Part I uses [[DataSeriesComplete]] of the [[DataSeriesTotal]] S&P 500 series: the complete ones.
- The control datasets: [[TsySeries]] Treasury yields, [[EnergySeries]] energy futures, [[FxAssets]] exchange rates, and the
  dual-class shares.
""")
md("""
**Comment.** I kept the data layer simple on purpose. Part I uses one balanced panel of survivors, so that every support
of a window is defined on the same days. Part II uses trading days only, because there "the next day" must be a trading
day.
""")
