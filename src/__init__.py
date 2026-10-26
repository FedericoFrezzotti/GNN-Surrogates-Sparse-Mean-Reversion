"""Reusable modules of the thesis: sparse mean-reverting baskets, from the data to the trading layer.

    data_io        loading the panels: S&P 500 and sector equities, Treasury yields, ECB exchange rates, energy
                   futures, dual-class pairs
    estimation     VAR(1) by OLS and Gamma_0, with the transpose convention checked
    selection      minimum-nu weights on a support and the exhaustive search over the supports
    simulate       simulated panels with a known answer (random walks, planted baskets)
    diagnostics    how a basket behaved: phi^2, half-life, simple tests
    graph          the market as a graph: edge matrices and node features of one window
    features       features of candidate baskets for the surrogate, from data before the decision day only
    guided_search  support search at a fixed budget of exact evaluations, with and without a filter (exp38)
    backtest       the frozen z-score trading rule on a basket of log prices
    rates          the same rule on a basket of yields, P&L in DV01
    reporting      numbers and figures into the manuscript

Every parameter comes from config.py; the scripts in experiments/ import these modules and write to results/.
"""
