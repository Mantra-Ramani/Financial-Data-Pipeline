# Sector-Level Trend-Following Study

Tests whether simple moving-average (SMA) crossover rules add value over buy-and-hold
on SPY and nine S&P 500 sector ETFs, using out-of-sample validation and transaction costs.

**Short answer:** after costs, the strategy did not beat buy-and-hold on Sharpe ratio in any of the 10 assets out of sample (2018-2025), and alpha was not statistically significant in any of them. It reduced maximum drawdown in 6 of 10 assets, mostly by holding cash.

## Pipeline
1. `scraper.py` scrapes the S&P 500 constituents table (ticker, sector, sub-industry) from
   Wikipedia, validates it (row count, missing values, duplicate tickers, sector count), and
   stores it in SQLite (`financial_data.db`).
2. `backtester.py` reads the sector list from SQLite, downloads adjusted prices (yfinance),
   runs the backtest, and writes tables and plots to `results/`.

## Methodology
- **Universe:** SPY plus the nine original SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP,
  XLU, XLV, XLY). The scraper captures all 11 GICS sectors, but Real Estate (XLRE, launched
  2015) and Communication Services (XLC, launched 2018) are skipped because their ETFs do not
  cover the full 2005-2025 sample.
- **Data:** daily adjusted closes from yfinance (adjusted for splits and dividends), 2005-2025.
- **Strategy:** long-only. Long when the fast SMA is above the slow SMA, otherwise in cash
  (no shorting). Cash earns 0%.
- **Lookahead control:** signals are lagged one day before trading.
- **Costs:** 5 bps per unit of position change.
- **Parameter selection:** for each asset, the best train-period Sharpe among 5 SMA pairs
  (10/30, 20/50, 20/100, 30/90, 50/200). The first 200 trading days are dropped as burn-in so
  every pair is evaluated on the same window. Train period: through 2017. Test period:
  2018-2025, never used for selection.
- **Metrics:** annualized return, volatility, Sharpe, max drawdown, number of trades, and
  OLS alpha/beta of the strategy's daily returns on the same asset's buy-and-hold returns
  (alpha annualized). Sharpe is computed on raw returns without subtracting a risk-free rate.
- **"Smaller drawdown"** means the strategy's max drawdown is at least 0.5 percentage points
  smaller than buy-and-hold's.

## Results

![Out-of-sample equity curves](results/equity_curves_test.png)

*Each panel has its own y-axis scale. Flat blue segments are periods when the strategy is in cash.*

| Asset | Pair | Test Sharpe (strat) | Test Sharpe (B&H) | Max DD (strat) | Max DD (B&H) | Alpha t-stat |
|---|---|---|---|---|---|---|
| SPY | 50/200 | 0.61 | 0.79 | -33.7% | -33.7% | -0.27 |
| XLB | 30/90 | 0.08 | 0.44 | -29.8% | -37.3% | -0.72 |
| XLE | 50/200 | 0.37 | 0.38 | -34.3% | -66.8% | 0.42 |
| XLF | 50/200 | 0.29 | 0.56 | -48.2% | -42.9% | -0.73 |
| XLI | 30/90 | 0.23 | 0.61 | -30.2% | -42.3% | -0.57 |
| XLK | 50/200 | 0.84 | 0.89 | -31.2% | -33.6% | 0.47 |
| XLP | 20/50 | 0.20 | 0.51 | -19.3% | -24.5% | -0.55 |
| XLU | 50/200 | 0.44 | 0.56 | -36.1% | -36.1% | -0.22 |
| XLV | 50/200 | 0.26 | 0.64 | -28.4% | -28.4% | -1.76 |
| XLY | 50/200 | 0.36 | 0.63 | -35.9% | -39.7% | -0.58 |

Full results are in `results/results_summary.csv`, and every parameter pair's train and test
Sharpe is in `results/parameter_sweep.csv`.

**Findings:**
- After costs, the SMA trend strategy did not beat buy-and-hold on Sharpe in any of the
  10 assets out of sample, and alpha was not significant in any of them (largest |t| = 1.76, XLV).
- It reduced maximum drawdown in 6 of 10 assets (largest improvement: XLE, -34% vs -67%).
- This drawdown reduction comes largely from holding cash much of the time (beta 0.40-0.77
  versus buy-and-hold). It reflects lower market exposure, not evidence of better market
  timing, and it came at the cost of lower risk-adjusted returns.

## Limitations
- Survivorship bias: today's constituent list is used only to define sectors; ETFs avoid this for prices.
- Only 5 parameter pairs and one train/test split; no walk-forward validation.
- Cash earns 0% and Sharpe ignores the risk-free rate. This understates the strategy's
  returns when interest rates are high (e.g. 2023-2025), so it biases results against the strategy.
- Costs are a flat assumption and ignore slippage, taxes, and bid-ask spread.
- Alpha t-stats use plain OLS standard errors (no autocorrelation correction).
- Results from a single historical path are not evidence of future performance.

## Run
```bash
pip install -r requirements.txt
python scraper.py
python backtester.py
```
Outputs are written to `results/`.
