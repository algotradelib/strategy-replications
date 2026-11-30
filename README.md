# strategy-replications

Replications of [Ernest P. Chan (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley](https://www.amazon.com/dp/1118460146), using C++.

- Time series analytics (chapter 2)
  - [ ] Augmented Dickey-Fuller Test
  - [ ] Hurst Exponent and Variance Ratio Test
  - [x] Half-life of Mean Reversion
  - [ ] Cointegration and Johansen Test for Cointegration
  - [x] Linear mean reversion on the Johansen portfolio, Example 2.8 (`johansen-linear`; the eigenvector and the half-life are estimated over the whole sample, so the figure carries look-ahead)
- Mean Reversion Strategies (chapter 3)
  - [x] Linear mean-reverting (`linear`, `linear-log`, `ratio`)
  - [x] Bollinger Bands (`bollinger`)
  - [x] Kalman Filter (`kalman`)
- Mean Reversion of Stocks and ETFs (chapter 4)
  - [x] Buy-on-Gap Model (`bog`. `bog-vec` for vectorized without using `algotradelib`)
  - [x] Cross-Sectional Linear Long-Short (`linear-longshort`/`longshort`. `linear-longshort-vec`/`longshort-vec` for vectorized)
  - [x] Arbitrage between an ETF and Component Stocks, Example 4.2 (`indexarb`)
- Mean Reversion of Currencies and Futures (chapter 5)
  - Futures and currencies are replicated as stocks, with the rollover interest computed outside the replay.
  - [x] Trading Currency Cross-Rates, Example 5.1 (`johansen-rolling`)
  - [x] Rollover interest in currency pairs, Example 5.2 (`rollover`)
  - [x] Trading Futures Calendar Spread, Example 5.4 (`calendar`; MATLAB rule on the CSV to 2012-05-02; half-life and expiries from the whole sample)
  - [ ] Volatility futures versus Equity index futures
- Interday Momentum Strategies (chapter 6)
  - [x] Time series momentum (`tsmom`)
  - [x] Cross-sectional momentum (`xsmom`)
- Opening gap and event-driven (chapter 7)
  - [x] Opening gap of a future, Example 7.1 (`gap`)
  - [x] Post-earnings announcement drift, Example 7.2 (`pead`)

```bash
build/bin/atl_strategy -s <strategy_name> -d <data_path> ...
```

## Acknowledgements

This project was developed with the assistance of generative AI tools.

## Disclaimer

This project is released under the MIT license; see [LICENSE](LICENSE).
The software is provided as is, without warranty of any kind, and the authors are not liable for any loss, including trading losses, arising from its use.
Nothing in this repository is investment advice.
