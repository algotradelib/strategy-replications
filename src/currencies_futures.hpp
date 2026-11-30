#pragma once

#include <strategy_replications/reversion>
#include <strategy_replications/src/statistics/johansen.hpp>
#include "./backtesting.hpp"
#include "./utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strategy_replications {

namespace currencies_futures {

// The book's daily csv of one rate (`Date,Close`), its column named `name`.
inline TimeSeriesData load_rate(const std::string& path, const std::string& name) {
  auto df = load_csv(path);
  if (df.names_.size() != 1) {
    throw std::runtime_error(path + " is not a Date,Close file");
  }
  df.names_ = {name};
  return df;
}

} // namespace currencies_futures

// Example 5.1 Pair Trading USD.AUD versus USD.CAD Using the Johansen Eigenvector, as AUDCAD_unequal.m times it
int johansen_rolling(const std::string& directory, const backtesting::Config& options) {
  auto cad = currencies_futures::load_rate(directory + "/inputData_USDCAD_20120426.csv", "CAD");
  const auto aud = currencies_futures::load_rate(directory + "/inputData_AUDUSD_20120426.csv", "AUD");
  // CAD in USD, 1 / USD.CAD rounded to 8 decimals: the one CAD series, for the estimates, the fills and the score.
  for (std::size_t day = 0; day < cad.dates_.size(); ++day) {
    auto& cell = cad.cell_[0][day];
    if (cell.empty()) {
      continue;
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.8f", 1.0 / std::stod(cell));
    cell = text;
    cad.values_(static_cast<Eigen::Index>(day), 0) = std::stod(cell);
  }
  auto df = inner_join(cad, aud, {"AUD"});
  const std::vector<std::string> names{"CAD", "AUD"};
  reversion::RollingJohansen strategy;
  for (const auto& name : names) {
    strategy.params_.instruments_.push_back(utils::id_of(name));
  }
  strategy.params_.train_ = 250;
  strategy.params_.lookback_ = 20;
  // Not the lab's 100,000: a position above about 9.2 million dollars at 8-decimal prices overflows the ledger's
  // average-price arithmetic (cost times 10^4 at scale 8), and the replay halts.
  strategy.params_.scale_ = 10000;
  const auto first = static_cast<Eigen::Index>(strategy.params_.train_); // the first target's row
  auto configs = options;
  configs.cash_ = "1000000000";
  const auto result = backtesting::run(std::move(strategy), df, names, configs);
  const auto ret = backtesting::daily_returns(df, backtesting::held_shares(df, result));
  backtesting::score("book window from " + utils::date_text(df.dates_[static_cast<std::size_t>(first)]), ret, first);
  backtesting::score("all days from " + utils::date_text(df.dates_.front()), ret);
  return 0;
}

} // namespace strategy_replications
