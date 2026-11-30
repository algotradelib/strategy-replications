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

// The currency's annual rate in percent by (year, month), from the book's `Year,Month,Rates` files.
inline std::map<std::pair<int, int>, double> monthly_rates(const std::string& path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Cannot open " + path);
  }
  std::map<std::pair<int, int>, double> rates;
  std::string line;
  std::getline(file, line);
  while (std::getline(file, line)) {
    std::stringstream row(line);
    std::string year, month, rate;
    if (std::getline(row, year, ',') && std::getline(row, month, ',') && std::getline(row, rate, ',')) {
      rates[{std::stoi(year), std::stoi(month)}] = std::stod(rate);
    }
  }
  return rates;
}

// `AUDCAD_daily.m`'s daily rollover rate on each date: the month's annual percentage (zero for a month without one)
// over 365 and 100, three days' worth on `triple_weekday` (Sunday 0).
inline std::vector<double> daily_rates(const std::vector<int>& dates, const std::string& path, int triple_weekday) {
  const auto rates = monthly_rates(path);
  std::vector<double> daily;
  for (const int date : dates) {
    const auto found = rates.find({date / 10000, date / 100 % 100});
    double rate = found == rates.end() ? 0.0 : found->second / 365 / 100;
    const auto days =
      std::chrono::duration_cast<std::chrono::hours>(utils::days_from_civil(date).time_since_epoch()).count() / 24;
    if ((days + 4) % 7 == triple_weekday) { // 1970-01-01 was a Thursday
      rate *= 3;
    }
    daily.push_back(rate);
  }
  return daily;
}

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

// Example 5.2 Pair Trading AUD.CAD with Rollover Interests, as AUDCAD_daily.m scores it
int rollover(const std::string& directory, const backtesting::Config& options) {
  auto df = currencies_futures::load_rate(directory + "/inputData_AUDCAD_20120426.csv", "AUDCAD");
  const std::vector<std::string> names{"AUDCAD"};
  reversion::SignReversion strategy;
  strategy.params_.instrument_ = utils::id_of(names[0]);
  strategy.params_.lookback_ = 20;
  strategy.params_.scale_ = 10000000;
  auto configs = options;
  configs.cash_ = "1000000000";
  const auto result = backtesting::run(std::move(strategy), df, names, configs);
  // The replay has no rollover interest, so it is added here from the replay's own position: a day held long from
  // close t earns AUD's rate of date t and pays CAD's, short the reverse (AUD's Wednesday and CAD's Thursday count
  // three days, the weekend's).
  const auto shares = backtesting::held_shares(df, result);
  const auto aud = currencies_futures::daily_rates(df.dates_, directory + "/AUD_interestRate.csv", 3);
  const auto cad = currencies_futures::daily_rates(df.dates_, directory + "/CAD_interestRate.csv", 4);
  const auto days = static_cast<Eigen::Index>(df.dates_.size());
  Eigen::ArrayXd carry = Eigen::ArrayXd::Zero(days);
  for (Eigen::Index day = 1; day < days; ++day) {
    const double held = shares(day - 1, 0);
    const double side = held > 0 ? 1 : held < 0 ? -1 : 0;
    const auto at = static_cast<std::size_t>(day - 1);
    carry[day] = side * (std::log1p(aud[at]) - std::log1p(cad[at]));
  }
  const auto log_price = backtesting::daily_returns(df, shares, backtesting::Returns::LOG);
  const auto simple_price = backtesting::daily_returns(df, shares);
  const auto from = " from " + utils::date_text(df.dates_.front());
  backtesting::score("book (log returns with rollover interest)" + from, log_price + carry);
  backtesting::score("price leg (log returns)" + from, log_price);
  backtesting::score("simple returns with log rollover interest" + from, simple_price + carry);
  return 0;
}

} // namespace strategy_replications
