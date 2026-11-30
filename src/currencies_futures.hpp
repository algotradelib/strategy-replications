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

/**
 * @brief A currency's annual rates from the book's `Year,Month,Rates` files.
 * @param path The csv.
 * @return The annual rate in percent by (year, month).
 */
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

/**
 * @brief `AUDCAD_daily.m`'s daily rollover rate on each date.
 * @param dates The dates, yyyymmdd.
 * @param path The currency's `Year,Month,Rates` csv.
 * @param triple_weekday The weekday that carries three days' interest (Sunday 0).
 * @return The month's annual percentage (zero for a month without one) over 365 and 100 for each date, tripled on
 *   `triple_weekday`.
 */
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

/**
 * @brief Loads the book's daily csv of one rate (`Date,Close`).
 * @param path The csv.
 * @param name The name given to its column.
 * @return The table, one column.
 */
inline TimeSeriesData load_rate(const std::string& path, const std::string& name) {
  auto df = load_csv(path);
  if (df.names_.size() != 1) {
    throw std::runtime_error(path + " is not a Date,Close file");
  }
  df.names_ = {name};
  return df;
}

} // namespace currencies_futures

/**
 * @brief Example 5.1 Pair Trading USD.AUD versus USD.CAD Using the Johansen Eigenvector, as `AUDCAD_unequal.m` times
 *   it; prints the book window's and all days' figures.
 * @param directory The book's data folder.
 * @param options Shorts, and where to write the trace and the fills.
 * @return The exit code.
 */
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
  const auto replayed = backtesting::run(std::move(strategy), df, names, configs);
  const auto ret = backtesting::daily_returns(df, backtesting::held_shares(df, replayed.result_, &replayed.targets_));
  backtesting::score("book window from " + utils::date_text(df.dates_[static_cast<std::size_t>(first)]), ret, first);
  backtesting::score("all days from " + utils::date_text(df.dates_.front()), ret);
  return 0;
}

/**
 * @brief Example 5.2 Pair Trading AUD.CAD with Rollover Interests, as `AUDCAD_daily.m` scores it; prints the book's
 *   log figure with carry, the price leg alone, and simple returns with log carry.
 * @param directory The book's data folder.
 * @param options Shorts, and where to write the trace and the fills.
 * @return The exit code.
 */
int rollover(const std::string& directory, const backtesting::Config& options) {
  auto df = currencies_futures::load_rate(directory + "/inputData_AUDCAD_20120426.csv", "AUDCAD");
  const std::vector<std::string> names{"AUDCAD"};
  reversion::SignReversion strategy;
  strategy.params_.instrument_ = utils::id_of(names[0]);
  strategy.params_.lookback_ = 20;
  strategy.params_.scale_ = 10000000;
  auto configs = options;
  configs.cash_ = "1000000000";
  const auto replayed = backtesting::run(std::move(strategy), df, names, configs);
  // The replay has no rollover interest, so it is added here from the replay's own position: a day held long from
  // close t earns AUD's rate of date t and pays CAD's, short the reverse (AUD's Wednesday and CAD's Thursday count
  // three days, the weekend's).
  const auto shares = backtesting::held_shares(df, replayed.result_, &replayed.targets_);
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

/**
 * @brief Example 5.4 Mean Reversion Trading of Calendar Spreads, `calendarSpdsMeanReversion.m`'s rule on the CSV;
 *   prints the half-life, the schedule, the book's figure from the rule and the figure from the replay's fills.
 * @param directory The book's data folder.
 * @param options Shorts, and where to write the trace and the fills.
 * @return The exit code.
 */
int calendar(const std::string& directory, const backtesting::Config& options) {
  auto df = load_csv(directory + "/inputDataDaily_CL_20120502.csv");
  const auto rows = static_cast<Eigen::Index>(df.dates_.size());
  const auto cols = static_cast<Eigen::Index>(df.names_.size());
  const auto& v = df.values_;
  // gamma over the whole sample, carried forward, for the half-life only; the strategy computes its own day by day.
  std::vector<double> good;
  std::vector<double> gammas; // every day's, NaN until the first defined
  double gamma = std::numeric_limits<double>::quiet_NaN();
  for (Eigen::Index t = 0; t < rows; ++t) {
    std::vector<double> prices(static_cast<std::size_t>(cols));
    for (Eigen::Index c = 0; c < cols; ++c) {
      prices[static_cast<std::size_t>(c)] = v(t, c);
    }
    const double today = reversion::CalendarSpread::gamma(prices);
    gamma = std::isfinite(today) ? today : gamma;
    gammas.push_back(gamma);
    if (std::isfinite(gamma)) {
      good.push_back(gamma);
    }
  }
  const double half_life =
    statistics::half_life(Eigen::Map<const Eigen::VectorXd>(good.data(), static_cast<Eigen::Index>(good.size())));
  reversion::CalendarSpread strategy;
  strategy.params_.lookback_ = static_cast<std::size_t>(std::llround(half_life));
  strategy.params_.scale_ = 100000;
  {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision(6);
    std::cout << std::fixed << "half-life=" << half_life << " lookback=" << strategy.params_.lookback_ << std::endl;
    std::cout.flags(flags);
    std::cout.precision(precision);
  }
  // The schedule, in MATLAB's rows: a contract's expiry is the last row where it is priced and the next row is not
  // (no row follows the last); the first contract is held from 73 rows before its expiry, each later one from the
  // row after the last accepted end, to 10 rows before its own expiry, ends included, when that is at least 64 rows.
  // The near leg is short and the far leg, 12 contracts later, long.
  constexpr Eigen::Index holddays = 63, start_days = 73, end_days = 10, months = 12;
  std::vector<std::vector<int>> schedule(
    static_cast<std::size_t>(rows), std::vector<int>(static_cast<std::size_t>(cols), 0)
  );
  std::size_t windows = 0;
  Eigen::Index end = 0;
  for (Eigen::Index c = 0; c + months < cols; ++c) {
    Eigen::Index expiry = -1;
    for (Eigen::Index t = 0; t < rows; ++t) {
      if (std::isfinite(v(t, c)) && (t + 1 == rows || !std::isfinite(v(t + 1, c)))) {
        expiry = t;
      }
    }
    if (expiry < 0) {
      continue; // never priced
    }
    Eigen::Index start = 0;
    bool accepted = true;
    if (c == 0) {
      start = std::max<Eigen::Index>(0, expiry - start_days);
      end = expiry - end_days;
    } else if ((expiry - end_days) - (end + 1) >= holddays) {
      start = end + 1;
      end = expiry - end_days;
    } else {
      accepted = false; // the previous end stands
    }
    if (!accepted || end <= start) {
      continue;
    }
    ++windows;
    std::cout
      << "window " << windows << ": " << df.names_[static_cast<std::size_t>(c)] << " short, "
      << df.names_[static_cast<std::size_t>(c + months)] << " long, "
      << utils::date_text(df.dates_[static_cast<std::size_t>(start)]) << " to "
      << utils::date_text(df.dates_[static_cast<std::size_t>(end)]) << std::endl;
    for (Eigen::Index t = start; t <= end; ++t) {
      schedule[static_cast<std::size_t>(t)][static_cast<std::size_t>(c)] = -1;
      schedule[static_cast<std::size_t>(t)][static_cast<std::size_t>(c + months)] = 1;
    }
  }
  std::cout << "Half-life and expiries come from the whole sample: the figures carry look-ahead." << std::endl;
  // The book's figure, from the rule alone (not from the fills): each day's unit legs from the schedule and the
  // z-score of gamma, and each day's sum of the previous day's legs times the price change over the previous price,
  // for contracts priced on both days, over 2.
  const auto lookback = strategy.params_.lookback_;
  std::vector<std::vector<int>> legs(static_cast<std::size_t>(rows), std::vector<int>(static_cast<std::size_t>(cols)));
  for (Eigen::Index t = 0; t < rows; ++t) {
    const auto day = static_cast<std::size_t>(t);
    const double z = lookback >= 2 && day + 1 >= lookback ?
      reversion::CalendarSpread::zscore(gammas.data() + day + 1 - lookback, lookback) :
      std::numeric_limits<double>::quiet_NaN();
    for (Eigen::Index c = 0; c < cols; ++c) {
      legs[day][static_cast<std::size_t>(c)] =
        reversion::CalendarSpread::signed_leg(schedule[day][static_cast<std::size_t>(c)], z);
    }
  }
  Eigen::ArrayXd ideal = Eigen::ArrayXd::Zero(rows);
  for (Eigen::Index t = 1; t < rows; ++t) {
    double sum = 0;
    for (Eigen::Index c = 0; c < cols; ++c) {
      const int leg = legs[static_cast<std::size_t>(t - 1)][static_cast<std::size_t>(c)];
      if (leg != 0 && std::isfinite(v(t, c)) && std::isfinite(v(t - 1, c))) {
        sum += leg * (v(t, c) - v(t - 1, c)) / v(t - 1, c);
      }
    }
    ideal[t] = sum / 2;
  }
  for (const auto& name : df.names_) {
    strategy.params_.contracts_.push_back(utils::id_of(name));
  }
  for (Eigen::Index t = 0; t < rows; ++t) {
    strategy.params_.schedule_.emplace(
      utils::days_from_civil(df.dates_[static_cast<std::size_t>(t)]), std::move(schedule[static_cast<std::size_t>(t)])
    );
  }
  const double scale = strategy.params_.scale_;
  auto configs = options;
  configs.cash_ = "1000000000";
  const auto replayed = backtesting::run(std::move(strategy), df, df.names_, configs);
  const auto shares = backtesting::held_shares(df, replayed.result_, &replayed.targets_);
  const auto from =
    static_cast<Eigen::Index>(std::lower_bound(df.dates_.begin(), df.dates_.end(), 20080102) - df.dates_.begin());
  const auto days = " from " + utils::date_text(df.dates_[static_cast<std::size_t>(from)]);
  backtesting::score("book (unit legs from the rule, over 2)" + days, ideal, from);
  backtesting::score(
    "replay's fills (dollar P&L of the filled whole shares over 2 legs of " + std::to_string(static_cast<long>(scale)) +
      ")" + days,
    backtesting::daily_returns(df, shares, backtesting::Returns::SIMPLE, 2 * scale), from
  );
  return 0;
}

} // namespace strategy_replications
