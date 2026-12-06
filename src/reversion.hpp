#pragma once

#include <strategy_replications/reversion>
#include <strategy_replications/src/statistics/johansen.hpp>
#include "./backtesting.hpp"
#include "./utils.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace strategy_replications {

// Example 2.8 Linear Mean Reversion on a Johansen Portfolio
int johansen_linear(const std::string& path, std::vector<std::string> names, bool shorts) {
  auto df = load_csv(path);
  if (names.empty()) {
    names = df.names_;
  }
  Eigen::MatrixXd x(df.values_.rows(), static_cast<Eigen::Index>(names.size()));
  for (std::size_t i = 0; i < names.size(); ++i) {
    x.col(static_cast<Eigen::Index>(i)) = df.values_.col(static_cast<Eigen::Index>(df.col(names[i])));
  }
  const Eigen::VectorXd weights = statistics::johansen(x).eigenvectors_.col(0);
  const double half_life = statistics::half_life(x * weights);
  reversion::PortfolioReversion portfolio_reversion;
  for (std::size_t i = 0; i < names.size(); ++i) {
    portfolio_reversion.params_.instruments_.push_back(utils::id_of(names[i]));
    portfolio_reversion.params_.weights_.push_back(weights[static_cast<Eigen::Index>(i)]);
  }
  portfolio_reversion.params_.lookback_ = static_cast<std::size_t>(std::llround(half_life));
  const auto precision = std::cout.precision(17);
  std::cout << "eigenvector=";
  for (std::size_t i = 0; i < names.size(); ++i) {
    std::cout << (i == 0 ? "" : ",") << weights[static_cast<Eigen::Index>(i)];
  }
  std::cout << " half-life=" << half_life << " lookback=" << portfolio_reversion.params_.lookback_ << std::endl;
  std::cout.precision(precision);
  std::cout << "Both estimated over the whole sample: the figure carries look-ahead." << std::endl;
  backtesting::Config configs;
  configs.shorts_ = shorts;
  const auto tag = portfolio_reversion.params_.tag_; // read before the move
  const auto engine = backtesting::replay(std::move(portfolio_reversion), df, names, configs);
  const auto& result = engine.result();
  backtesting::replay_log(tag, result);
  backtesting::summarize(df, names, result, 0);
  return 0;
}

// Example 3.1 Trading Price Spread, Log Price Spread, and Ratio
template <reversion::LinearSpread Spread = reversion::LinearSpread::PRICE>
int linear(const std::string& path, const std::vector<std::string>& names, bool shorts) {
  auto df = load_csv(path);
  reversion::LinearReversion<Spread> linear_reversion;
  linear_reversion.params_.scale_ = (Spread == reversion::LinearSpread::PRICE) ? 100000 : 10000000;
  linear_reversion.params_.instrument_y_ = utils::id_of(names[0]);
  linear_reversion.params_.instrument_x_ = utils::id_of(names[1]);
  backtesting::Config configs;
  configs.shorts_ = shorts;
  const auto tag = linear_reversion.params_.tag_; // read before the move
  const auto engine = backtesting::replay(std::move(linear_reversion), df, names, configs);
  const auto& result = engine.result();
  backtesting::replay_log(tag, result);
  backtesting::summarize(df, names, result, 0);
  return 0;
}

// Example 3.2 Bollinger Band Mean Reversion Strategy
int bollinger(const std::string& path, const std::vector<std::string>& names, bool shorts) {
  auto df = load_csv(path);
  reversion::BollingerBand bollinger_band;
  bollinger_band.params_.scale_ = 1000;
  bollinger_band.params_.instrument_y_ = utils::id_of(names[0]);
  bollinger_band.params_.instrument_x_ = utils::id_of(names[1]);
  backtesting::Config configs;
  configs.shorts_ = shorts;
  const auto tag = bollinger_band.params_.tag_; // read before the move
  const auto engine = backtesting::replay(std::move(bollinger_band), df, names, configs);
  const auto& result = engine.result();
  backtesting::replay_log(tag, result);
  backtesting::summarize(df, names, result, 0);
  return 0;
}

// Example 3.3 Kalman Filter Mean Reversion Strategy
int kalman(const std::string& path, const std::vector<std::string>& names, bool shorts) {
  auto df = load_csv(path);
  reversion::KalmanReversion kalman_reversion;
  kalman_reversion.params_.scale_ = 1000;
  kalman_reversion.params_.instrument_y_ = utils::id_of(names[0]);
  kalman_reversion.params_.instrument_x_ = utils::id_of(names[1]);
  backtesting::Config configs;
  configs.shorts_ = shorts;
  const auto tag = kalman_reversion.params_.tag_; // read before the move
  const auto engine = backtesting::replay(std::move(kalman_reversion), df, names, configs);
  const auto& result = engine.result();
  backtesting::replay_log(tag, result);
  backtesting::summarize(df, names, result, 0);
  return 0;
}

// Example 4.3 Linear Long-Short Model
int longshort_daily(const std::string& directory, bool shorts) {
  auto df = load_ohlc(directory, "cl");
  df.slice_dates(20070103, 20111230);
  reversion::LinearLongShort linear_longshort;
  linear_longshort.params_.scale_ = 100000;
  linear_longshort.params_.universe_ = {};
  for (const auto& name : df.names_) {
    linear_longshort.params_.universe_.push_back(utils::id_of(name));
  }
  backtesting::Config configs;
  configs.shorts_ = shorts;
  const auto tag = linear_longshort.params_.tag_; // read before the move
  const auto engine = backtesting::replay(std::move(linear_longshort), df, df.names_, configs);
  const auto& result = engine.result();
  backtesting::replay_log(tag, result);
  backtesting::summarize(df, df.names_, result, 1);
  return 0;
}

/**
 * @brief Example 4.2 Arbitrage between SPY and Its Component Stocks; prints the stocks chosen, the weights, and the
 *   log and simple figures.
 * @param directory The book's data folder.
 * @param options Shorts, and where to write the trace and the fills.
 * @return The exit code.
 */
int indexarb(const std::string& directory, const backtesting::Config& options) {
  const auto stocks = load_ohlc(directory, "cl");
  const auto etfs = load_named(directory + "/inputData_ETF_cl.csv", directory + "/inputData_ETF_stocks.csv");
  const std::string etf = "SPY";
  auto df = inner_join(stocks, etfs, {etf});
  auto train = df;
  train.slice_dates(20070102, 20071231); // after 2007-01-01, to 2007-12-31
  auto test = df;
  test.slice_dates(20080101, 99991231); // after 2007-12-31
  // A stock cointegrates with the ETF when it has more than 250 training days with both prices and its trace
  // statistic for no cointegration exceeds the 90 % critical value.
  const auto etf_col = static_cast<Eigen::Index>(train.col(etf));
  std::vector<std::string> chosen;
  for (const auto& name : stocks.names_) {
    const auto col = static_cast<Eigen::Index>(train.col(name));
    std::vector<Eigen::Index> rows;
    for (Eigen::Index r = 0; r < train.values_.rows(); ++r) {
      if (std::isfinite(train.values_(r, col)) && std::isfinite(train.values_(r, etf_col))) {
        rows.push_back(r);
      }
    }
    if (rows.size() <= 250) {
      continue;
    }
    Eigen::MatrixXd pair(static_cast<Eigen::Index>(rows.size()), 2);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      pair(static_cast<Eigen::Index>(r), 0) = train.values_(rows[r], col);
      pair(static_cast<Eigen::Index>(r), 1) = train.values_(rows[r], etf_col);
    }
    const auto result = statistics::johansen(pair);
    if (result.trace_[0] > result.trace_critical_(0, 0)) {
      chosen.push_back(name);
    }
  }
  // The weights: the Johansen eigenvector of (the chosen stocks' summed log closes, the ETF's log close) over the
  // training days; a missing close adds nothing to the sum.
  Eigen::MatrixXd logs(train.values_.rows(), 2);
  for (Eigen::Index r = 0; r < train.values_.rows(); ++r) {
    double sum = 0;
    for (const auto& name : chosen) {
      const double price = train.values_(r, static_cast<Eigen::Index>(train.col(name)));
      if (std::isfinite(price)) {
        sum += std::log(price);
      }
    }
    logs(r, 0) = sum;
    logs(r, 1) = std::log(train.values_(r, etf_col));
  }
  const auto weights = statistics::johansen(logs).eigenvectors_;
  const double w_stock = weights(0, 0);
  const double w_etf = weights(1, 0);
  const auto precision = std::cout.precision(17); // every digit, for ports that size from these weights
  std::cout
    << "chosen=" << chosen.size() << " (cointegrated with " << etf << " from " << utils::date_text(train.dates_.front())
    << " to " << utils::date_text(train.dates_.back()) << ", " << train.dates_.size() << " days)" << std::endl;
  std::cout << "weights stock=" << w_stock << ' ' << etf << '=' << w_etf << std::endl;
  std::cout.precision(precision);
  // On the test days, minus the 5-day z-score of the log market value in units; a unit is `weight * scale` dollars
  // of each stock and the ETF. The chosen basket and SPY have no missing close on this data; on other data a day
  // missing any of them makes no target.
  std::vector<std::string> traded = chosen;
  traded.push_back(etf);
  reversion::LogPortfolioReversion strategy;
  for (const auto& name : traded) {
    strategy.params_.instruments_.push_back(utils::id_of(name));
    strategy.params_.weights_.push_back(name == etf ? w_etf : w_stock);
  }
  strategy.params_.lookback_ = 5;
  strategy.params_.scale_ = 10000000;
  auto configs = options;
  configs.cash_ = "1000000000";
  const auto replayed = backtesting::run(std::move(strategy), test, traded, configs);
  const auto shares = backtesting::held_shares(test, replayed.result_, true);
  const auto days = " from " + utils::date_text(test.dates_.front());
  backtesting::score("book (log returns)" + days, backtesting::daily_returns(test, shares, backtesting::Returns::LOG));
  backtesting::score("simple returns" + days, backtesting::daily_returns(test, shares));
  return 0;
}

} // namespace strategy_replications