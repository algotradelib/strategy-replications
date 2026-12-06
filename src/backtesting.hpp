#pragma once

#include <algotradelib/analytics>
#include <algotradelib/backtest>
#include <algotradelib/strategy>
#include "./data.hpp"
#include "./utils.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strategy_replications {

namespace math = algotradelib::math;
namespace analytics = algotradelib::analytics;
namespace backtest = algotradelib::backtest;
namespace strategy = algotradelib::strategy;

using atl::OrderSide;
using atl::strategy::BarSlice;
using atl::strategy::TargetPosition;

namespace backtesting {

struct Config {
  std::string cash_{"100000"};
  bool shorts_{true};
  std::string commission{"0"};
  std::string trace_; // where to write the strategy's dated targets (date,symbol,target), empty for nowhere
  std::string fills_; // where to write the executions (date,symbol,side,quantity,price), empty for nowhere
};

/** @brief A target a strategy sent, with the date of the close it decided on. */
struct TracedTarget {
  int date_{0}; // yyyymmdd
  std::string symbol_;
  std::string quantity_;
};

/**
 * @brief A strategy that records every target it sends, with the date of the deciding close
 *
 * For `on_bars` strategies that use nothing of their context but `submit(TargetPosition)`; the decision dates then
 * come from the strategy, not from the fills' stamps (a decision-close fill is stamped at the symbol's next bar).
 * Each target's tag gets `@yyyymmdd`, the deciding close's date: an order carries the tag of the target that created
 * it, and its fills carry the order's (`decision_date`).
 */
template <class Inner>
struct Traced {
  static constexpr bool reads_bar_history = Inner::reads_bar_history;

  Inner inner_;
  std::vector<TracedTarget> targets_;

  template <class Ctx>
  struct Recorder {
    Ctx& ctx_;
    Traced& traced_;
    int date_;

    void submit(const TargetPosition& target) {
      traced_.targets_.push_back({date_, target.instrument_.symbol_, target.target_quantity_.str()});
      TargetPosition dated = target;
      dated.tag_ += "@" + std::to_string(date_);
      ctx_.submit(std::move(dated));
    }
  };

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    Recorder<Ctx> recorder{ctx, *this, utils::yyyymmdd(slice.period_end_)};
    inner_.on_bars(recorder, slice);
  }
};

inline backtest::ReplayConfig config_for(const std::vector<std::string>& names, const Config& configs) {
  backtest::ReplayConfig replay;
  replay.cash_ = Decimal64::parse(configs.cash_);
  replay.currency_ = Currency{"USD"};
  for (const auto& name : names) {
    replay.instruments_.push_back(utils::reference(name));
  }
  replay.series_capacity_ = 512;
  replay.limits_.permitted_phases_ = std::nullopt;
  if (configs.shorts_) {
    replay.limits_.enforce_sellable_quantity_ = false;
  }
  return replay;
}

backtest::NextBarFillModel costs_none() {
  return backtest::NextBarFillModel(backtest::CommissionModel::none(), backtest::SlippageModel::none());
}

template <typename Strategy>
inline backtest::Backtester<Strategy> replay(
  Strategy strategy, TimeSeriesData& data, const std::vector<std::string>& names, const Config& configs
) {
  // The book's convention: a market order decided at close t is priced at close t, the price it was decided on.
  backtest::Backtester<Strategy> engine(
    std::move(strategy), config_for(names, configs),
    costs_none().with_market_price(backtest::MarketPrice::DECISION_CLOSE)
  );
  std::vector<std::size_t> columns;
  for (const auto& name : names) {
    columns.push_back(data.col(name));
  }
  for (std::size_t day = 0; day < data.dates_.size(); ++day) {
    for (std::size_t at = 0; at < names.size(); ++at) {
      // const auto& text = data.cell_[data.col(names[at])][day];
      const auto& text = data.cell_[columns[at]][day];
      if (text.empty()) {
        continue;
      }
      // Fed as they are: the fill model prices a market order at the decision close, and summarize counts it as held
      // from that close.
      const auto bar = utils::bar_of(data.dates_[day], text);
      engine.feed(strategy::make_bar_event(utils::id_of(names[at]), BarInterval::ONE_DAY, BarStamp::CLOSE, bar));
    }
  }
  engine.finish();
  return engine;
}

inline void replay_log(const std::string& tag, const backtest::ReplayResult& result) {
  std::cout
    << tag << " replayed: " << result.bars_ << " bars and filled " << result.executions_.size() << " orders."
    << std::endl;
}

/**
 * @brief Prints what the replay refused or left, and says so when the replay is incomplete: none of it is expected in
 *   the book's examples but the orders decided on the last bar.
 * @param result The replay's result.
 */
inline void replay_counts(const backtest::ReplayResult& result) {
  std::cout
    << "halted=" << (result.halted_ ? "yes (" + result.halted_->message_ + ")" : std::string("no")) << " refused="
    << result.refused_.size() << " rejected=" << result.rejected_.size() << " unvalued=" << result.unvalued_bars_
    << " unfilled=" << result.unfilled_ << " (decided on the last bar)" << std::endl;
  if (result.halted_ || !result.refused_.empty() || !result.rejected_.empty() || result.unvalued_bars_ > 0) {
    std::cout << "The replay is incomplete: the figures from its fills cover only what it filled." << std::endl;
  }
}

/**
 * @brief Writes the executions as CSV: the fill's stamp (the symbol's next bar), symbol, side, quantity, price.
 * @param result The replay's result.
 * @param path The csv to write.
 */
inline void write_fills(const backtest::ReplayResult& result, const std::string& path) {
  std::ofstream out(path);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot write " + path);
  }
  out << "date,symbol,side,quantity,price\n";
  for (const auto& execution : result.executions_) {
    const auto& fill = execution.fill_;
    out
      << utils::date_text(utils::yyyymmdd(fill.at_)) << ',' << fill.instrument_.symbol_ << ','
      << (fill.side_ == OrderSide::BUY ? "BUY" : "SELL") << ',' << fill.quantity_.str() << ',' << fill.price_.str()
      << '\n';
  }
}

/**
 * @brief Writes a strategy's targets as CSV: the deciding close's date, symbol, target quantity.
 * @param targets The targets, in the order sent.
 * @param path The csv to write.
 */
inline void write_trace(const std::vector<TracedTarget>& targets, const std::string& path) {
  std::ofstream out(path);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot write " + path);
  }
  out << "date,symbol,target\n";
  for (const auto& target : targets) {
    out << utils::date_text(target.date_) << ',' << target.symbol_ << ',' << target.quantity_ << '\n';
  }
}

/** @brief A replay's result and the targets its strategy sent. */
struct Replayed {
  backtest::ReplayResult result_;
  std::vector<TracedTarget> targets_;
};

/**
 * @brief Replays a strategy as `replay` does, recording its targets, then prints its log and counts and writes the
 *   trace and the fills where `configs` names them.
 * @param strategy The strategy, with a `params_.tag_`.
 * @param data The prices to feed.
 * @param names The columns to feed, as instruments.
 * @param configs The replay's settings and the trace and fills paths.
 * @return The replay's result and the strategy's targets, with the dates they were decided on.
 */
template <typename Strategy>
inline Replayed run(
  Strategy strategy, TimeSeriesData& data, const std::vector<std::string>& names, const Config& configs
) {
  const auto tag = strategy.params_.tag_; // read before the move
  const auto engine = replay(Traced<Strategy>{std::move(strategy), {}}, data, names, configs);
  Replayed replayed{engine.result(), engine.strategy().targets_};
  replay_log(tag, replayed.result_);
  replay_counts(replayed.result_);
  if (!configs.trace_.empty()) {
    write_trace(replayed.targets_, configs.trace_);
  }
  if (!configs.fills_.empty()) {
    write_fills(replayed.result_, configs.fills_);
  }
  return replayed;
}

/**
 * @brief The date of the close that decided a fill's order, from the tag `Traced` gave the order's target.
 * @param fill A fill of an order a `Traced` strategy's target created.
 * @return The date, yyyymmdd.
 * @throws std::runtime_error if the tag carries no date.
 */
inline int decision_date(const atl::strategy::Fill& fill) {
  const auto at = fill.tag_.rfind('@');
  if (at == std::string::npos || at + 9 != fill.tag_.size()) {
    throw std::runtime_error("The fill's tag " + fill.tag_ + " carries no decision date");
  }
  return std::stoi(fill.tag_.substr(at + 1));
}

/**
 * @brief The shares held from each day's close, from the fills; rows are the days of `data`, columns its columns.
 *
 * A fill is held from the close that decided it. For a strategy replayed by `run`, that is its order's decision
 * date (`decision_date`): an order kept working when a later target only adds to it keeps its own date, and an exit
 * sent on a day the symbol had no bar counts from that day. Otherwise it is the symbol's last bar (a non-empty
 * cell) strictly before the stamp, since a decision-close fill is stamped at the symbol's next bar. A fill stamped
 * after the last day of `data` (scoring a slice of the replay) is left out.
 *
 * @param data The prices the replay was fed.
 * @param result The replay's result.
 * @param dated Whether the fills' tags carry their orders' decision dates (a replay by `run`).
 * @return The signed shares held from each day's close.
 */
inline Eigen::ArrayXXd held_shares(
  const TimeSeriesData& data, const backtest::ReplayResult& result, bool dated = false
) {
  const auto num_row = static_cast<Eigen::Index>(data.dates_.size());
  const auto num_col = static_cast<Eigen::Index>(data.names_.size());
  std::map<std::string, Eigen::Index> asset_idx;
  Eigen::ArrayXXd shares = Eigen::ArrayXXd::Zero(num_row, num_col);
  for (const auto& execution : result.executions_) {
    const auto& fill = execution.fill_;
    const auto stamp = utils::yyyymmdd(fill.at_);
    if (num_row == 0 || stamp > data.dates_.back()) {
      continue; // after the days scored: it holds nothing into them
    }
    const auto& symbol = fill.instrument_.symbol_;
    auto found = asset_idx.find(symbol);
    if (found == asset_idx.end()) {
      found = asset_idx.emplace(symbol, static_cast<Eigen::Index>(data.col(symbol))).first;
    }
    auto row = std::lower_bound(data.dates_.begin(), data.dates_.end(), stamp) - data.dates_.begin();
    if (dated) {
      const auto decided = decision_date(fill);
      const auto day = std::lower_bound(data.dates_.begin(), data.dates_.end(), decided);
      if (day == data.dates_.end() || *day != decided || !(decided < stamp)) {
        throw std::runtime_error("A fill of " + symbol + " was not decided on an earlier day of the data");
      }
      row = day - data.dates_.begin();
    } else {
      const auto& cells = data.cell_[static_cast<std::size_t>(found->second)];
      do {
        --row;
      } while (row >= 0 && cells[static_cast<std::size_t>(row)].empty());
      if (row < 0) {
        throw std::runtime_error("A fill of " + symbol + " has no bar before it");
      }
    }
    const double quantity = std::stod(fill.quantity_.str());
    shares(row, found->second) += fill.side_ == OrderSide::BUY ? quantity : -quantity;
  }
  for (Eigen::Index day = 1; day < num_row; ++day) {
    shares.row(day) += shares.row(day - 1);
  }
  return shares;
}

/** @brief Simple returns (price change over the previous price) or log returns (change of the log price). */
enum class Returns { SIMPLE, LOG };

/**
 * @brief Each day's return on the shares held from the previous close: the dollar P&L over the previous close's
 *   gross position, or over `gross` when it is positive.
 * @param data The prices.
 * @param shares The shares held from each day's close (`held_shares`).
 * @param kind Simple or log returns.
 * @param gross A fixed denominator, or zero for the day's gross position.
 * @return One a day of `data`; the first is zero (nothing is held into it), and so is a day with no position. A
 *   price missing at either end adds nothing.
 */
inline Eigen::ArrayXd daily_returns(
  const TimeSeriesData& data, const Eigen::ArrayXXd& shares, Returns kind = Returns::SIMPLE, double gross = 0
) {
  const auto num_row = static_cast<Eigen::Index>(data.dates_.size());
  Eigen::ArrayXd out = Eigen::ArrayXd::Zero(num_row);
  if (num_row < 2) {
    return out;
  }
  Eigen::ArrayXXd positions = shares * data.values_.array();
  positions = positions.isNaN().select(0.0, positions);
  const auto& curr = data.values_.bottomRows(num_row - 1).array();
  const auto& prev = data.values_.topRows(num_row - 1).array();
  const auto& position_prev = positions.topRows(num_row - 1);
  Eigen::ArrayXXd change = kind == Returns::SIMPLE ?
    Eigen::ArrayXXd((curr - prev) / prev) :
    Eigen::ArrayXXd(curr.log() - prev.log()); // (num_row - 1) x num_col
  change = change.isNaN().select(0.0, change);
  Eigen::ArrayXd pnl = (position_prev * change).rowwise().sum();
  Eigen::ArrayXd ret =
    gross > 0 ? Eigen::ArrayXd(pnl / gross) : Eigen::ArrayXd(pnl / position_prev.cwiseAbs().rowwise().sum());
  out.tail(num_row - 1) = ret.isNaN().select(0.0, ret);
  return out;
}

/**
 * @brief Prints the book's figures of daily returns from `from` on: the APR compounded over 252 days a year and
 *   the annualized Sharpe ratio with the sample deviation, to six decimals as the book's code prints them.
 * @param label What the figures are, printed before them.
 * @param ret Daily returns.
 * @param from The first return scored.
 */
inline void score(const std::string& label, const Eigen::ArrayXd& ret, Eigen::Index from = 0) {
  const Eigen::ArrayXd kept = ret.tail(ret.size() - std::min(from, ret.size()));
  const auto n = static_cast<double>(kept.size());
  const double apr = std::pow((1 + kept).prod(), 252.0 / n) - 1;
  const double mean = kept.mean();
  const double sharpe = std::sqrt(252.0) * mean / std::sqrt((kept - mean).square().sum() / (n - 1));
  const auto flags = std::cout.flags();
  const auto precision = std::cout.precision(6);
  std::cout
    << std::fixed << label << " (" << kept.size() << " days): apr=" << apr << ", sharpe=" << sharpe << std::endl;
  std::cout.flags(flags);
  std::cout.precision(precision);
}

inline void summarize(
  const TimeSeriesData& data, const std::vector<std::string>& names, const backtest::ReplayResult& result,
  std::size_t start_day, double gross = 0
) {
  static_cast<void>(names); // the fills name their columns
  Eigen::ArrayXd ret = daily_returns(data, held_shares(data, result), Returns::SIMPLE, gross);
  // The first day has no return, so the score starts at start_day's, or at the second day's.
  const auto skip = static_cast<Eigen::Index>(std::max<std::size_t>(start_day, 1));
  ret = Eigen::ArrayXd(ret.tail(ret.size() - std::min(skip, ret.size())));
  double apr = std::pow((1 + ret).prod(), 252.0 / ret.size()) - 1;
  double ret_mean = ret.mean();
  // double ret_sd = std::sqrt((ret - ret_mean).matrix().norm() / (ret.size() - 1.0));
  double sharpe = ret_mean * std::sqrt(252.0 * (ret.size() - 1.0)) / (ret - ret_mean).matrix().norm();
  std::cout << "apr=" << apr << ", sharpe=" << sharpe << std::endl;
}

} // namespace backtesting
} // namespace strategy_replications