#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>

#include <Eigen/Dense>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace strategy_replications {

namespace analytics = algotradelib::analytics;

using algotradelib::Decimal64;
using algotradelib::InstrumentId;
using algotradelib::strategy::BarSlice;
using algotradelib::strategy::TargetPosition;

namespace reversion {

/**
 * @brief Futures calendar spreads traded on the z-score of the roll return
 *
 * Example 5.4, `calendarSpdsMeanReversion.m`: `gamma` is `-12` times the slope of the log prices of the first
 * five priced contracts against `1, ..., 5`, defined when those five are consecutive in maturity order and carried
 * forward otherwise. The day's legs come from `schedule_` (`-1` near, `+1` far); they are held as they are when
 * the z-score of `gamma` over `lookback_` days (sample deviation) is defined and not positive, reversed when it
 * is positive, and not at all when it is undefined (a value missing, or all of them equal). A leg is `scale_`
 * dollars, in whole shares at the deciding close, sent when they change. A contract going flat is sent its zero
 * even on a day it has no bar; one that should hold a leg but has no bar keeps its position.
 */
struct CalendarSpread {
  // Keeps its own window and never calls ctx.bars(), so its runner keeps no bar history.
  static constexpr bool reads_bar_history = false;

  struct Params {
    std::vector<InstrumentId> contracts_; // in maturity order
    std::map<std::chrono::system_clock::time_point, std::vector<int>> schedule_; // -1, 0 or 1 a contract, by day
    std::size_t lookback_{36}; // the rounded half-life of gamma in the book
    double scale_{100000}; // dollars a leg
    std::string tag_{"calendar-spread"};
  };

  Params params_;
  std::vector<double> gamma_; // carried forward
  std::vector<std::int64_t> held_; // the last target sent, a contract

  /**
   * @brief The roll return of one day's prices, NaN where it is not defined.
   * @param prices The day's closes in maturity order, NaN where a contract has none.
   * @return `-12` times the least-squares slope of the first five priced contracts' log prices on `1, ..., 5`, or
   *   NaN when fewer than five are priced or the first five are not consecutive.
   */
  static double gamma(const std::vector<double>& prices) {
    std::size_t first = prices.size();
    std::size_t priced = 0;
    for (std::size_t c = 0; c < prices.size() && priced < 5; ++c) {
      if (!std::isfinite(prices[c])) {
        continue;
      }
      if (priced == 0) {
        first = c;
      } else if (c != first + priced) {
        return std::numeric_limits<double>::quiet_NaN(); // a gap among the first five
      }
      ++priced;
    }
    if (priced < 5) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    double mean = 0;
    for (std::size_t i = 0; i < 5; ++i) {
      mean += std::log(prices[first + i]);
    }
    mean /= 5.0;
    double slope = 0;
    for (std::size_t i = 0; i < 5; ++i) {
      slope += (static_cast<double>(i) - 2.0) * (std::log(prices[first + i]) - mean);
    }
    return -12.0 * slope / 10.0;
  }

  /**
   * @brief The z-score of the last of `count` values over all of them, with the sample deviation.
   * @param values The window, oldest first.
   * @param count The window's length, at least 2.
   * @return The z-score, or NaN when a value is not finite or all of them are equal (the book's 0/0).
   */
  static double zscore(const double* values, std::size_t count) {
    Eigen::Map<const Eigen::VectorXd> window(values, static_cast<Eigen::Index>(count));
    if (!window.allFinite() || window.maxCoeff() == window.minCoeff()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double mean = window.mean();
    const double sd = (window.array() - mean).matrix().norm() / std::sqrt(static_cast<double>(count) - 1.0);
    return (window[window.size() - 1] - mean) / sd;
  }

  /**
   * @brief A contract's unit leg on a day.
   * @param scheduled The schedule's leg: `-1` near, `+1` far, `0` neither.
   * @param z The day's z-score of gamma.
   * @return `0` when `z` is NaN, the scheduled leg reversed when `z` is positive, the scheduled leg otherwise.
   */
  static int signed_leg(int scheduled, double z) {
    if (std::isnan(z)) {
      return 0;
    }
    return z > 0 ? -scheduled : scheduled;
  }

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    const auto count = params_.contracts_.size();
    held_.resize(count, 0);
    std::vector<double> prices(count, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t c = 0; c < count; ++c) {
      if (const auto* bar = slice.find(params_.contracts_[c])) {
        prices[c] = analytics::to_scalar(bar->bar_.close_);
      }
    }
    const double today = gamma(prices);
    gamma_.push_back(std::isfinite(today) || gamma_.empty() ? today : gamma_.back());
    const double z = params_.lookback_ >= 2 && gamma_.size() >= params_.lookback_ ?
      zscore(gamma_.data() + gamma_.size() - params_.lookback_, params_.lookback_) :
      std::numeric_limits<double>::quiet_NaN();
    const auto row = params_.schedule_.find(slice.period_end_);
    for (std::size_t c = 0; c < count; ++c) {
      const int scheduled = row != params_.schedule_.end() && c < row->second.size() ? row->second[c] : 0;
      const int leg = signed_leg(scheduled, z);
      if (leg != 0 && !std::isfinite(prices[c])) {
        continue; // a leg cannot be sized without the day's close
      }
      // A flat leg needs no price: an exit is stated even on a day the contract has no bar.
      const auto quantity =
        leg == 0 ? std::int64_t{0} : static_cast<std::int64_t>(std::llround(leg * params_.scale_ / prices[c]));
      if (quantity == held_[c]) {
        continue; // only changes are sent
      }
      held_[c] = quantity;
      TargetPosition target;
      target.instrument_ = params_.contracts_[c];
      target.tag_ = params_.tag_;
      target.target_quantity_ = Decimal64(held_[c], 0);
      ctx.submit(target);
    }
  }
};

} // namespace reversion
} // namespace strategy_replications
