#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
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
 * @brief Linear mean reversion on a portfolio's log market value
 *
 * Example 4.2: the value is `sum(weights_[i] * log close_i)`, and the strategy holds minus its z-score over
 * `lookback_` days (sample deviation) in units; a unit is `weights_[i] * scale_` dollars of instrument `i`, held
 * as whole shares at the deciding close, none while the window's values are all equal. A day missing any
 * instrument's bar makes no value and no target.
 */
struct LogPortfolioReversion {
  // Keeps its own window and never calls ctx.bars(), so its runner keeps no bar history.
  static constexpr bool reads_bar_history = false;

  struct Params {
    std::vector<InstrumentId> instruments_;
    std::vector<double> weights_; // the Johansen eigenvector of (the basket's log value, the ETF's) in the book
    std::size_t lookback_{5};
    double scale_{100000}; // dollars per unit of weight
    std::string tag_{"log-portfolio-reversion"};
  };

  Params params_;
  std::vector<double> value_;

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    const auto count = params_.instruments_.size();
    if (params_.lookback_ < 2 || count == 0 || params_.weights_.size() != count) {
      return;
    }
    std::vector<double> prices(count);
    double value = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto* bar = slice.find(params_.instruments_[i]);
      if (bar == nullptr) {
        return; // a day missing a leg is not a portfolio value
      }
      prices[i] = analytics::to_scalar(bar->bar_.close_);
      value += params_.weights_[i] * std::log(prices[i]);
    }
    value_.push_back(value);
    if (value_.size() < params_.lookback_) {
      return; // warm-up
    }
    Eigen::Map<const Eigen::VectorXd> window(value_.data() + value_.size() - params_.lookback_, params_.lookback_);
    const double mean = window.mean();
    const double sd = (window.array() - mean).matrix().norm() / std::sqrt(params_.lookback_ - 1.0);
    // A constant window has no z-score (the book's 0/0): nothing is held that day.
    const bool constant = window.maxCoeff() == window.minCoeff();
    const double units = constant ? 0.0 : -(window[params_.lookback_ - 1] - mean) / sd;
    for (std::size_t i = 0; i < count; ++i) {
      TargetPosition target;
      target.instrument_ = params_.instruments_[i];
      target.tag_ = params_.tag_;
      target.target_quantity_ =
        Decimal64(static_cast<std::int64_t>(std::llround(units * params_.weights_[i] * params_.scale_ / prices[i])), 0);
      ctx.submit(target);
    }
  }
};

} // namespace reversion
} // namespace strategy_replications
