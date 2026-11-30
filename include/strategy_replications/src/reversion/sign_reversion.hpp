#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <string>

namespace strategy_replications {

namespace analytics = algotradelib::analytics;

using algotradelib::Decimal64;
using algotradelib::InstrumentId;
using algotradelib::strategy::BarSlice;
using algotradelib::strategy::TargetPosition;

namespace reversion {

/**
 * @brief Minus the sign of one instrument's z-score
 *
 * Example 5.2, `AUDCAD_daily.m`: `z` is the close's distance from the mean of its last `lookback_` closes in their
 * sample deviation, and the target is `-sign(z) * scale_` shares from that close (none while the closes are all
 * equal).
 */
struct SignReversion {
  // Keeps its own window and never calls ctx.bars(), so its runner keeps no bar history.
  static constexpr bool reads_bar_history = false;

  struct Params {
    InstrumentId instrument_;
    std::size_t lookback_{20};
    std::int64_t scale_{100000}; // shares per unit
    std::string tag_{"sign-reversion"};
  };

  Params params_;
  std::deque<double> closes_;

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    const auto* bar = slice.find(params_.instrument_);
    if (bar == nullptr || params_.lookback_ < 2) {
      return;
    }
    closes_.push_back(analytics::to_scalar(bar->bar_.close_));
    if (closes_.size() > params_.lookback_) {
      closes_.pop_front();
    }
    if (closes_.size() < params_.lookback_) {
      return; // warm-up
    }
    double mean = 0;
    for (const double close : closes_) {
      mean += close;
    }
    mean /= static_cast<double>(params_.lookback_);
    double squares = 0;
    for (const double close : closes_) {
      squares += (close - mean) * (close - mean);
    }
    const double sd = std::sqrt(squares / (static_cast<double>(params_.lookback_) - 1.0));
    const auto [low, high] = std::minmax_element(closes_.begin(), closes_.end());
    // A constant window has no z-score (the book's 0/0 and sign(NaN)): nothing is held that day.
    const double z = *low == *high ? 0.0 : (closes_.back() - mean) / sd;
    const std::int64_t units = z > 0 ? -1 : z < 0 ? 1 : 0;
    TargetPosition target;
    target.instrument_ = params_.instrument_;
    target.tag_ = params_.tag_;
    target.target_quantity_ = Decimal64(units * params_.scale_, 0);
    ctx.submit(target);
  }
};

} // namespace reversion
} // namespace strategy_replications
