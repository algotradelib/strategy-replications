#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>

#include "../statistics/kalman_filter.hpp"
#include "../utils/target.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

namespace strategy_replications {

namespace math = algotradelib::math;
namespace analytics = algotradelib::analytics;

using algotradelib::Decimal64;
using algotradelib::Instrument;
using algotradelib::InstrumentId;
// using algotradelib::strategy::BarEvent;
using algotradelib::strategy::BarSlice;

namespace reversion {

/**
 * @brief Kalman Filter Mean Reversion Strategy
 *
 * Pair trading in Example 3.3
 * 
 */
struct KalmanReversion {
  struct Params {
    InstrumentId instrument_y_; // EWC in the textbook
    InstrumentId instrument_x_; // EWA in the textbook
    math::Scalar delta_{.0001};
    math::Scalar V_e_{.001};
    Decimal64 quantity_;
    std::int64_t scale_{1000}; // units * scale
    std::string tag_{"kalman-reversion"};
  };

  Params params_;
  bool units_long_{false};
  bool units_short_{false};
  statistics::KalmanFilter kf_;

  template <class Ctx>
  void on_start(Ctx&) {
    kf_.init(params_.delta_, params_.V_e_);
  }

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    const auto* bar_y = slice.find(params_.instrument_y_);
    const auto* bar_x = slice.find(params_.instrument_x_);
    if (bar_y == nullptr || bar_x == nullptr) {
      return;
    }
    kf_.forecast(analytics::to_scalar(bar_y->bar_.close_), analytics::to_scalar(bar_x->bar_.close_));
    math::Scalar resid = kf_.measurement_resid();
    math::Scalar sqrt_q = kf_.measurement_sd();
    math::Scalar hedge_ratio = kf_.hedge_ratio();
    const auto held = ctx.portfolio().net_quantity_of(params_.instrument_y_);
    if (!held) {
      return;
    }
    if (resid < -sqrt_q) {
      units_long_ = true;
    } else if (resid > -sqrt_q) {
      units_long_ = false;
    }
    if (resid > sqrt_q) {
      units_short_ = true;
    } else if (resid < sqrt_q) {
      units_short_ = false;
    }
    std::int64_t units = units_long_ - units_short_;
    utils::hold(ctx, params_.instrument_y_, units * params_.scale_, params_.tag_);
    utils::hold(ctx, params_.instrument_x_, std::llround(-hedge_ratio * units * params_.scale_), params_.tag_);
  }
};

} // namespace reversion
} // namespace strategy_replications