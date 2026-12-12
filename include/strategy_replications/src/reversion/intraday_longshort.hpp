#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>

#include "../utils/session_handlers.hpp"
#include "../utils/target.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strategy_replications {

namespace analytics = algotradelib::analytics;

using algotradelib::InstrumentId;
using algotradelib::strategy::BarSlice;

namespace reversion {

/**
 * @brief Intraday Long-Short Model
 * 
 * Example 4.4
 * 
 */
struct IntradayLongShort : utils::SessionHandlers<IntradayLongShort> {
  static constexpr bool reads_bar_history = false;

  struct Params {
    std::vector<InstrumentId> universe_;
    double capital_{1000000000};
    std::string tag_{"intraday-long-short"};
  };

  Params params_;
  int num_asset_, count_{0};
  Eigen::ArrayXd open_, close_, pct_change_, weights_;

  void init() {
    num_asset_ = params_.universe_.size();
    open_.setZero(num_asset_);
    close_.setZero(num_asset_);
    pct_change_.setZero(num_asset_);
    weights_.setZero(num_asset_);
  }

  template <class Ctx>
  void on_open(Ctx& ctx, const BarSlice& slice) {
    for (int i = 0; i < num_asset_; ++i) {
      if (const auto* bar = slice.find(params_.universe_[i])) {
        open_[i] = analytics::to_scalar(*bar->bar_.open_);
      }
    }
    ++count_;
    if (count_ == 1) {
      return;
    }
    pct_change_ = open_ / close_ - 1;
    const auto& is_finite = pct_change_.isFinite();
    double ret_mean = is_finite.select(pct_change_, 0.0).sum() / is_finite.count();
    weights_ = -(pct_change_ - ret_mean);
    weights_ /= weights_.isFinite().select(weights_, 0.0).abs().sum();
    Eigen::Array<std::int64_t, Eigen::Dynamic, 1> target =
      (open_.isFinite() && open_ > 0).select(weights_ / open_, 0.0).unaryExpr([this](double x) {
        return static_cast<std::int64_t>(std::llround(x * params_.capital_));
      });
    for (int i = 0; i < num_asset_; ++i) {
      utils::hold(ctx, params_.universe_[i], target[i], params_.tag_);
    }
  }

  template <class Ctx>
  void on_close(Ctx& ctx, const BarSlice& slice) {
    for (const auto& instrument : params_.universe_) {
      utils::hold(ctx, instrument, 0, params_.tag_);
    }
    for (int i = 0; i < num_asset_; ++i) {
      if (const auto* bar = slice.find(params_.universe_[i])) {
        close_[i] = analytics::to_scalar(bar->bar_.close_);
      }
    }
  }

  template <class Ctx>
  void on_start(Ctx&) {
    init();
  }
};

} // namespace reversion

} // namespace strategy_replications