#pragma once

#include <algotradelib/analytics>
#include <algotradelib/strategy>
#include "../statistics/johansen.hpp"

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
 * @brief Linear mean reversion on a portfolio whose weights are refitted every day
 *
 * Example 5.1, as `AUDCAD_unequal.m` times it: on day `t` (counting the days every instrument has a bar), the
 * weights `w` are the first Johansen eigenvector of days `[t - train_, t)`, and the strategy holds minus the
 * z-score of today's portfolio value over days `[t - lookback_ + 1, t]`, all valued at `w` (sample deviation);
 * the target is `-z * w[i] * scale_` whole shares of instrument `i`, from today's close, none while the window's
 * values are all equal. The first target is on day `train_`.
 */
struct RollingJohansen {
  // Keeps its own window and never calls ctx.bars(), so its runner keeps no bar history.
  static constexpr bool reads_bar_history = false;

  struct Params {
    std::vector<InstrumentId> instruments_;
    std::size_t train_{250};
    std::size_t lookback_{20};
    double scale_{100000}; // shares per unit of weight
    std::string tag_{"rolling-johansen"};
  };

  Params params_;
  std::vector<std::vector<double>> rows_; // closes on the days every instrument has a bar

  template <class Ctx>
  void on_bars(Ctx& ctx, const BarSlice& slice) {
    const auto count = params_.instruments_.size();
    if (count == 0 || params_.lookback_ < 2 || params_.train_ < params_.lookback_) {
      return;
    }
    std::vector<double> row(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto* bar = slice.find(params_.instruments_[i]);
      if (bar == nullptr) {
        return; // a day missing a leg is not a row
      }
      row[i] = analytics::to_scalar(bar->bar_.close_);
    }
    rows_.push_back(std::move(row));
    const auto today = rows_.size() - 1;
    if (today < params_.train_) {
      return; // warm-up: the training window ends yesterday
    }
    const auto columns = static_cast<Eigen::Index>(count);
    Eigen::MatrixXd train(static_cast<Eigen::Index>(params_.train_), columns);
    for (std::size_t r = 0; r < params_.train_; ++r) {
      train.row(static_cast<Eigen::Index>(r)) =
        Eigen::Map<const Eigen::RowVectorXd>(rows_[today - params_.train_ + r].data(), columns);
    }
    const Eigen::VectorXd weights = statistics::johansen(train).eigenvectors_.col(0);
    Eigen::VectorXd values(static_cast<Eigen::Index>(params_.lookback_));
    for (std::size_t r = 0; r < params_.lookback_; ++r) {
      const auto& at = rows_[today + 1 - params_.lookback_ + r];
      values[static_cast<Eigen::Index>(r)] = Eigen::Map<const Eigen::VectorXd>(at.data(), columns).dot(weights);
    }
    const double mean = values.mean();
    const double sd = (values.array() - mean).matrix().norm() / std::sqrt(params_.lookback_ - 1.0);
    // A constant window has no z-score (the book's 0/0): nothing is held that day.
    const bool constant = values.maxCoeff() == values.minCoeff();
    const double units = constant ? 0.0 : -(values[values.size() - 1] - mean) / sd;
    for (std::size_t i = 0; i < count; ++i) {
      TargetPosition target;
      target.instrument_ = params_.instruments_[i];
      target.tag_ = params_.tag_;
      target.target_quantity_ = Decimal64(
        static_cast<std::int64_t>(std::llround(units * weights[static_cast<Eigen::Index>(i)] * params_.scale_)), 0
      );
      ctx.submit(target);
    }
  }
};

} // namespace reversion
} // namespace strategy_replications
