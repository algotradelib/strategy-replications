#pragma once

#include <algotradelib/strategy>

#include <stdexcept>

namespace strategy_replications {
namespace utils {

/**
 * @brief Calls an intraday strategy's `on_open` and `on_close` on the bars that open and close each session
 *
 * The two must be different bars: an entry cannot fill before an exit stated on the same one.
 */
template <class Strategy>
struct SessionHandlers {
  algotradelib::strategy::SessionEdges edges_;

  template <class Ctx>
  void on_bars(Ctx& ctx, const algotradelib::strategy::BarSlice& slice) {
    const auto edge = edges_.next(slice.bars_.front(), ctx.session());
    if (edge.opens_ && edge.closes_) {
      throw std::runtime_error("An intraday strategy needs one bar at the open and another at the close of each day");
    }
    auto& strategy = static_cast<Strategy&>(*this);
    if (edge.opens_) {
      strategy.on_open(ctx, slice);
    } else if (edge.closes_) {
      strategy.on_close(ctx, slice);
    }
  }
};

} // namespace utils
} // namespace strategy_replications
