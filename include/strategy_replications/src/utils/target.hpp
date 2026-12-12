#pragma once

#include <algotradelib/strategy>

#include <cstdint>
#include <string>

namespace strategy_replications {
namespace utils {

// Asks for a position of `quantity` units; only the difference from what is held is ordered.
template <class Ctx>
void hold(Ctx& ctx, const algotradelib::InstrumentId& instrument, std::int64_t quantity, const std::string& tag) {
  algotradelib::strategy::TargetPosition target;
  target.instrument_ = instrument;
  target.tag_ = tag;
  target.target_quantity_ = algotradelib::Decimal64(quantity, 0);
  ctx.submit(target);
}

} // namespace utils
} // namespace strategy_replications
