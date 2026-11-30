#pragma once

#include <algotradelib/core>
#include "algotradelib/src/core/types.hpp"

#include <chrono>
#include <cstdio>
#include <string>

namespace strategy_replications {

namespace atl = algotradelib;

using atl::Bar;
using atl::BarInterval;
using atl::BarStamp;
using atl::Country;
using atl::Currency;
using atl::Decimal64;
using atl::Instrument;
using atl::InstrumentId;
using atl::PriceRule;
using atl::SecurityType;
using atl::Venue;

namespace utils {

// days_from_civil (https://howardhinnant.github.io/date_algorithms.html#days_from_civil)
inline std::chrono::system_clock::time_point days_from_civil(int yyyymmdd) {
  int y = yyyymmdd / 10000, m = yyyymmdd / 100 % 100, d = yyyymmdd % 100;
  y -= m <= 2;
  const int era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = static_cast<unsigned>(y - era * 400);
  const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return std::chrono::system_clock::time_point{} +
    std::chrono::hours(24 * (era * 146097L + static_cast<long>(doe) - 719468L));
}

/**
 * @brief The UTC date of an instant, by civil_from_days (https://howardhinnant.github.io/date_algorithms.html).
 * @param at The instant.
 * @return The date, yyyymmdd.
 */
inline int yyyymmdd(std::chrono::system_clock::time_point at) {
  long z = static_cast<long>(std::chrono::duration_cast<std::chrono::hours>(at.time_since_epoch()).count() / 24);
  z += 719468;
  const long era = (z >= 0 ? z : z - 146096) / 146097;
  const unsigned doe = static_cast<unsigned>(z - era * 146097);
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  const int d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
  const int m = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
  const int y = static_cast<int>(yoe) + static_cast<int>(era) * 400 + (m <= 2);
  return y * 10000 + m * 100 + d;
}

/**
 * @brief Writes a date as text.
 * @param yyyymmdd The date.
 * @return The date as yyyy-mm-dd.
 */
inline std::string date_text(int yyyymmdd) {
  char text[16];
  std::snprintf(text, sizeof(text), "%04d-%02d-%02d", yyyymmdd / 10000, yyyymmdd / 100 % 100, yyyymmdd % 100);
  return text;
}

inline InstrumentId id_of(const std::string& name) {
  return InstrumentId{atl::Country::US, atl::Venue::COMBINED, name};
}

inline Instrument reference(const std::string& name) {
  Instrument instrument;
  instrument.id_ = id_of(name);
  instrument.name_ = name;
  instrument.type_ = SecurityType::STOCK;
  instrument.currency_ = Currency{"USD"};
  instrument.lot_size_ = Decimal64::parse("1");
  instrument.price_rule_ = PriceRule::unconstrained();
  return instrument;
}

inline Bar bar_of(int date, const std::string& close) {
  Bar bar;
  bar.timestamp_ = days_from_civil(date);
  bar.open_ = bar.high_ = bar.low_ = bar.close_ = Decimal64::parse(close);
  bar.volume_ = Decimal64::parse("100000");
  return bar;
}

} // namespace utils
} // namespace strategy_replications