#include <CLI/CLI.hpp>
#include <iostream>
#include <map>
#include <string>
#include "./buy_on_gap.hpp"
#include "./currencies_futures.hpp"
#include "./longshort.hpp"
#include "./momentum_intraday.hpp"
#include "./reversion.hpp"
#include "./reversion_intraday.hpp"
#include "./ts_mom.hpp"
#include "./xs_mom.hpp"

namespace {

enum class Strategy : int {
  JOHANSEN_LINEAR,
  LINEAR,
  LINEAR_LOG,
  LINEAR_LONGSHORT,
  LINEAR_LONGSHORT_VEC,
  INDEXARB,
  JOHANSEN_ROLLING,
  ROLLOVER,
  CALENDAR,
  RATIO,
  BOLLINGER,
  KALMAN,
  BUYONGAP,
  BUYONGAP_VEC,
  LONGSHORT,
  LONGSHORT_VEC,
  TSMOM,
  XSMOM,
  GAP,
  PEAD,
};

} // namespace

int main(int argc, char** argv) {
  CLI::App app{"Book examples"};
  Strategy strategy_tag;
  std::map<std::string, Strategy> strategy_map{
    {"linear", Strategy::LINEAR}, {"linear-log", Strategy::LINEAR_LOG},
    {"linear-longshort", Strategy::LINEAR_LONGSHORT}, {"linear-longshort-vec", Strategy::LINEAR_LONGSHORT_VEC},
    {"ratio", Strategy::RATIO}, {"bollinger", Strategy::BOLLINGER}, {"kalman", Strategy::KALMAN},
    {"bog", Strategy::BUYONGAP}, {"bog-vec", Strategy::BUYONGAP_VEC}, {"longshort", Strategy::LONGSHORT},
    {"longshort-vec", Strategy::LONGSHORT_VEC}, {"tsmom", Strategy::TSMOM},
    {"johansen-linear", Strategy::JOHANSEN_LINEAR}, {"xsmom", Strategy::XSMOM}, {"gap", Strategy::GAP},
    {"pead", Strategy::PEAD}, {"indexarb", Strategy::INDEXARB}, {"johansen-rolling", Strategy::JOHANSEN_ROLLING},
    {"rollover", Strategy::ROLLOVER}, {"calendar", Strategy::CALENDAR}
  };
  std::string path;
  // std::string y_name, x_name;
  std::vector<std::string> variables;
  bool shorts{true};
  strategy_replications::backtesting::Config options;
  app.add_option("-s,--strategy", strategy_tag, "The strategy name")
    ->required()
    ->transform(CLI::CheckedTransformer(strategy_map, CLI::ignore_case));
  app.add_option("-d, --data", path, "Path for the csv file")->required();
  // app.add_option("-y, --yname", y_name, "")->required();
  // app.add_option("-x, --xname", x_name, "")->required();
  app.add_option("--vars", variables, "Variables names, can specify 2 for pair trading {y, x}")
    ->delimiter(',')
    ->allow_extra_args(false);
  app.add_flag("!--no-shorts", shorts, "Do not use shorts if specified");
  app.add_option("--trace", options.trace_, "Write the strategy's dated targets to this csv (indexarb and chapter 5)");
  app.add_option("--fills", options.fills_, "Write the executions to this csv (indexarb and chapter 5)");
  CLI11_PARSE(app, argc, argv);
  options.shorts_ = shorts;
  switch (strategy_tag) {
    case Strategy::JOHANSEN_LINEAR:
      return strategy_replications::johansen_linear(path, variables, shorts);
    case Strategy::LINEAR:
      return strategy_replications::linear<strategy_replications::reversion::LinearSpread::PRICE>(
        path, variables, shorts
      );
    case Strategy::LINEAR_LOG:
      return strategy_replications::linear<strategy_replications::reversion::LinearSpread::LOG>(
        path, variables, shorts
      );
    case Strategy::LINEAR_LONGSHORT:
      return strategy_replications::longshort_daily(path, shorts);
    case Strategy::LINEAR_LONGSHORT_VEC:
      return strategy_replications::longshort<strategy_replications::LongshortFrequency::DAILY>(path);
    case Strategy::INDEXARB:
      return strategy_replications::indexarb(path, options);
    case Strategy::JOHANSEN_ROLLING:
      return strategy_replications::johansen_rolling(path, options);
    case Strategy::ROLLOVER:
      return strategy_replications::rollover(path, options);
    case Strategy::CALENDAR:
      return strategy_replications::calendar(path, options);
    case Strategy::RATIO:
      return strategy_replications::linear<strategy_replications::reversion::LinearSpread::RATIO>(
        path, variables, shorts
      );
    case Strategy::BOLLINGER:
      return strategy_replications::bollinger(path, variables, shorts);
    case Strategy::KALMAN:
      return strategy_replications::kalman(path, variables, shorts);
    case Strategy::BUYONGAP:
      return strategy_replications::buy_on_gap(path, shorts);
    case Strategy::BUYONGAP_VEC:
      return strategy_replications::bog_vectorized(path);
    case Strategy::LONGSHORT:
      return strategy_replications::longshort_intraday(path, shorts);
    case Strategy::LONGSHORT_VEC:
      return strategy_replications::longshort<strategy_replications::LongshortFrequency::INTRADAY>(path);
    case Strategy::TSMOM:
      return strategy_replications::ts_mom(path, variables, shorts);
    case Strategy::XSMOM:
      return strategy_replications::xs_mom(path, shorts);
    case Strategy::GAP:
      return strategy_replications::opening_gap(path, shorts);
    case Strategy::PEAD:
      return strategy_replications::pead(path, shorts);
  }
  return 0;
}
