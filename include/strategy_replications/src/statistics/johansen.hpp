#pragma once

#include <algotradelib/math>
#include "./ols.hpp"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strategy_replications {
namespace statistics {

/** @brief The Johansen test with a constant and one lagged difference: eigenvalues, eigenvectors and trace statistics. */
struct JohansenResult {
  Eigen::VectorXd eigenvalues_; // descending
  Eigen::MatrixXd eigenvectors_; // columns, normalized v' S_kk v = 1, first column's first entry positive
  Eigen::VectorXd trace_; // statsmodels' lr1: the trace statistic for rank r = 0, ..., n - 1
  Eigen::MatrixXd trace_critical_; // statsmodels' cvt: rows r, columns 90 %, 95 %, 99 %; NaN beyond six series
};

namespace detail {

inline Eigen::MatrixXd demean(const Eigen::MatrixXd& x) {
  return x.rowwise() - x.colwise().mean();
}

inline Eigen::MatrixXd residual(const Eigen::MatrixXd& y, const Eigen::MatrixXd& z) {
  return y - z * z.colPivHouseholderQr().solve(y);
}

/**
 * @brief Osterwald-Lenum's trace critical values for `det_order = 0` (statsmodels' `c_sjt`).
 * @return Rows for n - r = 1, ..., 6 series; columns 90 %, 95 %, 99 %.
 */
inline const std::array<std::array<double, 3>, 6>& trace_table() {
  static const std::array<std::array<double, 3>, 6> table{{
    {2.7055, 3.8415, 6.6349},
    {13.4294, 15.4943, 19.9349},
    {27.0669, 29.7961, 35.4628},
    {44.4929, 47.8545, 54.6815},
    {65.8202, 69.8189, 77.8202},
    {91.109, 95.7542, 104.9637},
  }};
  return table;
}

} // namespace detail

/**
 * @brief The Johansen test as `statsmodels.tsa.vector_ar.vecm.coint_johansen(x, 0, 1)` computes it
 *   (`det_order = 0`, `k_ar_diff = 1`), the eigenvectors' sign included.
 * @param x Observations in rows, series in columns.
 * @return The eigenvalues, descending, the eigenvectors in the same order, the trace statistics and their
 *   critical values (tabulated for up to six series).
 */
inline JohansenResult johansen(const Eigen::MatrixXd& x) {
  const Eigen::Index n = x.rows();
  if (x.cols() < 1 || n < 4) {
    throw std::invalid_argument("johansen: at least one series and four rows");
  }
  const Eigen::MatrixXd level = detail::demean(x);
  const Eigen::MatrixXd dx = level.bottomRows(n - 1) - level.topRows(n - 1);
  const Eigen::MatrixXd z = detail::demean(dx.topRows(n - 2));
  const Eigen::MatrixXd r0 = detail::residual(detail::demean(dx.bottomRows(n - 2)), z);
  const Eigen::MatrixXd rk = detail::residual(detail::demean(level.middleRows(1, n - 2)), z);
  const double t = static_cast<double>(n - 2);
  const Eigen::MatrixXd skk = rk.transpose() * rk / t;
  const Eigen::MatrixXd sk0 = rk.transpose() * r0 / t;
  const Eigen::MatrixXd s00 = r0.transpose() * r0 / t;
  const Eigen::MatrixXd sig = sk0 * s00.ldlt().solve(sk0.transpose());
  const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(sig, skk);
  JohansenResult result;
  result.eigenvalues_ = solver.eigenvalues().reverse();
  result.eigenvectors_ = solver.eigenvectors().rowwise().reverse();
  if (result.eigenvectors_(0, 0) < 0) {
    result.eigenvectors_ = -result.eigenvectors_;
  }
  const Eigen::Index k = x.cols();
  result.trace_.resize(k);
  result.trace_critical_.setConstant(k, 3, std::numeric_limits<double>::quiet_NaN());
  for (Eigen::Index r = 0; r < k; ++r) {
    result.trace_[r] = -t * (1.0 - result.eigenvalues_.tail(k - r).array()).log().sum();
    if (k - r <= 6) {
      for (Eigen::Index c = 0; c < 3; ++c) {
        result.trace_critical_(r, c) = detail::trace_table()[k - r - 1][c];
      }
    }
  }
  return result;
}

/**
 * @brief The half-life of mean reversion: `-log 2 / b` from the regression `dy ~ a + b y_{t-1}`.
 * @param y The series.
 * @return The half-life, in observations.
 */
inline double half_life(const Eigen::VectorXd& y) {
  const Eigen::Index n = y.size();
  Eigen::MatrixXd design(n - 1, 2);
  design << Eigen::VectorXd::Ones(n - 1), y.head(n - 1);
  const Eigen::VectorXd dy = y.tail(n - 1) - y.head(n - 1);
  return -std::log(2.0) / fit_ols<Eigen::VectorXd, OlsAlgo::QR>(dy, design)[1];
}

} // namespace statistics
} // namespace strategy_replications
