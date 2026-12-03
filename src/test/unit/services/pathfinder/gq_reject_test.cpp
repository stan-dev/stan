#include <stan/callbacks/json_writer.hpp>
#include <stan/callbacks/stream_writer.hpp>
#include <stan/io/array_var_context.hpp>
#include <stan/services/pathfinder/multi.hpp>
#include <test/test-models/good/services/pathfinder_gq_reject.hpp>
#include <test/unit/services/instrumented_callbacks.hpp>
#include <test/unit/services/pathfinder/util.hpp>
#include <test/unit/services/util.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

// Locally tests can use threads but for jenkins we should just use 1 thread
#ifdef LOCAL_THREADS_TEST
auto&& threadpool_init = stan::math::init_threadpool_tbb(LOCAL_THREADS_TEST);
#else
auto&& threadpool_init = stan::math::init_threadpool_tbb(1);
#endif

/*
 * Tests for stan-dev/stan#3463. The model rejects in generated quantities
 * when x > threshold. As in MCMC, a failed draw is still written, with NaN
 * for its generated quantities, and no draw is written twice.
 */
namespace {

stan::io::array_var_context scalar_context(const std::string& name,
                                           double value) {
  std::vector<std::string> names{name};
  std::vector<double> values{value};
  std::vector<std::vector<size_t>> dims{std::vector<size_t>{}};
  return stan::io::array_var_context(names, values, dims);
}

/*
 * Checks every row: rows with x > threshold have NaN y, and the other rows
 * have y == x. Also checks that no draw is written twice and that at least
 * one draw failed, so the test covers the failure case.
 */
void check_rows(const Eigen::MatrixXd& draws, double threshold) {
  constexpr Eigen::Index x_col = 3;
  constexpr Eigen::Index y_col = 4;
  std::set<double> unique_x;
  int num_failed = 0;
  for (Eigen::Index i = 0; i < draws.rows(); ++i) {
    const double x = draws(i, x_col);
    const double y = draws(i, y_col);
    EXPECT_FALSE(std::isnan(x)) << "row " << i;
    if (x > threshold) {
      EXPECT_TRUE(std::isnan(y)) << "row " << i;
      ++num_failed;
    } else {
      EXPECT_EQ(y, x) << "row " << i;
    }
    unique_x.insert(x);
  }
  EXPECT_EQ(static_cast<Eigen::Index>(unique_x.size()), draws.rows())
      << "a draw was written more than once";
  EXPECT_GT(num_failed, 0) << "no draw failed, so the test checks nothing";
}

}  // namespace

class ServicesPathfinderGQReject : public testing::Test {
 public:
  ServicesPathfinderGQReject()
      : init(init_ss),
        diagnostics(
            std::unique_ptr<std::stringstream, stan::test::deleter_noop>(
                &diagnostic_ss)),
        logger(std::make_unique<std::stringstream>()) {}

  std::string log() const { return logger.log_->str(); }

  std::stringstream init_ss, diagnostic_ss, model_ss;
  stan::callbacks::stream_writer init;
  stan::test::in_memory_writer parameter;
  stan::callbacks::json_writer<std::stringstream, stan::test::deleter_noop>
      diagnostics;
  stan::test::test_logger<std::stringstream> logger;

  // About 16% of draws from a standard normal are above 1
  static constexpr double threshold = 1.0;
  static constexpr unsigned int seed = 321;
  static constexpr unsigned int stride_id = 1;
  static constexpr double init_radius = 2;
  static constexpr int history_size = 5;
  static constexpr double init_alpha = 1e-3;
  static constexpr double tol_obj = 1e-12;
  static constexpr double tol_rel_obj = 1e4;
  static constexpr double tol_grad = 1e-8;
  static constexpr double tol_rel_grad = 1e7;
  static constexpr double tol_param = 1e-8;
  static constexpr int num_iterations = 1000;
  static constexpr bool save_iterations = false;
  static constexpr int refresh = 0;
};

// The settings from the issue. Before the fix, the first failure after the
// 25 ELBO draws made Pathfinder write the ELBO draws a second time.
TEST_F(ServicesPathfinderGQReject, single) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  auto data = scalar_context("threshold", threshold);
  stan_model model(data, 0, &model_ss);
  auto init_context = scalar_context("x", 2.0);
  stan::test::mock_callback callback;
  int rc = stan::services::pathfinder::pathfinder_lbfgs_single(
      model, init_context, seed, stride_id, init_radius, history_size,
      init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param,
      num_iterations, num_elbo_draws, num_draws, save_iterations, refresh,
      callback, logger, init, parameter, diagnostics);
  ASSERT_EQ(rc, 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_draws);
  check_rows(draws, threshold);
  EXPECT_NE(log().find("generated quantities failed"), std::string::npos)
      << log();
  EXPECT_EQ(log().find("Returning the approximate samples"), std::string::npos)
      << log();
}

// Without PSIS resampling, each path writes its draws through the
// single-path code.
TEST_F(ServicesPathfinderGQReject, multi_no_psis) {
  constexpr int num_paths = 4;
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 100;
  constexpr int num_multi_draws = 100;
  constexpr bool calculate_lp = true;
  constexpr bool resample = false;
  auto data = scalar_context("threshold", threshold);
  stan_model model(data, 0, &model_ss);
  std::vector<std::unique_ptr<stan::io::array_var_context>> inits;
  for (int i = 0; i < num_paths; ++i) {
    inits.emplace_back(std::make_unique<stan::io::array_var_context>(
        scalar_context("x", 2.0)));
  }
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  std::vector<stan::callbacks::json_writer<std::stringstream>>
      single_diagnostics(num_paths);
  stan::test::mock_callback callback;
  int rc = stan::services::pathfinder::pathfinder_lbfgs_multi(
      model, inits, seed, stride_id, init_radius, history_size, init_alpha,
      tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param, num_iterations,
      num_elbo_draws, num_draws, num_multi_draws, num_paths, save_iterations,
      refresh, callback, logger,
      std::vector<stan::callbacks::stream_writer>(num_paths, init),
      single_writers, single_diagnostics, parameter, diagnostics, calculate_lp,
      resample);
  ASSERT_EQ(rc, 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_paths * num_draws);
  check_rows(draws, threshold);
}
