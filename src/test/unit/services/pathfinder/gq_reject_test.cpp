#include <stan/callbacks/json_writer.hpp>
#include <stan/callbacks/stream_writer.hpp>
#include <stan/io/array_var_context.hpp>
#include <stan/services/pathfinder/multi.hpp>
#include <test/test-models/good/services/pathfinder_gq_reject.hpp>
#include <test/unit/services/instrumented_callbacks.hpp>
#include <test/unit/services/util.hpp>
#include <test/unit/services/pathfinder/util.hpp>
#include <gtest/gtest.h>
#include <cmath>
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
 * whenever x > threshold. A draw that fails there must still be written once,
 * with its parameter values and NaN for y, and no draw may be written twice.
 */
namespace {

constexpr Eigen::Index x_col = 3;
constexpr Eigen::Index y_col = 4;

stan::io::array_var_context scalar_context(const std::string& name,
                                           double value) {
  std::vector<std::string> names_r{name};
  std::vector<double> values_r{value};
  std::vector<std::vector<size_t>> dims_r{std::vector<size_t>{}};
  return stan::io::array_var_context(names_r, values_r, dims_r);
}

/*
 * Checks every row: x is set, y is NaN when generated quantities rejected
 * (x > threshold) and equals x otherwise. Returns the number of rejected rows.
 */
Eigen::Index check_rows(const Eigen::MatrixXd& draws, double threshold,
                        bool expect_unique) {
  std::set<double> seen_x;
  Eigen::Index num_rejected = 0;
  for (Eigen::Index i = 0; i < draws.rows(); ++i) {
    const double x = draws(i, x_col);
    const double y = draws(i, y_col);
    EXPECT_FALSE(std::isnan(x)) << "row " << i;
    if (x > threshold) {
      ++num_rejected;
      EXPECT_TRUE(std::isnan(y)) << "row " << i << " x = " << x;
    } else {
      EXPECT_EQ(y, x) << "row " << i;
    }
    seen_x.insert(x);
  }
  if (expect_unique) {
    EXPECT_EQ(static_cast<Eigen::Index>(seen_x.size()), draws.rows())
        << "duplicate draws were written";
  }
  return num_rejected;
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

  int run_single(double threshold, int num_elbo_draws, int num_draws) {
    auto data = scalar_context("threshold", threshold);
    stan_model model(data, 0, &model_ss);
    auto init_context = scalar_context("x", 2.0);
    stan::test::mock_callback callback;
    return stan::services::pathfinder::pathfinder_lbfgs_single(
        model, init_context, seed, stride_id, init_radius, history_size,
        init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param,
        num_iterations, num_elbo_draws, num_draws, save_iterations, refresh,
        callback, logger, init, parameter, diagnostics);
  }

  template <typename SingleWriter>
  int run_multi(double threshold, std::vector<SingleWriter>& single_writers,
                bool resample) {
    auto data = scalar_context("threshold", threshold);
    stan_model model(data, 0, &model_ss);
    std::vector<std::unique_ptr<stan::io::array_var_context>> inits;
    for (int i = 0; i < num_paths; ++i) {
      inits.emplace_back(std::make_unique<stan::io::array_var_context>(
          scalar_context("x", 2.0)));
    }
    std::vector<stan::callbacks::json_writer<std::stringstream>>
        single_diagnostics(num_paths);
    stan::test::mock_callback callback;
    return stan::services::pathfinder::pathfinder_lbfgs_multi(
        model, inits, seed, stride_id, init_radius, history_size, init_alpha,
        tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param, num_iterations,
        multi_num_elbo_draws, multi_num_draws, num_multi_draws, num_paths,
        save_iterations, refresh, callback, logger,
        std::vector<stan::callbacks::stream_writer>(num_paths, init),
        single_writers, single_diagnostics, parameter, diagnostics,
        calculate_lp, resample);
  }

  std::string log() const { return logger.log_->str(); }

  std::stringstream init_ss, diagnostic_ss, model_ss;
  stan::callbacks::stream_writer init;
  stan::test::in_memory_writer parameter;
  stan::callbacks::json_writer<std::stringstream, stan::test::deleter_noop>
      diagnostics;
  stan::test::test_logger<std::stringstream> logger;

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
  static constexpr bool calculate_lp = true;
  static constexpr int num_paths = 4;
  static constexpr int multi_num_elbo_draws = 25;
  static constexpr int multi_num_draws = 100;
  static constexpr int num_multi_draws = 200;
};

// The case from the issue: the ELBO draws are written first and then the
// extra draws. Before the fix, the first failure in the extra draws rewrote
// the ELBO draws, giving 25 duplicated rows.
TEST_F(ServicesPathfinderGQReject, single_some_fail_more_draws_than_elbo) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  ASSERT_EQ(run_single(0.0, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_draws);
  const Eigen::Index num_rejected = check_rows(draws, 0.0, true);
  // Failures must hit both the reused ELBO draws and the extra draws.
  EXPECT_GT(check_rows(draws.topRows(num_elbo_draws), 0.0, true), 0);
  EXPECT_GT(check_rows(draws.bottomRows(num_draws - num_elbo_draws), 0.0, true),
            0);
  EXPECT_NE(log().find(std::to_string(num_rejected) + " of "
                       + std::to_string(num_draws) + " draws failed"),
            std::string::npos)
      << log();
  EXPECT_EQ(log().find("Returning the approximate samples"), std::string::npos);
}

// num_draws <= num_elbo_draws writes only ELBO draws. This branch had no
// exception handling before the fix.
TEST_F(ServicesPathfinderGQReject, single_some_fail_fewer_draws_than_elbo) {
  constexpr int num_elbo_draws = 50;
  constexpr int num_draws = 25;
  ASSERT_EQ(run_single(0.0, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_draws);
  const Eigen::Index num_rejected = check_rows(draws, 0.0, true);
  EXPECT_GT(num_rejected, 0);
  EXPECT_NE(log().find(std::to_string(num_rejected) + " of "
                       + std::to_string(num_draws) + " draws failed"),
            std::string::npos)
      << log();
}

TEST_F(ServicesPathfinderGQReject, single_all_fail) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  ASSERT_EQ(run_single(-1e300, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_draws);
  EXPECT_EQ(check_rows(draws, -1e300, true), num_draws);
  EXPECT_NE(log().find("50 of 50 draws failed"), std::string::npos) << log();
}

TEST_F(ServicesPathfinderGQReject, single_none_fail) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  ASSERT_EQ(run_single(1e300, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_draws);
  EXPECT_EQ(check_rows(draws, 1e300, true), 0);
  EXPECT_EQ(log().find("draws failed"), std::string::npos) << log();
}

// PSIS resampling with only the multi-path writer. Resampled output repeats
// draws by design, so only the row contents are checked.
TEST_F(ServicesPathfinderGQReject, multi_psis_some_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(0.0, single_writers, true), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_multi_draws);
  EXPECT_GT(check_rows(draws, 0.0, false), 0);
  EXPECT_NE(log().find("draws failed in generated quantities"),
            std::string::npos)
      << log();
}

// PSIS resampling that also writes each single path's draws.
TEST_F(ServicesPathfinderGQReject, multi_psis_and_single_writers_some_fail) {
  std::vector<stan::test::in_memory_writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(0.0, single_writers, true), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_multi_draws);
  check_rows(draws, 0.0, false);
  for (auto&& single_writer : single_writers) {
    Eigen::MatrixXd single_draws = single_writer.get_eigen_state_values();
    ASSERT_EQ(single_draws.rows(), multi_num_draws);
    EXPECT_GT(check_rows(single_draws, 0.0, true), 0);
  }
  EXPECT_NE(log().find("draws failed in generated quantities"),
            std::string::npos)
      << log();
}

// Without resampling, each path runs the single-path writer.
TEST_F(ServicesPathfinderGQReject, multi_no_psis_some_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(0.0, single_writers, false), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  ASSERT_EQ(draws.rows(), num_paths * multi_num_draws);
  EXPECT_GT(check_rows(draws, 0.0, true), 0);
  EXPECT_NE(log().find("draws failed"), std::string::npos) << log();
}
