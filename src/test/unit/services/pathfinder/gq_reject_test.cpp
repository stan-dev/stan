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
 * whenever x > threshold. A draw that fails there must be dropped and
 * replaced with a new draw, no draw may be written twice, and Pathfinder must
 * return an error when it cannot write any draw.
 */
namespace {

constexpr Eigen::Index x_col = 3;
constexpr Eigen::Index y_col = 4;
// About 16% of draws from a standard normal fail. Enough to hit both the ELBO
// draws and the new draws, and few enough that every failed row is replaced
// within the attempt limit.
constexpr double some_fail = 1.0;

stan::io::array_var_context scalar_context(const std::string& name,
                                           double value) {
  std::vector<std::string> names_r{name};
  std::vector<double> values_r{value};
  std::vector<std::vector<size_t>> dims_r{std::vector<size_t>{}};
  return stan::io::array_var_context(names_r, values_r, dims_r);
}

/*
 * Checks that every row is a draw whose generated quantities succeeded:
 * x <= threshold and y == x. If expect_unique is true, also checks that no
 * draw is written twice.
 */
void check_rows(const Eigen::MatrixXd& draws, double threshold,
                bool expect_unique) {
  std::set<double> seen_x;
  for (Eigen::Index i = 0; i < draws.rows(); ++i) {
    const double x = draws(i, x_col);
    const double y = draws(i, y_col);
    EXPECT_FALSE(std::isnan(x)) << "row " << i;
    EXPECT_LE(x, threshold) << "row " << i << " is a failed draw";
    EXPECT_EQ(y, x) << "row " << i;
    seen_x.insert(x);
  }
  if (expect_unique) {
    EXPECT_EQ(static_cast<Eigen::Index>(seen_x.size()), draws.rows())
        << "duplicate draws were written";
  }
}

bool contains(const std::string& log, const std::string& msg) {
  return log.find(msg) != std::string::npos;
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

// The settings from the issue: 25 ELBO draws are written first, then 25 new
// draws. Failures hit both the ELBO draws and the new draws. Before the fix,
// a failure in the ELBO draws left the function as an uncaught exception.
TEST_F(ServicesPathfinderGQReject, single_some_fail_more_draws_than_elbo) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  ASSERT_EQ(run_single(some_fail, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_draws);
  check_rows(draws, some_fail, true);
  EXPECT_TRUE(contains(log(), "They were replaced with new draws")) << log();
  EXPECT_FALSE(contains(log(), "Returning the approximate samples")) << log();
}

// num_draws <= num_elbo_draws writes only ELBO draws. A failed ELBO draw is
// replaced by the next unused ELBO draw.
TEST_F(ServicesPathfinderGQReject, single_some_fail_fewer_draws_than_elbo) {
  constexpr int num_elbo_draws = 50;
  constexpr int num_draws = 25;
  ASSERT_EQ(run_single(some_fail, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_draws);
  check_rows(draws, some_fail, true);
  EXPECT_TRUE(contains(log(), "were replaced")) << log();
}

// Most draws fail, so some rows cannot be replaced within the attempt limit.
// Pathfinder writes the draws that succeeded and returns OK.
TEST_F(ServicesPathfinderGQReject, single_some_rows_not_replaced) {
  constexpr int num_elbo_draws = 100;
  constexpr int num_draws = 200;
  constexpr double threshold = -1.5;
  ASSERT_EQ(run_single(threshold, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_GT(draws.rows(), 0);
  EXPECT_LT(draws.rows(), num_draws);
  check_rows(draws, threshold, true);
  EXPECT_TRUE(contains(log(), "Only " + std::to_string(draws.rows()) + " of "
                                  + std::to_string(num_draws)
                                  + " draws were written"))
      << log();
}

// Every ELBO draw fails, so Pathfinder returns an error and writes nothing.
TEST_F(ServicesPathfinderGQReject, single_all_fail) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  EXPECT_NE(run_single(-1e300, num_elbo_draws, num_draws), 0) << log();
  EXPECT_EQ(parameter.eigen_states_.size(), 0);
  EXPECT_TRUE(contains(log(), "All 25 draws used to estimate the ELBO failed"))
      << log();
}

TEST_F(ServicesPathfinderGQReject, single_none_fail) {
  constexpr int num_elbo_draws = 25;
  constexpr int num_draws = 50;
  ASSERT_EQ(run_single(1e300, num_elbo_draws, num_draws), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_draws);
  check_rows(draws, 1e300, true);
  EXPECT_FALSE(contains(log(), "failed for")) << log();
}

// PSIS resampling with only the multi-path writer. Failed rows are replaced
// by new PSIS draws. Resampled output repeats draws by design, so uniqueness
// is not checked.
TEST_F(ServicesPathfinderGQReject, multi_psis_some_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(some_fail, single_writers, true), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_multi_draws);
  check_rows(draws, some_fail, false);
  EXPECT_TRUE(contains(log(), "were replaced with new PSIS draws")) << log();
}

// PSIS resampling that also writes each path's draws. Failed draws are left
// out of each path's output.
TEST_F(ServicesPathfinderGQReject, multi_psis_and_single_writers_some_fail) {
  std::vector<stan::test::in_memory_writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(some_fail, single_writers, true), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_multi_draws);
  check_rows(draws, some_fail, false);
  for (auto&& single_writer : single_writers) {
    Eigen::MatrixXd single_draws = single_writer.get_eigen_state_values();
    EXPECT_GT(single_draws.rows(), 0);
    EXPECT_LT(single_draws.rows(), multi_num_draws);
    check_rows(single_draws, some_fail, true);
  }
  EXPECT_TRUE(contains(log(), "were replaced with new PSIS draws")) << log();
}

// Most draws fail, so some PSIS rows cannot be replaced within the attempt
// limit. Pathfinder writes the rows that succeeded and returns OK.
TEST_F(ServicesPathfinderGQReject, multi_psis_some_rows_not_replaced) {
  constexpr double threshold = -1.5;
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(threshold, single_writers, true), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_GT(draws.rows(), 0);
  EXPECT_LT(draws.rows(), num_multi_draws);
  check_rows(draws, threshold, false);
  EXPECT_TRUE(contains(log(), "Only " + std::to_string(draws.rows()) + " of "
                                  + std::to_string(num_multi_draws)
                                  + " PSIS draws were written"))
      << log();
}

// Without resampling, each path runs the single-path writer.
TEST_F(ServicesPathfinderGQReject, multi_no_psis_some_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  ASSERT_EQ(run_multi(some_fail, single_writers, false), 0) << log();
  Eigen::MatrixXd draws = parameter.get_eigen_state_values();
  EXPECT_EQ(draws.rows(), num_paths * multi_num_draws);
  check_rows(draws, some_fail, true);
  EXPECT_TRUE(contains(log(), "were replaced")) << log();
}

TEST_F(ServicesPathfinderGQReject, multi_psis_all_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  EXPECT_NE(run_multi(-1e300, single_writers, true), 0) << log();
  EXPECT_EQ(parameter.eigen_states_.size(), 0);
  EXPECT_TRUE(contains(log(), "All PSIS draws failed")) << log();
}

TEST_F(ServicesPathfinderGQReject, multi_no_psis_all_fail) {
  std::vector<stan::callbacks::writer> single_writers(num_paths);
  EXPECT_NE(run_multi(-1e300, single_writers, false), 0) << log();
  EXPECT_EQ(parameter.eigen_states_.size(), 0);
  EXPECT_TRUE(contains(log(), "draws used to estimate the ELBO failed"))
      << log();
  EXPECT_TRUE(contains(log(), "No pathfinders ran successfully")) << log();
}
