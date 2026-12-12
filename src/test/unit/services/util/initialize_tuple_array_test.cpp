#include <stan/services/util/initialize.hpp>
#include <stan/io/array_var_context.hpp>
#include <stan/io/empty_var_context.hpp>
#include <stan/io/random_var_context.hpp>
#include <stan/services/util/create_rng.hpp>
#include <test/test-models/good/services/tuple_array_init.hpp>
#include <test/unit/services/instrumented_callbacks.hpp>
#include <gtest/gtest.h>
#include <boost/random/uniform_real_distribution.hpp>
#include <vector>

TEST(ServicesUtilInitializeTupleArray, context_layout) {
  stan::io::empty_var_context empty;
  stan_model model(empty, 0);
  auto rng = stan::services::util::create_rng(1, 1);
  stan::io::random_var_context context(model, rng, 2, false);
  auto draws = context.get_unconstrained();
  std::vector<int> ints;
  std::vector<double> flat;
  model.write_array(rng, draws, ints, flat, false, false);
  EXPECT_EQ((std::vector<double>{flat[1], flat[3]}), context.vals_r("at.1"));
  EXPECT_EQ((std::vector<double>{flat[2], flat[4]}), context.vals_r("at.2"));

  // Test the context directly. Partial initialization restores missing
  // unconstrained draws, which can hide a permutation of unbounded slots.
  std::vector<double> recovered;
  model.transform_inits(context, ints, recovered, nullptr);
  ASSERT_EQ(draws.size(), recovered.size());
  for (size_t i = 0; i < draws.size(); ++i) {
    EXPECT_NEAR(draws[i], recovered[i], 1e-12) << i;
  }
}

TEST(ServicesUtilInitializeTupleArray, partial_init) {
  stan::io::empty_var_context empty;
  stan_model model(empty, 0);
  stan::io::array_var_context init({"a"}, std::vector<double>{0.5}, {{}});
  for (double radius : {0.0, 2.0}) {
    stan::test::unit::instrumented_logger logger;
    stan::test::unit::instrumented_writer writer;
    auto rng = stan::services::util::create_rng(1, 1);
    auto reference = rng;
    std::vector<double> expected(model.num_params_r(), 0.0);
    if (radius > 0) {
      boost::random::uniform_real_distribution<double> draw(-radius, radius);
      for (auto& value : expected) {
        value = draw(reference);
      }
    }
    expected[0] = 0.5;
    auto result = stan::services::util::initialize(model, init, rng, radius,
                                                   false, logger, writer);
    EXPECT_EQ(expected, result);
    EXPECT_EQ(reference, rng);
    EXPECT_EQ(0, logger.call_count_warn());
  }
}
