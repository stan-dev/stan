#include <stan/io/json/json_data.hpp>
#include <stan/model/model_base.hpp>
#include <test/test-models/good/model/sizedtypes.hpp>
#include <rapidjson/document.h>
#include <gtest/gtest.h>
#include <sstream>
#include <string>

namespace {

void expect_variable(const rapidjson::Value& var, const char* name,
                     const char* block, const char* type_name) {
  ASSERT_TRUE(var.IsObject());
  EXPECT_STREQ(name, var["name"].GetString());
  EXPECT_STREQ(block, var["block"].GetString());
  EXPECT_STREQ(type_name, var["type"]["name"].GetString());
}

void expect_vector(const rapidjson::Value& type, int length) {
  EXPECT_STREQ("vector", type["name"].GetString());
  EXPECT_EQ(length, type["length"].GetInt());
}

void expect_matrix(const rapidjson::Value& type, int rows, int cols) {
  EXPECT_STREQ("matrix", type["name"].GetString());
  EXPECT_EQ(rows, type["rows"].GetInt());
  EXPECT_EQ(cols, type["cols"].GetInt());
}

void expect_array(const rapidjson::Value& type, int length) {
  EXPECT_STREQ("array", type["name"].GetString());
  EXPECT_EQ(length, type["length"].GetInt());
}

/**
 * Check a description returned for the model in
 * `src/test/test-models/good/model/sizedtypes.stan`.
 *
 * @param json string returned by one of the sizedtypes methods
 * @param N value of the data variable `N` of the model
 * @param K value of the data variable `K` of the model
 * @param constrained true if the string describes the constrained
 * types, false if it describes the unconstrained types
 */
void expect_sizedtypes(const std::string& json, int N, int K,
                       bool constrained) {
  rapidjson::Document vars;
  vars.Parse(json.c_str());
  ASSERT_FALSE(vars.HasParseError());
  ASSERT_TRUE(vars.IsArray());
  ASSERT_EQ(6u, vars.Size());

  expect_variable(vars[0], "mu", "parameters", "real");

  // sizes of zero are reported like any other size
  expect_variable(vars[1], "no_columns", "parameters", "matrix");
  expect_matrix(vars[1]["type"], N, 0);

  expect_variable(vars[2], "no_elements", "parameters", "array");
  expect_array(vars[2]["type"], 0);
  expect_matrix(vars[2]["type"]["element_type"], N, 2);

  // a simplex of size K has K - 1 unconstrained values
  expect_variable(vars[3], "theta", "parameters", "vector");
  expect_vector(vars[3]["type"], constrained ? K : K - 1);

  // a tuple is a single variable with nested element types
  expect_variable(vars[4], "pair", "transformed_parameters", "tuple");
  const rapidjson::Value& elements = vars[4]["type"]["element_types"];
  ASSERT_TRUE(elements.IsArray());
  ASSERT_EQ(2u, elements.Size());
  EXPECT_STREQ("real", elements[0]["name"].GetString());
  expect_array(elements[1], N);
  expect_vector(elements[1]["element_type"], K);

  // the size of count is defined in transformed data as 2 * N
  expect_variable(vars[5], "count", "generated_quantities", "array");
  expect_array(vars[5]["type"], 2 * N);
  EXPECT_STREQ("int", vars[5]["type"]["element_type"]["name"].GetString());
}

}  // namespace

TEST(ModelBaseSizedtypes, generatedModel) {
  std::stringstream data("{\"N\": 3, \"K\": 4}");
  stan::json::json_data context(data);
  stan_model model(context, 0, nullptr);
  const stan::model::model_base& base = model;

  expect_sizedtypes(base.get_constrained_sizedtypes(), 3, 4, true);
  expect_sizedtypes(base.get_unconstrained_sizedtypes(), 3, 4, false);
}

TEST(ModelBaseSizedtypes, sizesFollowData) {
  std::stringstream data("{\"N\": 0, \"K\": 2}");
  stan::json::json_data context(data);
  stan_model model(context, 0, nullptr);
  const stan::model::model_base& base = model;

  expect_sizedtypes(base.get_constrained_sizedtypes(), 0, 2, true);
  expect_sizedtypes(base.get_unconstrained_sizedtypes(), 0, 2, false);
}
