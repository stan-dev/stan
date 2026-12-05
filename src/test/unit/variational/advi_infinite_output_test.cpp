#include <stan/callbacks/stream_writer.hpp>
#include <gtest/gtest.h>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

// Probe for #2283: an infinite value written by the CSV writer should read
// back as infinity. Some Windows CRTs wrote it as "1.#INF", which strtod
// only partly parses (it returns 1 and stops at '#').
static double parse_whole_token(const std::string& tok) {
  char* end = nullptr;
  double v = std::strtod(tok.c_str(), &end);
  EXPECT_EQ(tok.c_str() + tok.size(), end)
      << "text left over after parsing '" << tok << "'";
  return v;
}

TEST(AdviInfiniteOutput, PositiveInfinityReadsBack) {
  const double inf = std::numeric_limits<double>::infinity();
  std::stringstream ss;
  stan::callbacks::stream_writer writer(ss);
  writer(std::vector<double>{inf});
  std::string tok = ss.str();
  tok.pop_back();  // trailing newline
  EXPECT_EQ(inf, parse_whole_token(tok)) << "written as '" << tok << "'";
}

TEST(AdviInfiniteOutput, NegativeInfinityReadsBack) {
  const double inf = std::numeric_limits<double>::infinity();
  std::stringstream ss;
  stan::callbacks::stream_writer writer(ss);
  writer(std::vector<double>{-inf});
  std::string tok = ss.str();
  tok.pop_back();  // trailing newline
  EXPECT_EQ(-inf, parse_whole_token(tok)) << "written as '" << tok << "'";
}
