#ifndef STAN_SRC_TEST_UNIT_SERVICES_UTIL_HPP
#define STAN_SRC_TEST_UNIT_SERVICES_UTIL_HPP

#include <stan/callbacks/logger.hpp>
#include <stan/callbacks/writer.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <test/unit/util.hpp>
#include <tbb/concurrent_vector.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace stan {
namespace test {

/**
 * Mock logger that writes log messages to a stream.
 *
 * @tparam T Type of the stream that receives the log messages.
 */
template <typename T>
class mock_logger : public stan::callbacks::logger {
 public:
  /**
   * Stream that receives the log messages.
   */
  std::unique_ptr<T> log_;

  /**
   * Construct a mock logger that discards all messages.
   */
  mock_logger() : log_(nullptr) {}

  /**
   * Construct a mock logger that writes messages to a stream.
   *
   * @param[in] log Stream that receives the log messages.
   */
  explicit mock_logger(std::unique_ptr<T>&& log) : log_(std::move(log)) {}

  /**
   * Logs a message with debug log level.
   *
   * @param[in] message Message to log.
   */
  void debug(const std::string& message) override { write(message); }

  /**
   * Logs a message with debug log level.
   *
   * @param[in] message Message to log.
   */
  void debug(const std::stringstream& message) override {
    write(message.str());
  }

  /**
   * Logs a message with info log level.
   *
   * @param[in] message Message to log.
   */
  void info(const std::string& message) override { write(message); }

  /**
   * Logs a message with info log level.
   *
   * @param[in] message Message to log.
   */
  void info(const std::stringstream& message) override {
    write(message.str());
  }

  /**
   * Logs a message with warn log level.
   *
   * @param[in] message Message to log.
   */
  void warn(const std::string& message) override { write(message); }

  /**
   * Logs a message with warn log level.
   *
   * @param[in] message Message to log.
   */
  void warn(const std::stringstream& message) override {
    write(message.str());
  }

  /**
   * Logs a message with error log level.
   *
   * @param[in] message Message to log.
   */
  void error(const std::string& message) override { write(message); }

  /**
   * Logs a message with error log level.
   *
   * @param[in] message Message to log.
   */
  void error(const std::stringstream& message) override {
    write(message.str());
  }

  /**
   * Logs a message with fatal log level.
   *
   * @param[in] message Message to log.
   */
  void fatal(const std::string& message) override { write(message); }

  /**
   * Logs a message with fatal log level.
   *
   * @param[in] message Message to log.
   */
  void fatal(const std::stringstream& message) override {
    write(message.str());
  }

 private:
  void write(const std::string& message) {
    if (log_ != nullptr) {
      *log_ << message << '\n';
    }
  }
};

/**
 * Mock writer that stores all values written to it in memory.
 */
class mock_writer : public stan::callbacks::writer {
 public:
  /**
   * Names of the written parameters.
   */
  std::vector<std::string> names_;

  /**
   * Messages written to the writer.
   */
  std::vector<std::string> times_;

  /**
   * Vectors of values written to the writer.
   */
  tbb::concurrent_vector<std::vector<double>> states_;

  /**
   * Eigen vectors written to the writer.
   */
  tbb::concurrent_vector<Eigen::VectorXd> eigen_states_;

  /**
   * Optimization paths written to the writer.
   */
  tbb::concurrent_vector<std::tuple<Eigen::VectorXd, Eigen::VectorXd>>
      optim_path_;

  /**
   * Eigen matrices written to the writer.
   */
  tbb::concurrent_vector<Eigen::MatrixXd> values_;

  /**
   * Clear all stored values.
   */
  void clear() {
    names_.clear();
    times_.clear();
    states_.clear();
    eigen_states_.clear();
    optim_path_.clear();
    values_.clear();
  }

  /**
   * Writes a set of names.
   *
   * @param[in] names Names in a std::vector
   */
  void operator()(const std::vector<std::string>& names) override {
    names_ = names;
  }

  /**
   * Writes a message.
   *
   * @param[in] message Message to write
   */
  void operator()(const std::string& message) override {
    times_.push_back(message);
  }

  /**
   * Writes a blank line.
   */
  void operator()() override { times_.push_back("\n"); }

  /**
   * Writes a set of values.
   *
   * @param[in] state Values in a std::vector
   */
  void operator()(const std::vector<double>& state) override {
    states_.push_back(state);
  }

  /**
   * Writes a set of optimization paths.
   *
   * @param[in] paths Optimization paths to write
   */
  void operator()(
      const std::vector<std::tuple<Eigen::VectorXd, Eigen::VectorXd>>& paths) {
    for (const auto& path : paths) {
      optim_path_.push_back(path);
    }
  }

  /**
   * Writes an optimization path.
   *
   * @param[in] path Optimization path to write
   */
  void operator()(const std::tuple<Eigen::VectorXd, Eigen::VectorXd>& path) {
    optim_path_.push_back(path);
  }

  /**
   * Writes a column vector of values.
   *
   * @param[in] vals Column vector of values
   */
  void operator()(const Eigen::Matrix<double, -1, 1>& vals) override {
    eigen_states_.push_back(vals);
  }

  /**
   * Writes a row vector of values.
   *
   * @param[in] vals Row vector of values
   */
  void operator()(const Eigen::Matrix<double, 1, -1>& vals) override {
    eigen_states_.push_back(vals);
  }

  /**
   * Writes a matrix of values.
   *
   * @param[in] vals Matrix of values
   */
  void operator()(const Eigen::Matrix<double, -1, -1>& vals) override {
    values_.push_back(vals);
  }

  /**
   * Checks if the writer is valid.
   *
   * @return true
   */
  bool is_valid() const noexcept override { return true; }

  /**
   * Gets the stored Eigen vectors as a matrix with one vector per row.
   *
   * @return Matrix of stored Eigen vectors
   */
  Eigen::MatrixXd get_eigen_state_values() const {
    if (eigen_states_.empty()) {
      return Eigen::MatrixXd(0, 0);
    }
    Eigen::MatrixXd param_vals(eigen_states_.size(), eigen_states_[0].size());
    for (size_t i = 0; i < eigen_states_.size(); ++i) {
      param_vals.row(i) = eigen_states_[i];
    }
    return param_vals;
  }

  /**
   * Gets the stored Eigen matrices as a single matrix.
   *
   * @return Matrix of stored values
   */
  Eigen::MatrixXd get_values() const {
    if (values_.empty()) {
      return Eigen::MatrixXd(0, 0);
    }
    Eigen::MatrixXd param_vals(values_[0].cols(),
                               values_.size() * values_[0].rows());
    for (size_t i = 0; i < values_.size(); ++i) {
      param_vals.block(0, i * values_[i].rows(), values_[i].cols(),
                       values_[i].rows())
          = values_[i].transpose();
    }
    return param_vals;
  }
};

/**
 * A deleter that does nothing.
 */
struct deleter_noop {
  template <typename T>
  constexpr void operator()(T* arg) const {}
};

/**
 * Read a CSV into an Eigen matrix.
 * @param in An input string stream holding the CSV
 * @param rows Number of rows
 * @param cols Number of columns.
 */
Eigen::MatrixXd read_stan_sample_csv(std::istringstream& in, int rows,
                                     int cols) {
  std::string line;
  int row = 0;
  int col = 0;
  Eigen::MatrixXd res = Eigen::MatrixXd(rows, cols);
  while (std::getline(in, line)) {
    if (line.find("#") != std::string::npos) {
      continue;
    }
    const char* ptr = line.c_str();
    int len = line.length();
    col = 0;

    const char* start = ptr;
    for (int i = 0; i < len; i++) {
      if (ptr[i] == ',') {
        res(row, col++) = atof(start);
        start = ptr + i + 1;
      }
    }
    res(row, col) = atof(start);
    row++;
  }
  return res;
}

}  // namespace test
}  // namespace stan
#endif
