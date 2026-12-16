#ifndef STAN_IO_RANDOM_VAR_CONTEXT_HPP
#define STAN_IO_RANDOM_VAR_CONTEXT_HPP

#include <stan/io/var_context.hpp>
#include <stan/io/validate_dims.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace stan {
namespace io {

/**
 * This is an implementation of a var_context that initializes
 * the unconstrained values randomly. This is used for initialization.
 */
class random_var_context : public var_context {
 public:
  /**
   * Constructs a random var_context.
   *
   * On construction, this var_context will generate random
   * numbers on the unconstrained scale for the model provided.
   * Once generated, the class is immutable.
   *
   * This class only generates values for the parameters in the
   * Stan program and does not generate values for transformed parameters
   * or generated quantities.
   *
   * @tparam Model Model class
   * @tparam RNG Random number generator type
   * @param[in] model instantiated model to generate variables for
   * @param[in,out] rng pseudo-random number generator
   * @param[in] init_radius the unconstrained variables are uniform draws
   *   from -init_radius to init_radius.
   * @param[in] init_zero indicates whether all unconstrained variables
   *   should be initialized at 0. When init_zero is false, init_radius
   *   must be greater than 0.
   */
  template <class Model, class RNG>
  random_var_context(Model& model, RNG& rng, double init_radius, bool init_zero)
      : unconstrained_params_(model.num_params_r()) {
    size_t num_unconstrained_ = model.num_params_r();
    model.get_param_names(names_, false, false);
    model.get_dims(dims_, false, false);

    if (init_zero) {
      for (size_t n = 0; n < num_unconstrained_; ++n)
        unconstrained_params_[n] = 0.0;
    } else {
      boost::random::uniform_real_distribution<double> unif(-init_radius,
                                                            init_radius);
      for (size_t n = 0; n < num_unconstrained_; ++n)
        unconstrained_params_[n] = unif(rng);
    }

    std::vector<double> constrained_params;
    std::vector<int> int_params;
    model.write_array(rng, unconstrained_params_, int_params,
                      constrained_params, false, false, 0);

    constrained_to_vals_r(model, constrained_params);
  }

  /**
   * Destructor.
   */
  ~random_var_context() {}

  /**
   * Return <code>true</code> if the specified variable name is
   * defined. Will return <code>true</code> if the name matches
   * a parameter in the model.
   *
   * @param name Name of variable.
   * @return <code>true</code> if the name is a parameter in the
   * model.
   */
  bool contains_r(const std::string& name) const {
    return std::find(names_.begin(), names_.end(), name) != names_.end();
  }

  /**
   * Returns the values of the constrained variables.
   *
   * @param name Name of variable.
   *
   * @return the constrained values if the variable is in the
   *   var_context; an empty vector is returned otherwise
   */
  std::vector<double> vals_r(const std::string& name) const {
    std::vector<std::string>::const_iterator loc
        = std::find(names_.begin(), names_.end(), name);
    if (loc == names_.end())
      return std::vector<double>();
    return vals_r_[loc - names_.begin()];
  }

  std::vector<std::complex<double>> vals_c(const std::string& name) const {
    std::vector<std::string>::const_iterator loc
        = std::find(names_.begin(), names_.end(), name);
    if (loc == names_.end()) {
      return std::vector<std::complex<double>>();
    } else {
      const auto& val_r = vals_r_[loc - names_.begin()];
      std::vector<std::complex<double>> ret_c(val_r.size() / 2);
      int comp_iter;
      int real_iter;
      for (comp_iter = 0, real_iter = 0; real_iter < val_r.size();
           comp_iter += 1, real_iter += 2) {
        ret_c[comp_iter]
            = std::complex<double>{val_r[real_iter], val_r[real_iter + 1]};
      }
      return ret_c;
    }
  }

  /**
   * Returns the dimensions of the variable
   *
   * @param name Name of variable.
   * @return the dimensions of the variable if it exists; an empty vector
   *   is returned otherwise
   */
  std::vector<size_t> dims_r(const std::string& name) const {
    std::vector<std::string>::const_iterator loc
        = std::find(names_.begin(), names_.end(), name);
    if (loc == names_.end())
      return std::vector<size_t>();
    return dims_[loc - names_.begin()];
  }

  /**
   * Return <code>true</code> if the specified variable name has
   * integer values. Always returns <code>false</code>.
   *
   * @param name Name of variable.
   * @return false
   */
  bool contains_i(const std::string& name) const { return false; }

  /**
   * Returns an empty vector.
   *
   * @param name Name of variable.
   * @return empty vector
   */
  std::vector<int> vals_i(const std::string& name) const {
    std::vector<int> empty_vals_i;
    return empty_vals_i;
  }

  /**
   * Return the dimensions of the specified floating point variable.
   * Returns an empty vector.
   *
   * @param name Name of variable.
   * @return empty vector
   */
  std::vector<size_t> dims_i(const std::string& name) const {
    std::vector<size_t> empty_dims_i;
    return empty_dims_i;
  }

  /**
   * Fill a list of the names of the floating point variables in
   * the context. This will return the names of the parameters in
   * the model.
   *
   * @param names Vector to store the list of names in.
   */
  void names_r(std::vector<std::string>& names) const { names = names_; }

  /**
   * Fill a list of the names of the integer variables in
   * the context. This context has no variables.
   *
   * @param names Vector to store the list of names in.
   */
  void names_i(std::vector<std::string>& names) const { names.clear(); }

  /**
   * Check variable dimensions against variable declaration.
   * Only used for data read in from file.
   *
   * @param stage stan program processing stage
   * @param name variable name
   * @param base_type declared stan variable type
   * @param dims_declared variable dimensions
   * @throw std::runtime_error if mismatch between declared
   *        dimensions and dimensions found in context.
   */
  void validate_dims(const std::string& stage, const std::string& name,
                     const std::string& base_type,
                     const std::vector<size_t>& dims_declared) const {
    stan::io::validate_dims(*this, stage, name, base_type, dims_declared);
  }

  /**
   * Return the random initialization on the unconstrained scale.
   *
   * @return the unconstrained parameters
   */
  std::vector<double> get_unconstrained() const {
    return unconstrained_params_;
  }

 private:
  /**
   * Parameter names in the model
   */
  std::vector<std::string> names_;
  /**
   * Dimensions of parameters in the model
   */
  std::vector<std::vector<size_t>> dims_;
  /**
   * Random parameter values of the model in the
   * unconstrained space
   */
  std::vector<double> unconstrained_params_;
  /**
   * Random parameter values of the model in the
   * constrained space
   */
  std::vector<std::vector<double>> vals_r_;

  /**
   * Computes the size of a variable based on the dim provided.
   *
   * @param dim dimension of the variable
   * @return total size of the variable
   */
  size_t dim_size(const std::vector<size_t>& dim) {
    size_t size = 1;
    for (size_t j = 0; j < dim.size(); ++j)
      size *= dim[j];
    return size;
  }

  /**
   * Split write_array output into the buffers read by read_from_context.
   *
   * @tparam Model model class
   * @param[in] model model providing the flat names in write_array order
   * @param[in] constrained constrained parameter values
   */
  template <class Model>
  void constrained_to_vals_r(Model& model,
                             const std::vector<double>& constrained) {
    vals_r_.resize(dims_.size());
    std::unordered_map<std::string, size_t> slots;
    auto start = constrained.begin();
    for (size_t i = 0; i < dims_.size(); ++i) {
      size_t size = dim_size(dims_[i]);
      if (names_[i].find('.') == std::string::npos) {
        vals_r_[i].assign(start, start + size);
      } else {
        slots.emplace(names_[i], i);
        vals_r_[i].resize(size);
      }
      start += size;
    }
    if (slots.empty()) {
      return;
    }

    std::vector<std::string> flat_names;
    model.constrained_param_names(flat_names, false, false);
    std::vector<size_t> indices;
    for (size_t n = 0; n < flat_names.size(); ++n) {
      const auto& flat = flat_names[n];
      if (flat.find(':') == std::string::npos) {
        continue;
      }
      // x.2.3:1:2.4 belongs to x.1.2, element [2,3], payload [4].
      // Each ':' selects a tuple slot. Indices before the last ':'
      // select the enclosing arrays, including arrays of nested tuples.
      size_t pos = flat.find_first_of(".:");
      // stanc can retain the C++ escape prefix on complex flat names.
      const size_t begin = flat.compare(0, 6, "_stan_") == 0 ? 6 : 0;
      std::string name = flat.substr(begin, pos - begin);
      indices.clear();
      size_t outer_rank = 0;
      while (pos != std::string::npos) {
        const auto next = flat.find_first_of(".:", pos + 1);
        const auto part = flat.substr(pos + 1, next - pos - 1);
        if (flat[pos] == ':') {
          name += "." + part;
          outer_rank = indices.size();
        } else if (part == "real" || part == "imag") {
          indices.push_back(part == "imag");
        } else {
          indices.push_back(std::stoul(part) - 1);
        }
        pos = next;
      }
      // fill_slots visits enclosing arrays last index fastest. Within
      // each element read_payload takes the first index fastest.
      const size_t slot = slots.at(name);
      const auto& dims = dims_[slot];
      size_t element = 0;
      for (size_t i = 0; i < outer_rank; ++i) {
        element = element * dims.at(i) + indices[i];
      }
      size_t offset = 0;
      size_t stride = 1;
      for (size_t i = outer_rank; i < indices.size(); ++i) {
        offset += indices[i] * stride;
        stride *= dims.at(i);
      }
      vals_r_[slot].at(element * stride + offset) = constrained.at(n);
    }
  }
};

}  // namespace io
}  // namespace stan
#endif
