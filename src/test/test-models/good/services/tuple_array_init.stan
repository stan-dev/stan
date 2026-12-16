parameters {
  real a;
  array[2] tuple(real<lower=10>, real<upper=0>) at;
  // A C++ keyword can be mangled in the flat names of complex slots.
  array[2, 3] tuple(real, tuple(array[2, 3] real, vector[3]),
                    array[2] tuple(real, complex_vector[2])) public;
  array[2] real b;
}
model {
  a ~ normal(0, 1);
  for (i in 1:2) {
    at[i].1 ~ normal(11, 1);
    at[i].2 ~ normal(-1, 1);
  }
}
