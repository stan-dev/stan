data {
  int<lower=0> N;
  int<lower=2> K;
}
transformed data {
  int M = 2 * N;
}
parameters {
  real mu;
  matrix[N, 0] no_columns;
  array[0] matrix[N, 2] no_elements;
  simplex[K] theta;
}
transformed parameters {
  tuple(real, array[N] vector[K]) pair = (mu, rep_array(theta, N));
}
model {
  mu ~ std_normal();
}
generated quantities {
  array[M] int count = rep_array(0, M);
}
