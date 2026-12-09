data {
  real threshold;
}
parameters {
  real x;
}
model {
  x ~ std_normal();
}
generated quantities {
  real y = x;
  if (x > threshold) {
    reject("generated quantities failed");
  }
}
