#pragma once
#include <assert.h>
#include <math.h>

// Epoch zero is the first complete PPO rollout/update of each training trial.
static inline float puf_power_law_beta(double beta0, double alpha, long epoch) {
    assert(isfinite(beta0) && beta0 >= 0 && isfinite(alpha) && alpha >= 0 && epoch >= 0);
    return (float)(beta0 / pow(1.0 + (double)epoch, alpha));
}
