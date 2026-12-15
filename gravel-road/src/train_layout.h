#pragma once
#include <assert.h>

// Policy 0 occupies the first primary_per_buffer rows of each rollout buffer.
// Historical policies occupy the remaining rows and must never train policy 0.
static inline int puf_learner_row(int row, int agents_per_buffer, int primary_per_buffer) {
    assert(row >= 0 && primary_per_buffer > 0 && primary_per_buffer <= agents_per_buffer);
    return (row / primary_per_buffer) * agents_per_buffer + row % primary_per_buffer;
}

static inline int puf_learner_minibatches(int buffers, int primary_per_buffer,
        int horizon, int minibatch_size, float replay_ratio) {
    return (int)(replay_ratio * buffers * primary_per_buffer * horizon / minibatch_size);
}
