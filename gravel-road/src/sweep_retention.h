#pragma once

// Keep the best observations and a rolling window of recent observations.
// A long-running sweep must keep learning after its fixed memory cap is full.
static int sweep_retention_slot(int capacity, const int* top, int n_top, int* cursor) {
    for (int i = 0; i < capacity; i++) {
        int slot = *cursor;
        *cursor = (*cursor + 1) % capacity;
        int elite = 0;
        for (int j = 0; j < n_top; j++) elite |= top[j] == slot;
        if (!elite) return slot;
    }
    return -1;
}

static int sweep_top_indices(const float* scores, int count, int top_k, int* top) {
    int n = 0;
    for (int i = 0; i < count; i++) {
        if (n == top_k && scores[i] <= scores[top[n - 1]]) continue;
        int at = n < top_k ? n++ : n - 1;
        while (at > 0 && scores[i] > scores[top[at - 1]]) {
            top[at] = top[at - 1];
            at--;
        }
        top[at] = i;
    }
    return n;
}
