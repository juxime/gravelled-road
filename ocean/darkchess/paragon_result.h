#pragma once
#include <stdint.h>

// Fixed-size summary; detailed matches live in JSON. The opponent archive has
// no fixed-size array and can grow beyond the eight-opponent evaluator batch.
#define DC_PARAGON_MAGIC UINT32_C(0x44435031)
typedef struct {
    uint32_t magic;
    int opponents, games_per_opponent;
    char league_id[65];
    double minimum, mean, hero;
} DCParagonResult;
