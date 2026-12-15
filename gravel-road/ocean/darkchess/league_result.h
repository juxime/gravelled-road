#pragma once
#include <stdint.h>

#define DC_LEAGUE_MAGIC UINT32_C(0x44434c31)
#define DC_LEAGUE_MAX 8
typedef struct {
    int wins, draws, losses, invalids;
    int white_wins, white_draws, white_losses;
    int black_wins, black_draws, black_losses;
    double plies;
} DCLeagueOpponentResult;
typedef struct {
    uint32_t magic;
    int opponents, games_per_opponent;
    char league_id[65];
    double score;
    DCLeagueOpponentResult results[DC_LEAGUE_MAX];
} DCLeagueResult;
