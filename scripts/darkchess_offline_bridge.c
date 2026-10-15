#include "ocean/darkchess/reconstruction.h"

DCGame* offline_new(void) {
    DCGame* game = malloc(sizeof(*game));
    dc_reset(game);
    return game;
}
void offline_free(DCGame* game) { free(game); }
int offline_done(DCGame* game) { return game->board.done; }
int offline_turn(DCGame* game) { return game->board.turn; }
int offline_winner(DCGame* game) { return game->board.winner; }
void offline_observe(DCGame* game, int color, float* obs, unsigned char* targets) {
    char view[65];
    dc_view(&game->board, color, view);
    dc_encode_view(view, color, game->board.ply, 0.001f, obs);
    dc_reconstruction_targets(&game->board, view, color, targets);
}
int offline_moves(DCGame* game, int* actions, char* ucis) {
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(&game->board, game->board.turn, moves);
    for (int i = 0; i < count; i++) {
        actions[i] = dc_action(moves[i], game->board.turn);
        dc_uci(moves[i], ucis+6*i);
    }
    return count;
}
int offline_step(DCGame* game, int action) { return dc_step(game, action, DC_MAX_PLIES); }
