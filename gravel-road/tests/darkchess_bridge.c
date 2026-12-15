#include "ocean/darkchess/darkchess.h"
#include "ocean/darkchess/arena_state.h"
#include "src/train_layout.h"
#include "src/entropy_schedule.h"

int learner_row(int row, int agents_per_buffer, int primary_per_buffer) {
    return puf_learner_row(row, agents_per_buffer, primary_per_buffer);
}
int learner_minibatches(int buffers, int primary_per_buffer, int horizon, int size, float replay) {
    return puf_learner_minibatches(buffers, primary_per_buffer, horizon, size, replay);
}

float encoded_ply(int ply) {
    char view[65]; memset(view, '?', 64); view[64] = 0;
    float obs[DC_OBS_SIZE];
    dc_encode_view(view, 1, ply, 0.001f, obs);
    return obs[DC_PLY_FEATURE];
}

DCGame* game_create(void) {
    DCGame* game = (DCGame*)malloc(sizeof(DCGame));
    dc_reset(game);
    return game;
}
void bridge_free(void* pointer) { free(pointer); }
void game_set(DCGame* game, const int8_t* cells, int turn, int rights, int ep, int halfmove, int ply) {
    memset(game, 0, sizeof(*game));
    memcpy(game->board.cells, cells, 64);
    game->board.turn = turn;
    game->board.castling = rights;
    game->board.ep = ep;
    game->board.halfmove = halfmove;
    game->board.ply = ply;
    game->history[0] = dc_key(&game->board);
    game->history_size = 1;
}
int board_moves(const DCBoard* board, int color, int* actions, char* ucis) {
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(board, color, moves);
    for (int i = 0; i < count; i++) {
        actions[i] = dc_action(moves[i], color);
        dc_uci(moves[i], ucis + 6 * i);
    }
    return count;
}
int game_moves(DCGame* game, int color, int* actions, char* ucis) {
    return board_moves(&game->board, color, actions, ucis);
}
void game_view(DCGame* game, int color, char* view) { dc_view(&game->board, color, view); }
int game_step(DCGame* game, int action, int max_plies) { return dc_step(game, action, max_plies); }
void game_read(DCGame* game, int8_t* cells, int* metadata) {
    memcpy(cells, game->board.cells, 64);
    const DCBoard* b = &game->board;
    int values[8] = {b->turn, b->castling, b->ep, b->ply, b->halfmove, b->done, b->winner, game->history_size};
    memcpy(metadata, values, sizeof(values));
}
void game_key(DCGame* game, unsigned char* out) {
    DCKey key = dc_key(&game->board);
    memcpy(out, key.bytes, sizeof(key.bytes));
}

DCArenaState* tracker_create(int color) {
    DCArenaState* state = (DCArenaState*)malloc(sizeof(DCArenaState));
    dc_arena_init(state, color);
    return state;
}
int tracker_observe(DCArenaState* state, const char* view) { return dc_arena_observe(state, view); }
int tracker_moves(DCArenaState* state, int* actions, char* ucis) {
    return board_moves(&state->board, state->color, actions, ucis);
}
void tracker_record(DCArenaState* state, int action) {
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(&state->board, state->color, moves);
    for (int i = 0; i < count; i++) if (dc_action(moves[i], state->color) == action) {
        dc_arena_record_move(state, moves[i]);
        return;
    }
    abort();
}
void tracker_encode(DCArenaState* state, float coefficient, float* obs) {
    dc_encode_view(state->view, state->color, state->board.ply, coefficient, obs);
}

typedef struct {
    Env env;
    float observations[2][DC_OBS_SIZE], actions[2], rewards[2], terminals[2];
    unsigned char masks[2][DC_ACTIONS];
} Fixture;
Fixture* env_create(int seed, int bots) {
    Fixture* fx = (Fixture*)calloc(1, sizeof(Fixture));
    Dict args = {0};
    dict_set(&args, "num_agents", bots ? 1 : 2);
    dict_set(&args, "num_bots", bots);
    dict_set(&args, "bot_policy", 2);
    dict_set(&args, "max_plies", DC_MAX_PLIES);
    dict_set(&args, "seed", seed);
    dict_set(&args, "entropy_min", 0.001);
    dict_set(&args, "entropy_max", 0.1);
    puf_init(&fx->env, &args);
    dict_clear(&args);
    for (int i = 0; i < 2; i++) {
        fx->env.agents[i].observations = fx->observations[i];
        fx->env.agents[i].actions = fx->actions + i;
        fx->env.agents[i].rewards = fx->rewards + i;
        fx->env.agents[i].terminals = fx->terminals + i;
        fx->env.agents[i].action_mask = fx->masks[i];
    }
    puf_reset(&fx->env);
    return fx;
}
void env_step(Fixture* fx, float a0, float a1) {
    fx->actions[0] = a0;
    fx->actions[1] = a1;
    puf_step(&fx->env);
}
float* env_observation(Fixture* fx, int player) { return fx->observations[player]; }
unsigned char* env_mask(Fixture* fx, int player) { return fx->masks[player]; }
float scheduled_beta(float beta0, float alpha, int epoch) { return puf_power_law_beta(beta0, alpha, epoch); }
int env_color(Fixture* fx, int player) { return fx->env.agent_color[player]; }
float env_reward(Fixture* fx, int player) { return fx->rewards[player]; }
float env_terminal(Fixture* fx, int player) { return fx->terminals[player]; }
int env_ply(Fixture* fx) { return fx->env.game.board.ply; }
float env_invalids(Fixture* fx) { return fx->env.log.invalids; }
void env_reset(Fixture* fx) { puf_reset(&fx->env); }
void env_random_opponents(Fixture* fx, float percent) {
    fx->env.random_opponent_percent = percent;
    fx->env.bot_policy = 1;
}
int env_has_random_opponent(Fixture* fx) { return fx->env.num_bots; }
