#pragma once

// MIT 6.7980 fog-of-war chess. Shared by the environment and arena runtime.
// Squares are a1=0..h8=63. White pieces are positive; black pieces negative.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DC_PAWN 1
#define DC_KNIGHT 2
#define DC_BISHOP 3
#define DC_ROOK 4
#define DC_QUEEN 5
#define DC_KING 6
#define DC_UNKNOWN 7
#define DC_MAX_MOVES 256
#define DC_NOOP (64 * 73)
#define DC_ACTIONS (DC_NOOP + 1)
#define DC_BOARD_FEATURES (64 * 14)
#define DC_PLY_FEATURE DC_BOARD_FEATURES
#define DC_TURN_FEATURE (DC_BOARD_FEATURES + 1)
#define DC_CONSTANT_FEATURE (DC_BOARD_FEATURES + 2)
#define DC_LOG_COEF_FEATURE (DC_BOARD_FEATURES + 3)
#define DC_COEF_FEATURE (DC_BOARD_FEATURES + 4)
#define DC_OBS_SIZE (DC_BOARD_FEATURES + 3)
#define DC_LEGACY_OBS_SIZE (DC_BOARD_FEATURES + 5)
#define DC_MAX_PLIES 10000
// Frozen checkpoints were trained with this feature scale. The arena draw
// limit is independent: changing it must not change their observations.
#define DC_PLY_SCALE 1000.0f

static const int DC_RAYS[8][2] = {
    {0, 1}, {1, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}
};
static const int DC_JUMPS[8][2] = {
    {1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}
};

typedef struct {
    int from, to, promotion;
} DCMove;

typedef struct {
    int8_t cells[64];
    int turn, castling, ep, ply, halfmove, done, winner;
} DCBoard;

// Exact, padding-free repetition keys. EP matters only if a capture is available.
typedef struct { unsigned char bytes[35]; } DCKey;
typedef struct {
    DCBoard board;
    DCKey history[101];
    int history_size;
} DCGame;

static int dc_side(int piece) {
    return piece && abs(piece) <= DC_KING ? (piece > 0 ? 1 : -1) : 0;
}

static int dc_action(DCMove move, int color) {
    int flip = color == 1 ? 0 : 56;
    int from = move.from ^ flip, to = move.to ^ flip;
    int df = to % 8 - from % 8, dr = to / 8 - from / 8;
    int plane = -1;
    if (move.promotion && move.promotion != DC_QUEEN) {
        if (from / 8 != 6 || dr != 1 || abs(df) > 1
                || move.promotion < DC_KNIGHT || move.promotion > DC_ROOK) return -1;
        plane = 64 + (df + 1) * 3 + move.promotion - DC_KNIGHT;
    } else {
        for (int k = 0; k < 8; k++) {
            if (df == DC_JUMPS[k][0] && dr == DC_JUMPS[k][1]) plane = 56 + k;
            for (int distance = 1; distance <= 7; distance++) {
                if (df == DC_RAYS[k][0] * distance && dr == DC_RAYS[k][1] * distance)
                    plane = k * 7 + distance - 1;
            }
        }
    }
    return plane < 0 ? -1 : from * 73 + plane;
}

static void dc_uci(DCMove move, char out[6]) {
    out[0] = (char)('a' + move.from % 8);
    out[1] = (char)('1' + move.from / 8);
    out[2] = (char)('a' + move.to % 8);
    out[3] = (char)('1' + move.to / 8);
    out[4] = move.promotion ? " pnbrqk"[move.promotion] : 0;
    out[5] = 0;
}

static void dc_add_move(const DCBoard* board, DCMove* moves, int* count, int from, int to) {
    int promote = abs(board->cells[from]) == DC_PAWN && (to / 8 == 0 || to / 8 == 7);
    if (promote) {
        for (int p = DC_KNIGHT; p <= DC_QUEEN; p++) {
            assert(*count < DC_MAX_MOVES);
            moves[(*count)++] = (DCMove){from, to, p};
        }
    } else {
        assert(*count < DC_MAX_MOVES);
        moves[(*count)++] = (DCMove){from, to, 0};
    }
}

static int dc_moves(const DCBoard* board, int color, DCMove moves[DC_MAX_MOVES]) {
    int count = 0;
    for (int from = 0; from < 64; from++) {
        int piece = board->cells[from];
        if (dc_side(piece) != color) continue;
        int kind = abs(piece), file = from % 8, rank = from / 8;
        if (kind == DC_PAWN) {
            int tr = rank + color;
            if (tr < 0 || tr > 7) continue;
            int to = tr * 8 + file;
            if (board->cells[to] == 0) {
                dc_add_move(board, moves, &count, from, to);
                int start = color == 1 ? 1 : 6;
                if (rank == start && board->cells[from + 16 * color] == 0)
                    dc_add_move(board, moves, &count, from, from + 16 * color);
            }
            for (int df = -1; df <= 1; df += 2) {
                if (file + df < 0 || file + df > 7) continue;
                to = tr * 8 + file + df;
                int ep = board->turn == color && board->ep == to && board->cells[to] == 0
                    && board->cells[to - 8 * color] == -color * DC_PAWN;
                if (dc_side(board->cells[to]) == -color || ep)
                    dc_add_move(board, moves, &count, from, to);
            }
            continue;
        }
        for (int direction = 0; direction < 8; direction++) {
            const int* vector = kind == DC_KNIGHT ? DC_JUMPS[direction] : DC_RAYS[direction];
            int df = vector[0], dr = vector[1];
            if (kind == DC_BISHOP && (!df || !dr)) continue;
            if (kind == DC_ROOK && df && dr) continue;
            int max_distance = kind == DC_KING || kind == DC_KNIGHT ? 1 : 7;
            for (int distance = 1; distance <= max_distance; distance++) {
                int tf = file + df * distance, tr = rank + dr * distance;
                if (tf < 0 || tf > 7 || tr < 0 || tr > 7) break;
                int to = tr * 8 + tf, target = board->cells[to];
                if (target == DC_UNKNOWN || dc_side(target) == color) break;
                dc_add_move(board, moves, &count, from, to);
                if (target) break;
            }
        }
        int base = color == 1 ? 0 : 56, shift = color == 1 ? 0 : 2;
        if (kind == DC_KING && from == base + 4) {
            // Attacked origin/transit/destination squares do not prohibit castling.
            if ((board->castling & (1 << shift)) && board->cells[base + 7] == color * DC_ROOK
                    && !board->cells[base + 5] && !board->cells[base + 6])
                dc_add_move(board, moves, &count, from, base + 6);
            if ((board->castling & (2 << shift)) && board->cells[base] == color * DC_ROOK
                    && !board->cells[base + 1] && !board->cells[base + 2] && !board->cells[base + 3])
                dc_add_move(board, moves, &count, from, base + 2);
        }
    }
    return count;
}

static DCKey dc_key(const DCBoard* board) {
    DCKey key = {{0}};
    for (int i = 0; i < 64; i++) key.bytes[i / 2] |= (unsigned char)((board->cells[i] + 6) << (4 * (i % 2)));
    key.bytes[32] = (unsigned char)(board->turn == 1);
    key.bytes[33] = (unsigned char)board->castling;
    if (board->ep >= 0) {
        DCMove moves[DC_MAX_MOVES];
        int count = dc_moves(board, board->turn, moves);
        for (int i = 0; i < count; i++) {
            DCMove m = moves[i];
            if (m.to == board->ep && abs(board->cells[m.from]) == DC_PAWN && m.from % 8 != m.to % 8)
                key.bytes[34] = (unsigned char)(board->ep + 1);
        }
    }
    return key;
}

static void dc_reset(DCGame* game) {
    memset(game, 0, sizeof(*game));
    static const int8_t back[8] = {4, 2, 3, 5, 6, 3, 2, 4};
    for (int f = 0; f < 8; f++) {
        game->board.cells[f] = back[f];
        game->board.cells[f + 8] = DC_PAWN;
        game->board.cells[f + 48] = -DC_PAWN;
        game->board.cells[f + 56] = -back[f];
    }
    game->board.turn = 1;
    game->board.castling = 15;
    game->board.ep = -1;
    game->history[0] = dc_key(&game->board);
    game->history_size = 1;
}

// Apply geometry only; callers must choose a generated move.
static int dc_apply(DCBoard* board, DCMove move) {
    int piece = board->cells[move.from], color = board->turn;
    int captured = board->cells[move.to];
    int pawn = abs(piece) == DC_PAWN;
    if (pawn && move.to == board->ep && !captured && move.from % 8 != move.to % 8) {
        board->cells[move.to - 8 * color] = 0;
        captured = -color * DC_PAWN;
    }
    board->cells[move.from] = 0;
    board->cells[move.to] = (int8_t)(move.promotion ? color * move.promotion : piece);
    if (abs(piece) == DC_KING) {
        board->castling &= color == 1 ? 12 : 3;
        if (abs(move.to - move.from) == 2) {
            int rook = move.from + (move.to > move.from ? 3 : -4);
            int target = move.from + (move.to > move.from ? 1 : -1);
            board->cells[rook] = 0;
            board->cells[target] = (int8_t)(color * DC_ROOK);
        }
    }
    static const int rook_squares[4] = {7, 0, 63, 56};
    for (int i = 0; i < 4; i++)
        if (move.from == rook_squares[i] || move.to == rook_squares[i]) board->castling &= ~(1 << i);
    board->ep = pawn && abs(move.to - move.from) == 16 ? (move.from + move.to) / 2 : -1;
    board->halfmove = pawn || captured ? 0 : board->halfmove + 1;
    board->ply++;
    board->turn = -color;
    return captured;
}

static int dc_step(DCGame* game, int action, int max_plies) {
    DCBoard* board = &game->board;
    if (board->done) return 0;
    DCMove moves[DC_MAX_MOVES];
    int color = board->turn, count = dc_moves(board, color, moves), chosen = -1;
    for (int i = 0; i < count; i++) if (dc_action(moves[i], color) == action) chosen = i;
    if (chosen < 0) return -1;
    int captured = dc_apply(board, moves[chosen]);
    if (!board->halfmove) game->history_size = 0;
    assert(game->history_size < 101);
    DCKey key = dc_key(board);
    game->history[game->history_size++] = key;
    int repeats = 0;
    for (int i = 0; i < game->history_size; i++)
        repeats += memcmp(&key, &game->history[i], sizeof(key)) == 0;

    count = dc_moves(board, -color, moves);
    int lost = 0, king_exists = 0;
    for (int i = 0; i < 64; i++) king_exists |= board->cells[i] == color * DC_KING;
    for (int i = 0; i < count; i++) lost |= board->cells[moves[i].to] == color * DC_KING;
    lost |= !king_exists;
    int won = abs(captured) == DC_KING || !count;
    int draw = repeats >= 3 || board->halfmove >= 100 || board->ply >= max_plies;
    board->done = lost || won || draw;
    board->winner = lost ? -color : (draw ? 0 : (won ? color : 0));
    return 0;
}

static void dc_view(const DCBoard* board, int color, char view[65]) {
    unsigned char visible[64] = {0};
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(board, color, moves);
    for (int i = 0; i < 64; i++) visible[i] = dc_side(board->cells[i]) == color;
    for (int i = 0; i < count; i++) {
        DCMove m = moves[i];
        visible[m.to] = 1;
        if (board->turn == color && m.to == board->ep && !board->cells[m.to]
                && abs(board->cells[m.from]) == DC_PAWN && m.from % 8 != m.to % 8)
            visible[m.to - 8 * color] = 1;
    }
    for (int i = 0; i < 64; i++) {
        int piece = board->cells[i];
        view[i] = !visible[i] || piece == DC_UNKNOWN ? '?' :
            (piece < 0 ? "-pnbrqk"[-piece] : "-PNBRQK"[piece]);
    }
    view[64] = 0;
}

static int dc_symbol(char symbol) {
    static const char whites[] = "PNBRQK", blacks[] = "pnbrqk";
    const char* white = strchr(whites, symbol);
    const char* black = strchr(blacks, symbol);
    if (symbol && white) return (int)(white - whites) + 1;
    if (symbol && black) return -(int)(black - blacks) - 1;
    return symbol == '-' ? 0 : DC_UNKNOWN;
}

static void dc_encode_view(const char view[65], int color, int ply, float coefficient, float* obs) {
    (void)coefficient; // Format 2 does not condition the policy on training beta.
    memset(obs, 0, DC_OBS_SIZE * sizeof(float));
    int flip = color == 1 ? 0 : 56;
    for (int square = 0; square < 64; square++) {
        int piece = dc_symbol(view[square ^ flip]);
        int relative = piece == DC_UNKNOWN ? DC_UNKNOWN : piece * color;
        int code = relative == DC_UNKNOWN ? 13 : (relative < 0 ? 6 - relative : relative);
        obs[14 * square + code] = 1.0f;
    }
    obs[DC_PLY_FEATURE] = (float)ply / DC_PLY_SCALE;
    obs[DC_TURN_FEATURE] = (ply % 2 == (color == -1));
    obs[DC_CONSTANT_FEATURE] = 1.0f;
}

// Format 1 is retained only to evaluate archived policies and arena bundles.
static void dc_encode_view_legacy(const char view[65], int color, int ply, float coefficient, float* obs) {
    dc_encode_view(view, color, ply, coefficient, obs);
    obs[DC_LOG_COEF_FEATURE] = logf(coefficient);
    obs[DC_COEF_FEATURE] = coefficient;
}

// SplitMix64; each environment owns its stream. No process-global RNG state.
static uint64_t dc_random(uint64_t* state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static float dc_sample_coefficient(uint64_t* state, float low, float high) {
    // Same distribution/lifetime as kansoku.runtime.collector.sample_reg_coef.
    double u = (double)(dc_random(state) >> 11) * 0x1.0p-53;
    return (float)exp(log((double)low) + u * (log((double)high) - log((double)low)));
}
