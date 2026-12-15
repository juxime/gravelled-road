#pragma once
#include "rules.h"

typedef struct {
    DCBoard board;
    int color, have_view;
    char previous[65], view[65];
} DCArenaState;

static void dc_arena_init(DCArenaState* state, int color) {
    memset(state, 0, sizeof(*state));
    state->color = color;
    state->board.ply = -1;
    state->board.ep = -1;
    state->board.castling = color == 1 ? 3 : 12;
}

static int dc_arena_ep(const DCArenaState* state) {
    if (state->board.ply < 1 || state->board.turn != state->color) return -1;
    int flip = state->color == 1 ? 0 : 56;
    int color = state->color;
    for (int s = 0; s < 64; s++) {
        int before = dc_symbol(state->previous[s]), after = dc_symbol(state->view[s]);
        if ((dc_side(before) == color || dc_side(after) == color) && before != after) return -1;
    }
    int candidate = -1;
    for (int file = 0; file < 8; file++) {
        int landing = (32 + file) ^ flip, transit = (40 + file) ^ flip, origin = (48 + file) ^ flip;
        if (dc_symbol(state->view[landing]) != -color * DC_PAWN || state->view[transit] != '-') continue;
        int adjacent = 0;
        for (int df = -1; df <= 1; df += 2)
            if (file + df >= 0 && file + df < 8)
                adjacent |= dc_symbol(state->view[(32 + file + df) ^ flip]) == color * DC_PAWN;
        if (!adjacent) continue;
        int before_origin = dc_symbol(state->previous[origin]);
        if (before_origin != DC_UNKNOWN && before_origin != -color * DC_PAWN) continue;
        if (state->view[origin] != '?' && state->view[origin] != '-') continue;
        if (state->previous[transit] != '?' && state->previous[transit] != '-') continue;
        if (state->previous[landing] != '?' && state->previous[landing] != '-') continue;
        int compatible = 1;
        for (int s = 0; s < 64; s++)
            if (s != origin && s != landing && state->previous[s] != '?' && state->view[s] != '?'
                    && state->previous[s] != state->view[s]) compatible = 0;
        if (compatible) {
            if (candidate != -1) return -2; // Inconsistent/ambiguous protocol history.
            candidate = transit;
        }
    }
    return candidate;
}

static int dc_arena_observe(DCArenaState* state, const char* view) {
    if (strlen(view) != 64 || strspn(view, "?-PNBRQKpnbrqk") != 64) return -1;
    memcpy(state->previous, state->view, 65);
    memcpy(state->view, view, 65);
    state->have_view = 1;
    state->board.ply++;
    state->board.turn = state->board.ply % 2 ? -1 : 1;
    for (int s = 0; s < 64; s++) state->board.cells[s] = (int8_t)dc_symbol(view[s]);
    int base = state->color == 1 ? 0 : 56, shift = state->color == 1 ? 0 : 2;
    if (state->board.cells[base + 4] != state->color * DC_KING) state->board.castling = 0;
    if (state->board.cells[base + 7] != state->color * DC_ROOK) state->board.castling &= ~(1 << shift);
    if (state->board.cells[base] != state->color * DC_ROOK) state->board.castling &= ~(2 << shift);
    state->board.ep = dc_arena_ep(state);
    return state->board.ep == -2 ? -1 : 0;
}

static void dc_arena_record_move(DCArenaState* state, DCMove move) {
    int base = state->color == 1 ? 0 : 56, shift = state->color == 1 ? 0 : 2;
    if (abs(state->board.cells[move.from]) == DC_KING) state->board.castling = 0;
    if (move.from == base + 7) state->board.castling &= ~(1 << shift);
    if (move.from == base) state->board.castling &= ~(2 << shift);
}
