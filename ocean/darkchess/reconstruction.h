#pragma once
#include "rules.h"

#define DC_RECON_SQUARES 64
#define DC_RECON_CLASSES 7
#define DC_RECON_OUTPUTS (DC_RECON_SQUARES * DC_RECON_CLASSES)
#define DC_RECON_IGNORE 255
#define DC_RECON_MAGIC UINT32_C(0x44435231)

// Training labels only. Same player-relative rank orientation as dc_encode_view.
// Class 0 is empty; 1..6 are ENEMY pawn, knight, bishop, rook, queen, king.
static void dc_reconstruction_targets(const DCBoard* board, const char* view,
        int color, unsigned char* targets) {
    int flip = color == 1 ? 0 : 56;
    for (int square = 0; square < DC_RECON_SQUARES; square++) {
        int world_square = square ^ flip;
        if (view[world_square] != '?') {
            targets[square] = DC_RECON_IGNORE;
            continue;
        }
        int relative_piece = board->cells[world_square] * color;
        assert(relative_piece <= 0 && relative_piece >= -DC_KING);
        targets[square] = (unsigned char)-relative_piece;
    }
}
