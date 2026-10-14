#pragma once
#include "rules.h"

// This helper accepts only the public, player-relative observation and existing
// legal-action mask. It never receives a true board or hidden-square labels.
static int dc_visible_king_attacked(const DCBoard* board, int king) {
    int file=king%8, rank=king/8;
    for (int df=-1;df<=1;df+=2) {
        int f=file+df, r=rank+1;
        if (f>=0&&f<8&&r<8&&board->cells[r*8+f]==-DC_PAWN) return 1;
    }
    for (int i=0;i<8;i++) {
        int f=file+DC_JUMPS[i][0], r=rank+DC_JUMPS[i][1];
        if(f>=0&&f<8&&r>=0&&r<8&&board->cells[r*8+f]==-DC_KNIGHT) return 1;
        for(int distance=1;distance<=7;distance++) {
            f=file+DC_RAYS[i][0]*distance; r=rank+DC_RAYS[i][1]*distance;
            if(f<0||f>7||r<0||r>7) break;
            int piece=board->cells[r*8+f];
            if(!piece) continue;
            int diagonal=DC_RAYS[i][0]&&DC_RAYS[i][1];
            if(piece==-DC_QUEEN || (piece==-DC_BISHOP&&diagonal)
                    || (piece==-DC_ROOK&&!diagonal) || (piece==-DC_KING&&distance==1)) return 1;
            break; // Unknown squares conservatively block a known attack ray.
        }
    }
    return 0;
}

static int dc_visible_safety_mask(const float* observation, const unsigned char* original,
        unsigned char* filtered) {
    assert(original!=filtered);
    memcpy(filtered,original,DC_ACTIONS);
    if(original[DC_NOOP]) return 0;
    DCBoard visible={0}; visible.turn=1; visible.ep=-1;
    int king=-1;
    for(int square=0;square<64;square++) {
        int code=0;
        for(int c=1;c<14;c++) if(observation[square*14+c]>observation[square*14+code]) code=c;
        visible.cells[square]=code==13?DC_UNKNOWN:code<=6?code:-(code-6);
        if(visible.cells[square]==DC_KING) king=square;
    }
    assert(king>=0);
    int safe=0,removed=0;
    for(int action=0;action<DC_NOOP;action++) {
        if(!original[action]) continue;
        int from=action/73,plane=action%73,df,dr,promotion=0;
        if(plane<56) {
            int distance=plane%7+1;
            df=DC_RAYS[plane/7][0]*distance; dr=DC_RAYS[plane/7][1]*distance;
        } else if(plane<64) {
            df=DC_JUMPS[plane-56][0]; dr=DC_JUMPS[plane-56][1];
        } else {
            df=(plane-64)/3-1; dr=1; promotion=DC_KNIGHT+(plane-64)%3;
        }
        int file=from%8+df,rank=from/8+dr;
        assert(file>=0&&file<8&&rank>=0&&rank<8);
        int to=rank*8+file;
        assert(visible.cells[from]>0&&visible.cells[from]<=DC_KING);
        if(visible.cells[from]==DC_PAWN&&rank==7&&!promotion) promotion=DC_QUEEN;
        DCBoard after=visible;
        if(after.cells[from]==DC_PAWN&&df&&after.cells[to]==0) after.ep=to;
        dc_apply(&after,(DCMove){from,to,promotion});
        int unsafe=dc_visible_king_attacked(&after,from==king?to:king);
        filtered[action]=!unsafe; safe+=!unsafe; removed+=unsafe;
    }
    // Keep legal moves if every move appears unsafe; never invent an action.
    if(!safe) {memcpy(filtered,original,DC_ACTIONS); return 0;}
    return removed;
}
