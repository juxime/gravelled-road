#include "ocean/darkchess/darkchess.h"

int main(void) {
    DCGame parent;dc_reset(&parent);uint64_t rng=73;
    for(int t=0;t<24;t++) {
        DCMove moves[DC_MAX_MOVES];int n=dc_moves(&parent.board,parent.board.turn,moves);
        int chosen=-1,start=dc_random(&rng)%n;
        for(int i=0;i<n;i++) {
            int j=(start+i)%n;DCGame after=parent;
            assert(dc_step(&after,dc_action(moves[j],parent.board.turn),10000)==0);
            if(!after.board.done) {chosen=j;break;}
        }
        assert(chosen>=0);
        assert(dc_step(&parent,dc_action(moves[chosen],parent.board.turn),10000)==0);
    }
    DCGame unchanged=parent,a=parent,b=parent;
    assert(memcmp(&a,&parent,sizeof(parent))==0);
    for(int color=-1;color<=1;color+=2) {
        char original[65],cloned[65];float x[DC_OBS_SIZE],y[DC_OBS_SIZE];
        dc_view(&parent.board,color,original);dc_view(&a.board,color,cloned);
        assert(memcmp(original,cloned,65)==0);
        dc_encode_view(original,color,parent.board.ply,0,x);
        dc_encode_view(cloned,color,a.board.ply,0,y);
        assert(memcmp(x,y,sizeof(x))==0);
    }
    DCMove moves[DC_MAX_MOVES];int n=dc_moves(&parent.board,parent.board.turn,moves);
    assert(n>1);
    assert(dc_step(&a,dc_action(moves[0],a.board.turn),10000)==0);
    assert(dc_step(&b,dc_action(moves[1],b.board.turn),10000)==0);
    assert(memcmp(&a.board,&b.board,sizeof(a.board))!=0);
    a.history[0].bytes[0]^=1;
    assert(memcmp(&parent,&unchanged,sizeof(parent))==0);
    puts("Complete game/history cloning preserves both observations, parent state and independent continuations");
}
