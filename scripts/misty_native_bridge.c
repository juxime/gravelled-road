#define PUFFER_HEADLESS
#include "../tests/darkchess_bridge.c"
#include "../src/puffercpu.c"

typedef struct {Weights* weights;PufferNet* net;} CPUPolicy;
void* cpu_policy_create(const char* path) {
    CPUPolicy* p=calloc(1,sizeof(*p));p->weights=load_weights(path);
    assert(p->weights);int sizes[]={DC_ACTIONS};
    p->net=make_puffernet(p->weights,1,DC_OBS_SIZE,512,4,sizes,1);return p;
}
void cpu_policy_reset(void* pointer) {
    CPUPolicy* p=pointer;
    memset(p->net->mingru->state,0,4*512*sizeof(float));
}
int cpu_policy_action(void* pointer,DCGame* game,int color) {
    CPUPolicy* p=pointer;char view[65];float observation[DC_OBS_SIZE];
    dc_view(&game->board,color,view);dc_encode_view(view,color,game->board.ply,0,observation);
    linear(p->net->encoder,observation);mingru(p->net->mingru,p->net->encoder->output);
    if(game->board.turn!=color)return DC_NOOP;
    linear(p->net->decoder,p->net->mingru->output);
    DCMove moves[DC_MAX_MOVES];int count=dc_moves(&game->board,color,moves),action=-1;
    float best=-INFINITY;
    for(int i=0;i<count;i++) {
        int a=dc_action(moves[i],color);float score=p->net->decoder->output[a];
        if(score>best){best=score;action=a;}
    }
    return action;
}
void cpu_policy_destroy(void* pointer) {
    CPUPolicy* p=pointer;free_puffernet(p->net);free(p->weights);free(p);
}
void game_encode(DCGame* game,int color,float* output) {
    char view[65];dc_view(&game->board,color,view);dc_encode_view(view,color,game->board.ply,0,output);
}

void game_targets(DCGame* game,int color,unsigned char* output) {
    char view[65];dc_view(&game->board,color,view);
    dc_reconstruction_targets(&game->board,view,color,output);
}
