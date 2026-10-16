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
static int cpu_policy_action_impl(void* pointer,DCGame* game,int color,uint64_t* rng) {
    CPUPolicy* p=pointer;char view[65];float observation[DC_OBS_SIZE];
    dc_view(&game->board,color,view);dc_encode_view(view,color,game->board.ply,0,observation);
    linear(p->net->encoder,observation);mingru(p->net->mingru,p->net->encoder->output);
    if(game->board.turn!=color)return DC_NOOP;
    linear(p->net->decoder,p->net->mingru->output);
    DCMove moves[DC_MAX_MOVES];int count=dc_moves(&game->board,color,moves),action=-1;
    if(rng) {
        assert(count>0);double largest=-INFINITY,prob[DC_MAX_MOVES],sum=0;
        for(int i=0;i<count;i++) {
            prob[i]=p->net->decoder->output[dc_action(moves[i],color)];
            assert(isfinite(prob[i]));if(prob[i]>largest)largest=prob[i];
        }
        for(int i=0;i<count;i++){prob[i]=exp(prob[i]-largest);sum+=prob[i];}
        double target=(double)(dc_random(rng)>>11)*0x1.0p-53*sum;
        for(int i=0;i<count;i++){target-=prob[i];if(target<0)return dc_action(moves[i],color);}
        return dc_action(moves[count-1],color);
    }
    float best=-INFINITY;
    for(int i=0;i<count;i++) {
        int a=dc_action(moves[i],color);float score=p->net->decoder->output[a];
        if(score>best){best=score;action=a;}
    }
    return action;
}
int cpu_policy_action(void* pointer,DCGame* game,int color) {
    return cpu_policy_action_impl(pointer,game,color,NULL);
}
int cpu_policy_sample(void* pointer,DCGame* game,int color,uint64_t* rng) {
    return cpu_policy_action_impl(pointer,game,color,rng);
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
