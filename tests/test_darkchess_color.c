#include "ocean/darkchess/darkchess.h"

static int action(DCGame* game,const char* uci) {
    DCMove moves[DC_MAX_MOVES]; char text[6];
    int n=dc_moves(&game->board,game->board.turn,moves);
    for(int i=0;i<n;i++) {dc_uci(moves[i],text);if(!strcmp(text,uci)) return dc_action(moves[i],game->board.turn);}
    assert(0); return -1;
}

int main(void) {
    DCGame game; dc_reset(&game);
    const char* opening[]={"b1c3","b8c6","c3b5","c6b4","e2e3","e7e6","d1h5","d8h4","h5f7"};
    for(int i=0;i<9;i++) {assert(dc_step(&game,action(&game,opening[i]),10000)==0);assert(!game.board.done);}
    char view[65];float obs[DC_OBS_SIZE];unsigned char mask[DC_ACTIONS]={0},filtered[DC_ACTIONS];
    dc_view(&game.board,-1,view);dc_encode_view(view,-1,game.board.ply,0,obs);
    DCMove moves[DC_MAX_MOVES];int n=dc_moves(&game.board,-1,moves);
    for(int i=0;i<n;i++) mask[dc_action(moves[i],-1)]=1;
    assert(dc_visible_safety_mask(obs,mask,filtered)>0);
    assert(mask[action(&game,"h4f2")]&&!filtered[action(&game,"h4f2")]);
    assert(filtered[action(&game,"e8f7")]);
    assert(filtered[action(&game,"e8d8")]);
    // Fast attack detection agrees with the public-board move-generator oracle.
    DCBoard known={0};known.turn=1;known.ep=-1;
    int king=-1;
    for(int s=0;s<64;s++) {
        int p=dc_symbol(view[s^56]);known.cells[s]=p==DC_UNKNOWN?p:-p;
        if(known.cells[s]==DC_KING) king=s;
    }
    assert(king>=0);
    DCMove replies[DC_MAX_MOVES];int count=dc_moves(&known,-1,replies),attacked=0;
    for(int i=0;i<count;i++) attacked|=replies[i].to==king;
    assert(dc_visible_king_attacked(&known,king)==attacked);

    Env env={0};Dict args={0};dict_set(&args,"num_agents",2);dict_set(&args,"num_bots",0);
    dict_set(&args,"bot_policy",1);dict_set(&args,"max_plies",10000);dict_set(&args,"seed",73);
    dict_set(&args,"learner_black_percent",0.75);dict_set(&args,"visible_king_safety",1);
    puf_init(&env,&args);dict_clear(&args);
    float observations[2][DC_OBS_SIZE],actions[2],rewards[2],terminals[2];unsigned char masks[2][DC_ACTIONS];
    for(int i=0;i<2;i++) {
        env.agents[i].observations=observations[i];env.agents[i].actions=actions+i;
        env.agents[i].rewards=rewards+i;env.agents[i].terminals=terminals+i;env.agents[i].action_mask=masks[i];
    }
    int black=0;
    for(int i=0;i<10000;i++) {puf_reset(&env);black+=env.agent_color[0]==-1;}
    assert(black>7300&&black<7700);
    env.learner_black_percent=1;
    for(int i=0;i<100;i++) {puf_reset(&env);assert(env.agent_color[0]==-1);}
    env.learner_black_percent=0;
    for(int i=0;i<100;i++) {puf_reset(&env);assert(env.agent_color[0]==1);}
    // Terminal accounting uses the old color, even when same-step reset swaps it.
    actions[0]=NAN;actions[1]=NAN;puf_step(&env);
    assert(env.log.white_episodes==1&&env.log.black_episodes==0&&env.log.white_steps==1);
    puts("Visible-only king safety, Black curriculum, and color accounting passed");
}
