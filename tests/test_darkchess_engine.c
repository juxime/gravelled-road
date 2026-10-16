#define _POSIX_C_SOURCE 200809L
#define PUFFER_HEADLESS
#include "../ocean/darkchess/darkchess.h"

int main(void) {
    DCGame game;dc_reset(&game);char fen[128];dc_engine_fen(&game.board,fen);
    assert(!strcmp(fen,"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
    DCBoard original=game.board;
    float before[DC_OBS_SIZE],after[DC_OBS_SIZE];char view[65];
    dc_view(&game.board,1,view);dc_encode_view(view,1,0,0,before);
    int action=dc_engine_action(&game.board);assert(action>=0);
    assert(!memcmp(&original,&game.board,sizeof(original)));
    dc_view(&game.board,1,view);dc_encode_view(view,1,0,0,after);
    assert(!memcmp(before,after,sizeof(before)));
    assert(dc_step(&game,action,10000)>=0);
    dc_engine_fen(&game.board,fen);assert(strstr(fen," b KQkq "));
    action=dc_engine_action(&game.board);assert(action>=0);
    assert(dc_step(&game,action,10000)>=0);
    assert(dc_engine_action_at_skill(&game.board,2)>=0&&dc_uci_client.skill==2);
    assert(dc_engine_action_at_skill(&game.board,0)>=0&&dc_uci_client.skill==0);
    setenv("DARKCHESS_ENGINE_CACHE","1",1);
    unsigned long hits=dc_engine_cache_hits;
    for(int i=0;i<10;i++)assert(dc_engine_action_at_skill(&game.board,0)>=0);
    assert(dc_engine_cache_hits>=hits+6);
    hits=dc_engine_cache_hits;
    assert(dc_engine_action_at_skill(&game.board,2)>=0&&dc_engine_cache_hits==hits);
    unsetenv("DARKCHESS_ENGINE_CACHE");
    dc_engine_close();
    // An unavailable engine is detectable and never becomes a random policy.
    setenv("DARKCHESS_ENGINE","/nonexistent/darkchess-engine",1);
    assert(dc_engine_action(&game.board)==-1);dc_engine_close();
    char settings[]="/tmp/darkchess-engine-settings-XXXXXX";
    int fd=mkstemp(settings);assert(fd>=0);FILE* file=fdopen(fd,"w");
    fputs("0 0.1 0.2\n",file);fclose(file);
    setenv("DARKCHESS_ENGINE_CURRICULUM_FILE",settings,1);
    float share=.05f,advice=.1f;int skill=0,neural=0,opening=5;
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&opening)&&fabsf(share-.1f)<1e-6f&&fabsf(advice-.2f)<1e-6f);
    file=fopen(settings,"w");fputs("1 0.1 0.3\n",file);fclose(file);
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&opening)&&fabsf(advice-.2f)<1e-6f);
    struct timespec delay={1,50000000};nanosleep(&delay,NULL);
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&opening)&&fabsf(advice-.3f)<1e-6f);
    file=fopen(settings,"w");fputs("2 0.15 0.1 2 1\n",file);fclose(file);
    nanosleep(&delay,NULL);
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&opening)&&skill==2&&neural==1);
    file=fopen(settings,"w");fputs("3 0.25 0.4 2 1 7\n",file);fclose(file);
    nanosleep(&delay,NULL);
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&opening)&&opening==7&&fabsf(share-.25f)<1e-6f);
    int mixed_opening=0;
    assert(dc_engine_curriculum(&share,&advice,&skill,&neural,&mixed_opening)&&mixed_opening==0);
    Env env={0};env.bot_policy=3;env.engine_move_probability=0;env.engine_neural_fallback=1;
    env.game=game;float neural_action=(float)action;env.agents[1].actions=&neural_action;
    assert(dc_bot_action(&env)==action);
    // The opening limit counts opponent turns across calls, not total plies.
    // A missing engine records errors for exactly N attempts, then uses the
    // validated neural action even when the mixed advice probability is one.
    env.engine_opening_moves=5;env.engine_move_probability=1;env.opponent_moves=0;
    for(int i=0;i<8;i++)assert(dc_bot_action(&env)==action);
    assert(env.log.engine_moves==5&&env.log.engine_errors==5);
    assert(env.opponent_moves==8);
    unlink(settings);unsetenv("DARKCHESS_ENGINE_CURRICULUM_FILE");
    puts("engine protocol, native legality, immutable learner observation: OK");
}
