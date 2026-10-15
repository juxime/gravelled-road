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
    dc_engine_close();
    // An unavailable engine is detectable and never becomes a random policy.
    setenv("DARKCHESS_ENGINE","/nonexistent/darkchess-engine",1);
    assert(dc_engine_action(&game.board)==-1);dc_engine_close();
    char settings[]="/tmp/darkchess-engine-settings-XXXXXX";
    int fd=mkstemp(settings);assert(fd>=0);FILE* file=fdopen(fd,"w");
    fputs("0 0.1 0.2\n",file);fclose(file);
    setenv("DARKCHESS_ENGINE_CURRICULUM_FILE",settings,1);
    float share=.05f,advice=.1f;
    assert(dc_engine_curriculum(&share,&advice)&&fabsf(share-.1f)<1e-6f&&fabsf(advice-.2f)<1e-6f);
    file=fopen(settings,"w");fputs("1 0.1 0.3\n",file);fclose(file);
    assert(dc_engine_curriculum(&share,&advice)&&fabsf(advice-.2f)<1e-6f);
    struct timespec delay={1,50000000};nanosleep(&delay,NULL);
    assert(dc_engine_curriculum(&share,&advice)&&fabsf(advice-.3f)<1e-6f);
    unlink(settings);unsetenv("DARKCHESS_ENGINE_CURRICULUM_FILE");
    puts("engine protocol, native legality, immutable learner observation: OK");
}
