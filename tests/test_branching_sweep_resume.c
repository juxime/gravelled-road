#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include "../src/sweep_resume.h"

static void put(Ini* ini,const char* full,const char* raw) {
    const char* split=strrchr(full,'.');char section[128];
    snprintf(section,sizeof(section),"%.*s",(int)(split-full),full);
    puf_ini_set(puf_ini_section(ini,section,1),split+1,raw);
}
#define puf_ini_put put

int main(void) {
    Ini current={0}, prior={0};
    puf_ini_put(&prior,"metrics.score","0.6");
    puf_ini_put(&prior,"metrics.uptime","20");
    float score,cost;
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==1);
    puf_ini_put(&current,"env.learner_black_percent","0.5");
    puf_ini_put(&current,"env.visible_king_safety","0");
    puf_ini_put(&current,"branching.enabled","0");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==1);
    puf_ini_put(&current,"env.visible_king_safety","1");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==-1);
    puf_ini_put(&prior,"env.visible_king_safety","1");
    puf_ini_put(&current,"env.learner_black_percent","0.75");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==-1);
    puf_ini_put(&prior,"env.learner_black_percent","0.75");
    puf_ini_put(&current,"branching.enabled","1");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==-1);
    puf_ini_put(&prior,"branching.enabled","1");
    puf_ini_put(&current,"branching.strategy","random");
    puf_ini_put(&prior,"branching.strategy","random");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==1);
    puf_ini_put(&current,"branching.strategy","entropy");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==-1);
    puf_ini_put(&prior,"branching.strategy","entropy");
    puf_ini_put(&current,"branching.distinct_first_moves","1");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==-1);
    puf_ini_put(&prior,"branching.distinct_first_moves","1");
    assert(sweep_history_read(&prior,&current,NULL,0,"score",NULL,&score,&cost)==1);
    puf_ini_free(&current);puf_ini_free(&prior);
    puts("Sweep histories reject mismatched branching, color and public-safety profiles");
}
