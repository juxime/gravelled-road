// Isolated paired-color games against a local, privileged UCI opponent.
#define DC_GPU_EVAL
#define main dc_unused_league_main
#include "evaluate_darkchess_league.c"
#undef main
#include <chrono>
#include <memory>

int main(int argc,char** argv) {
    if(argc!=5&&argc!=6){fprintf(stderr,"Usage: benchmark_engine WEIGHTS GAMES SEED BOT_POLICY [FROZEN_BASELINE]\n");return 2;}
    const int games=number(argv[2],2,4096),seed=number(argv[3],1,2000000000),bot=number(argv[4],2,3);
    assert(games%2==0);
    const int batch=games<32?games:32;
    const int opening_moves=dc_engine_number("DARKCHESS_ENGINE_OPENING_MOVES",0,DC_MAX_PLIES);
    DCGpuPolicy policy(argv[1],512,4,batch);
    std::unique_ptr<DCGpuPolicy> foundation;
    if(argc==6)foundation.reset(new DCGpuPolicy(argv[5],512,4,batch));
    struct Lane {
        Env env={};float obs[2][DC_OBS_SIZE]={},actions[2]={},rewards[2]={},terminals[2]={};
        unsigned char mask[2][DC_ACTIONS]={};uint64_t rng=0;bool done=false;
    };
    std::vector<Lane> lanes(batch);
    int outcomes[2][3]={};long plies=0;double calls=0,engine_seconds=0,errors=0,terminals=0,invalids=0;
    auto began=std::chrono::steady_clock::now();
    for(int start=0;start<games;start+=batch) {
        const int count=games-start<batch?games-start:batch;policy.reset();if(foundation)foundation->reset();
        for(int i=0;i<count;i++) {
            Lane& l=lanes[i];l=Lane{};l.env.rng=(unsigned int)((start+i)/2+1);Dict args={};
            dict_set(&args,"num_agents",2);dict_set(&args,"num_bots",0);dict_set(&args,"bot_policy",bot);
            const char* probability=getenv("DARKCHESS_ENGINE_MOVE_PROBABILITY");
            dict_set(&args,"engine_move_probability",probability?atof(probability):1);
            const char* skill=getenv("DARKCHESS_ENGINE_SKILL");
            dict_set(&args,"engine_skill",skill?atoi(skill):0);
            dict_set(&args,"engine_neural_fallback",foundation?1:0);
            dict_set(&args,"engine_opening_moves",opening_moves);
            dict_set(&args,"max_plies",10000);dict_set(&args,"seed",seed);puf_init(&l.env,&args);dict_clear(&args);
            for(int s=0;s<2;s++) {
                l.env.agents[s].observations=l.obs[s];l.env.agents[s].actions=&l.actions[s];
                l.env.agents[s].rewards=&l.rewards[s];l.env.agents[s].terminals=&l.terminals[s];
                l.env.agents[s].action_mask=l.mask[s];
            }
            puf_reset(&l.env);l.env.agent_color[0]=(start+i)%2?-1:1;
            l.env.agent_color[1]=-l.env.agent_color[0];l.env.num_bots=1;dc_write_observations(&l.env);
            l.rng=((uint64_t)seed<<32)^((uint64_t)((start+i)/2+1)*UINT64_C(0x9e3779b97f4a7c15));
        }
        int remaining=count;
        for(int ply=0;remaining&&ply<DC_MAX_PLIES;ply++) {
            for(int i=0;i<count;i++)if(!lanes[i].done)
                memcpy(policy.host_input.data()+(size_t)i*DC_OBS_SIZE,lanes[i].obs[0],DC_OBS_SIZE*sizeof(float));
            if(foundation) {
                for(int i=0;i<count;i++)if(!lanes[i].done)
                    memcpy(foundation->host_input.data()+(size_t)i*DC_OBS_SIZE,lanes[i].obs[1],DC_OBS_SIZE*sizeof(float));
                foundation->forward();
            }
            policy.forward();
            for(int i=0;i<count;i++) {
                Lane& l=lanes[i];if(l.done)continue;
                l.actions[0]=(float)sample_action(policy.host_logits.data()+(size_t)i*(DC_ACTIONS+1),l.mask[0],&l.rng);
                if(foundation)l.actions[1]=(float)sample_action(foundation->host_logits.data()+(size_t)i*(DC_ACTIONS+1),l.mask[1],&l.rng);
                puf_step(&l.env);
                if(!l.terminals[0])continue;
                l.done=true;remaining--;outcomes[(start+i)%2][(int)l.rewards[0]+1]++;
                plies+=(long)l.env.log.episode_length;
                calls+=l.env.log.engine_moves;engine_seconds+=l.env.log.engine_seconds;
                errors+=l.env.log.engine_errors;terminals+=l.env.log.engine_terminals;
                invalids+=l.env.log.invalids;
            }
        }
        assert(!remaining);
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    printf("{\"games\":%d,\"bot_policy\":%d,\"opening_moves\":%d,\"wins\":%d,\"draws\":%d,\"losses\":%d,"
        "\"white\":[%d,%d,%d],\"black\":[%d,%d,%d],\"plies\":%ld,\"elapsed_seconds\":%.6f,"
        "\"engine_calls\":%.0f,\"engine_seconds\":%.6f,\"engine_errors\":%.0f,\"engine_native_terminals\":%.0f,\"invalids\":%.0f}\n",
        games,bot,opening_moves,outcomes[0][2]+outcomes[1][2],outcomes[0][1]+outcomes[1][1],outcomes[0][0]+outcomes[1][0],
        outcomes[0][2],outcomes[0][1],outcomes[0][0],outcomes[1][2],outcomes[1][1],outcomes[1][0],plies,elapsed,calls,engine_seconds,errors,terminals,invalids);
    dc_engine_close();
}
