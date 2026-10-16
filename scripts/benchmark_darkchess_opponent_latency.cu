// Frozen GPU inference is reported both per batch and amortized per seat.
#define DC_GPU_EVAL
#define main unused_league_main
#include "evaluate_darkchess_league.c"
#undef main
#include <chrono>
#include <algorithm>
#include <numeric>

int main(int argc,char** argv) {
    assert(argc==2);
    for(int batch:{1,73,512}) {
        DCGpuPolicy policy(argv[1],512,4,batch);
        DCGame game;dc_reset(&game);uint64_t rng=73;
        for(int i=0;i<batch;i++) {
            char view[65];dc_view(&game.board,game.board.turn,view);
            dc_encode_view(view,game.board.turn,game.board.ply,0,policy.host_input.data()+(long)i*DC_OBS_SIZE);
            DCMove moves[DC_MAX_MOVES];int n=dc_moves(&game.board,game.board.turn,moves);
            dc_step(&game,dc_action(moves[dc_random(&rng)%n],game.board.turn),10000);
            if(game.board.done)dc_reset(&game);
        }
        for(int i=0;i<10;i++)policy.forward();
        std::vector<double> seconds;
        for(int i=0;i<100;i++) {
            auto start=std::chrono::steady_clock::now();policy.forward();
            seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        }
        std::sort(seconds.begin(),seconds.end());
        double mean=std::accumulate(seconds.begin(),seconds.end(),0.0)/seconds.size();
        double p95=seconds[94];
        printf("{\"batch\":%d,\"samples\":100,\"mean_batch_seconds\":%.9f,\"p95_batch_seconds\":%.9f,"
            "\"mean_amortized_seconds\":%.9f,\"p95_amortized_seconds\":%.9f}\n",batch,mean,p95,mean/batch,p95/batch);
    }
}
