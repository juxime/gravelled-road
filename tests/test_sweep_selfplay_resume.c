#define _DEFAULT_SOURCE
#include <assert.h>
#include "../src/sweep_resume.h"

int main(void) {
    Ini current = {0};
    puf_ini_load_file(&current, "logs/darkchess_selfplay/darkchess/sweep_1791820358008_0005.ini");
    struct dirent** entries = NULL;
    int n = scandir("logs/darkchess_selfplay/darkchess", &entries, sweep_ini_filter, alphasort);
    assert(n >= 4);
    const char* keys[] = {"eval_bot_games", "eval_games", "eval_league_games", "eval_league_seed",
        "eval_league_threads", "eval_league_manifest", "eval_league_id", "eval_league_binary"};
    SweepParam params[] = {{"train", "total_timesteps"}, {"policy", "hidden_size"},
        {"policy", "num_layers"}, {"train", "learning_rate"}, {"train", "gamma"},
        {"train", "gae_lambda"}, {"env", "entropy_min"}, {"env", "entropy_max"}};
    for (int i = 0; i < n; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "logs/darkchess_selfplay/darkchess/%s", entries[i]->d_name);
        Ini old = {0};
        puf_ini_load_file(&old, path);
        if (!i) for (size_t j = 0; j < sizeof(keys) / sizeof(keys[0]); j++) {
            char key[160]; snprintf(key, sizeof(key), "selfplay.%s", keys[j]);
            puf_ini_put(&current, key, puf_ini_get_str(&old, "selfplay", keys[j]));
        }
        float values[8], score, cost;
        assert(sweep_history_read(&old, &current, params, 8,
            "selfplay/league_score", values, &score, &cost) == 1);
        assert(score >= 0 && score <= 1 && cost > 0);
        puf_ini_put(&old, "selfplay.eval_league_id", "different-opponents");
        assert(sweep_history_read(&old, &current, params, 8,
            "selfplay/league_score", values, &score, &cost) == -1);
        puf_ini_free(&old);
        free(entries[i]);
    }
    Ini baseline = {0};
    puf_ini_load_file(&baseline, "logs/job_59199/darkchess/sweep_1791820358008_0005.ini");
    float values[8], score, cost;
    assert(sweep_history_read(&baseline, &current, params, 8,
        "selfplay/league_score", values, &score, &cost) == 0);
    puf_ini_free(&baseline); puf_ini_free(&current); free(entries);
    printf("Self-play resume: %d rescored trials imported; mixed objectives and changed pools rejected\n", n);
    return 0;
}
