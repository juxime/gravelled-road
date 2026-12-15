#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include "../src/sweep_resume.h"
#include "../src/sweep_retention.h"

int main(void) {
    Ini config = {0}, trial = {0};
    puf_ini_load_file(&config, "logs/job_59199/darkchess/sweep_1791820358008_0005.ini");
    puf_ini_load_file(&trial, "logs/job_59199/darkchess/sweep_1791820358008_0005.ini");
    SweepParam params[] = {{"train", "total_timesteps"}, {"policy", "hidden_size"},
        {"policy", "num_layers"}, {"train", "learning_rate"}, {"train", "gamma"},
        {"train", "gae_lambda"}, {"env", "entropy_min"}, {"env", "entropy_max"}};
    float values[8], score, cost;
    assert(sweep_history_read(&trial, &config, params, 8,
        "selfplay/bot_ladder_perf", values, &score, &cost) == 1);
    assert(fabsf(score - 0.86230075f) < 1e-6f && cost > 0);
    assert(values[1] == 128 && values[2] == 3);
    // Partial trials and corrupted final metrics cannot pollute the surrogate.
    Ini partial = {0};
    assert(sweep_history_read(&partial, &config, params, 8,
        "selfplay/bot_ladder_perf", values, &score, &cost) == 0);
    Dict* metrics = puf_ini_section(&trial, "metrics", 0);
    dict_set(metrics, "selfplay/bot_ladder_perf", NAN);
    assert(sweep_history_read(&trial, &config, params, 8,
        "selfplay/bot_ladder_perf", values, &score, &cost) == 0);
    dict_set(metrics, "selfplay/bot_ladder_perf", 0.8);
    puf_ini_put(&trial, "sweep.train.learning_rate.min", "0.001");
    assert(sweep_history_read(&trial, &config, params, 8,
        "selfplay/bot_ladder_perf", values, &score, &cost) == -1);
    puf_ini_free(&trial);
    struct dirent** entries = NULL;
    int n = scandir("logs/job_59199/darkchess", &entries, sweep_ini_filter, alphasort);
    assert(n == 24);
    for (int i = 0; i < n; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "logs/job_59199/darkchess/%s", entries[i]->d_name);
        Ini prior = {0};
        puf_ini_load_file(&prior, path);
        assert(sweep_history_read(&prior, &config, params, 8,
            "selfplay/bot_ladder_perf", values, &score, &cost) == 1);
        puf_ini_free(&prior);
        free(entries[i]);
    }
    free(entries);
    puf_ini_free(&config);

    float scores[8] = {9, 8, 1, 2, 3, 4, 5, 6};
    int top[2], cursor = 0;
    assert(sweep_top_indices(scores, 8, 2, top) == 2);
    assert(top[0] == 0 && top[1] == 1);
    int seen[8] = {0};
    for (int i = 0; i < 60; i++) {
        int slot = sweep_retention_slot(8, top, 2, &cursor);
        assert(slot >= 2 && slot < 8);
        seen[slot]++;
    }
    for (int i = 2; i < 8; i++) assert(seen[i] == 10);
    scores[4] = 10;
    sweep_top_indices(scores, 8, 2, top);
    assert(top[0] == 4 && top[1] == 0);
    scores[4] = -1; // Updating an existing observation also repairs elite ranks.
    sweep_top_indices(scores, 8, 2, top);
    assert(top[0] == 0 && top[1] == 1);
    puts("Sweep resume: leader import, incomplete/NaN/schema rejection, bounded retention passed");
    return 0;
}
