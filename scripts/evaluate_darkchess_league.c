// Evaluation of exported policies against an immutable neural opponent pool.
// Both recurrent states advance on every ply, including the non-moving side.
#define _POSIX_C_SOURCE 200809L
#include "../ocean/darkchess/darkchess.h"
#include "../ocean/darkchess/league_result.h"
#ifndef DC_GPU_EVAL
#include "../src/puffercpu.c"
#else
#include <cuda_runtime.h>
#endif
#include <errno.h>
#include <limits.h>
#include <omp.h>
#include <unistd.h>

typedef struct {
    char name[64], path[4096];
    int hidden, layers, random;
} Opponent;

static int dc_eval_visible_king_safety=0;

static int number(const char* s, int lo, int hi) {
    char* end = NULL;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || !end || *end || value < lo || value > hi) {
        fprintf(stderr, "Invalid integer argument: %s\n", s);
        exit(2);
    }
    return (int)value;
}

#ifndef DC_GPU_EVAL
static PufferNet* policy_load(const char* path, int hidden, int layers, Weights** weights) {
    assert(hidden >= 8 && hidden <= 2048 && hidden % 8 == 0 && layers >= 1 && layers <= 16);
    struct stat st;
    size_t tail = (size_t)(DC_ACTIONS + 1) * hidden + (size_t)layers * 3 * hidden * hidden;
    if (stat(path, &st)) { perror(path); exit(2); }
    int input_size = st.st_size == (off_t)(((size_t)hidden * DC_LEGACY_OBS_SIZE + tail) * sizeof(float))
        ? DC_LEGACY_OBS_SIZE : DC_OBS_SIZE;
    size_t n = (size_t)hidden * input_size + tail;
    if (st.st_size != (off_t)(n * sizeof(float))) {
        fprintf(stderr, "Incorrect policy file size: %s\n", path);
        exit(2);
    }
    *weights = load_weights(path);
    if (!*weights) exit(2);
    for (size_t i = 0; i < n; i++) if (!isfinite((*weights)->data[i])) {
        fprintf(stderr, "Nonfinite policy weights: %s\n", path);
        exit(2);
    }
    int sizes[] = {DC_ACTIONS};
    return make_puffernet(*weights, 1, input_size, hidden, layers, sizes, 1);
}
#endif

static int sample_action(const float* logits, const unsigned char* mask, uint64_t* rng) {
    int ids[DC_MAX_MOVES], count = 0;
    for (int a = 0; a < DC_ACTIONS; a++) if (mask[a]) {
        assert(count < DC_MAX_MOVES);
        ids[count++] = a;
    }
    assert(count > 0);
    if (count == 1) return ids[0];
    double prob[DC_MAX_MOVES], largest = -INFINITY, sum = 0;
    for (int i = 0; i < count; i++) {
        prob[i] = logits[ids[i]];
        assert(isfinite(prob[i]));
        if (prob[i] > largest) largest = prob[i];
    }
    for (int i = 0; i < count; i++) { prob[i] = exp(prob[i] - largest); sum += prob[i]; }
    double target = (double)(dc_random(rng) >> 11) * 0x1.0p-53 * sum;
    for (int i = 0; i < count; i++) { target -= prob[i]; if (target < 0) return ids[i]; }
    return ids[count - 1];
}

#ifdef DC_GPU_EVAL
#include "darkchess_gpu_match.cuh"
#include "darkchess_reconstruction_record.cuh"
#else
static int policy_action(PufferNet* net, const float* observation,
        const unsigned char* mask, uint64_t* rng) {
    linear(net->encoder, (float*)observation);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    return sample_action(net->decoder->output, mask, rng);
}

static DCLeagueOpponentResult matchup(const char* candidate, int hidden, int layers,
        Opponent opponent, int games, int seed, float coefficient, int max_plies) {
    Weights *weights[2] = {0};
    PufferNet* nets[2] = {policy_load(candidate, hidden, layers, &weights[0]),
        opponent.random ? NULL : policy_load(opponent.path, opponent.hidden, opponent.layers, &weights[1])};
    Env env = {0};
    Dict args = {0};
    dict_set(&args, "num_agents", 2); dict_set(&args, "num_bots", 0);
    dict_set(&args, "bot_policy", 1); dict_set(&args, "max_plies", max_plies);
    dict_set(&args, "seed", seed); dict_set(&args, "entropy_min", coefficient);
    dict_set(&args,"visible_king_safety",dc_eval_visible_king_safety);
    dict_set(&args, "entropy_max", coefficient);
    puf_init(&env, &args); dict_clear(&args);
    float observations[2][DC_LEGACY_OBS_SIZE] = {{0}}, actions[2], rewards[2], terminals[2];
    unsigned char masks[2][DC_ACTIONS];
    for (int i = 0; i < 2; i++) {
        observations[i][DC_LOG_COEF_FEATURE] = logf(coefficient);
        observations[i][DC_COEF_FEATURE] = coefficient;
        env.agents[i].observations = observations[i]; env.agents[i].actions = &actions[i];
        env.agents[i].rewards = &rewards[i]; env.agents[i].terminals = &terminals[i];
        env.agents[i].action_mask = masks[i];
    }
    puf_reset(&env);
    env.num_bots = opponent.random;
    DCLeagueOpponentResult result = {0};
    for (int game = 0; game < games; game++) {
        env.agent_color[0] = game % 2 ? -1 : 1;
        env.agent_color[1] = -env.agent_color[0];
        dc_write_observations(&env);
        memset(nets[0]->mingru->state, 0, (size_t)hidden * layers * sizeof(float));
        if (nets[1]) memset(nets[1]->mingru->state, 0, (size_t)opponent.hidden * opponent.layers * sizeof(float));
        // Paired games share RNG streams by color. Identical policies therefore
        // produce complementary candidate outcomes and an exactly 0.5 score.
        uint64_t color_seed = ((uint64_t)(unsigned int)seed << 32)
            ^ ((uint64_t)(game / 2 + 1) * UINT64_C(0x9e3779b97f4a7c15));
        uint64_t rng[2];
        for (int i = 0; i < 2; i++) rng[i] = color_seed
            ^ (env.agent_color[i] == 1 ? UINT64_C(0xa17ce54375b9812f) : UINT64_C(0x721c932aad587eff));
        if (opponent.random) env.random_state = rng[1];
        do {
            for (int i = 0; i < 2; i++) if (nets[i])
                actions[i] = (float)policy_action(nets[i], observations[i], masks[i], &rng[i]);
            puf_step(&env);
        } while (!terminals[0]);
        int outcome = (int)rewards[0];
        result.wins += outcome > 0; result.draws += outcome == 0; result.losses += outcome < 0;
        if (game % 2 == 0) {
            result.white_wins += outcome > 0; result.white_draws += outcome == 0; result.white_losses += outcome < 0;
        } else {
            result.black_wins += outcome > 0; result.black_draws += outcome == 0; result.black_losses += outcome < 0;
        }
    }
    result.invalids = (int)env.log.invalids;
    result.plies = env.log.episode_length;
    for (int i = 0; i < 2; i++) if (nets[i]) { free_puffernet(nets[i]); free(weights[i]); }
    return result;
}
#endif

int main(int argc, char** argv) {
#ifdef DC_GPU_EVAL
    if (argc > 1 && !strcmp(argv[1], "record")) return record_reconstruction_game(argc, argv);
#endif
    if (argc != 9 && argc != 10) {
        fprintf(stderr, "Usage: league_eval WEIGHTS HIDDEN LAYERS LEAGUE.ini GAMES SEED THREADS REPORT.json [RESULT_FD]\n");
        return 2;
    }
    int hidden = number(argv[2], 8, 2048), layers = number(argv[3], 1, 16);
    int games = number(argv[5], 2, 1000000), seed = number(argv[6], 0, INT_MAX - DC_LEAGUE_MAX * 101);
    int threads = number(argv[7], 1, 8);
    if (games % 2 || hidden % 8) { fprintf(stderr, "Games must be even; hidden size must be a multiple of 8\n"); return 2; }
    Ini manifest = {0};
    puf_ini_load_file(&manifest, argv[4]);
    const char* id = puf_ini_get_str(&manifest, "league", "id");
    if (strlen(id) != 64 || strspn(id, "0123456789abcdef") != 64) return 2;
    float coefficient = puf_ini_get(&manifest, "league", "coefficient");
    Dict* league_section=puf_ini_section(&manifest,"league",0);
    dc_eval_visible_king_safety=dict_find(league_section,"visible_king_safety")
        ?dict_get(league_section,"visible_king_safety")!=0:0;
    int max_plies = puf_ini_get(&manifest, "league", "max_plies");
    assert(coefficient > 0 && isfinite(coefficient) && max_plies > 0 && max_plies <= DC_MAX_PLIES);
    Opponent opponents[DC_LEAGUE_MAX] = {0};
    int count = 0;
    for (int i = 0; i < manifest.num_sections; i++) {
        Dict* section = &manifest.sections[i];
        if (strncmp(section->name, "opponent.", 9)) continue;
        assert(count < DC_LEAGUE_MAX);
        Opponent* o = &opponents[count++];
        const char* name = section->name + 9;
        assert(strlen(name) < sizeof(o->name) && strspn(name, "abcdefghijklmnopqrstuvwxyz0123456789_-") == strlen(name));
        snprintf(o->name, sizeof(o->name), "%s", name);
        const char* path = dict_get_str(section, "weights");
        assert(strlen(path) < sizeof(o->path));
        snprintf(o->path, sizeof(o->path), "%s", path);
        o->random = !strcmp(path, "uniform_random");
        o->hidden = (int)dict_get(section, "hidden_size"); o->layers = (int)dict_get(section, "num_layers");
    }
    assert(count > 0);
    DCLeagueResult result = {.magic = DC_LEAGUE_MAGIC, .opponents = count, .games_per_opponent = games};
    snprintf(result.league_id, sizeof(result.league_id), "%s", id);
#ifdef DC_GPU_EVAL
    const char* offset = getenv("DARKCHESS_EVAL_GPU_OFFSET");
    int gpu = offset ? number(offset, 0, 1024) : 0;
    dc_cuda_check(cudaSetDevice(gpu));
#else
    int nthreads = threads < count ? threads : count;
    #pragma omp parallel for num_threads(nthreads)
#endif
    for (int i = 0; i < count; i++) result.results[i] = matchup(argv[1], hidden, layers,
        opponents[i], games, seed + i * 101, coefficient, max_plies);
    for (int i = 0; i < count; i++) {
        DCLeagueOpponentResult r = result.results[i];
        assert(r.wins + r.draws + r.losses == games && r.invalids == 0);
        result.score += (r.wins + 0.5 * r.draws) / games / count;
    }
    FILE* out = fopen(argv[8], "w");
    if (!out) { perror(argv[8]); return 1; }
    fprintf(out, "{\"league_id\":\"%s\",\"score\":%.12g,\"games_per_opponent\":%d,\"seed\":%d,\"coefficient\":%.9g,\"opponents\":[", id, result.score, games, seed, coefficient);
    for (int i = 0; i < count; i++) {
        DCLeagueOpponentResult r = result.results[i];
        fprintf(out, "%s{\"name\":\"%s\",\"wins\":%d,\"draws\":%d,\"losses\":%d,\"score\":%.12g,\"white\":[%d,%d,%d],\"black\":[%d,%d,%d],\"invalids\":%d,\"mean_plies\":%.9g}",
            i ? "," : "", opponents[i].name, r.wins, r.draws, r.losses,
            (r.wins + 0.5 * r.draws) / games, r.white_wins, r.white_draws, r.white_losses,
            r.black_wins, r.black_draws, r.black_losses, r.invalids, r.plies / games);
    }
#ifdef DC_GPU_EVAL
    fprintf(out, "],\"backend\":\"cuda_fp32\",\"gpu_offset\":%d}\n", gpu);
#else
    fputs("]}\n", out);
#endif
    assert(fclose(out) == 0);
    if (argc == 10) {
        int fd = number(argv[9], 3, INT_MAX);
        const char* data = (const char*)&result;
        size_t left = sizeof(result);
        while (left) {
            ssize_t n = write(fd, data, left);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return 1;
            left -= (size_t)n; data += n;
        }
        close(fd);
    }
    puf_ini_free(&manifest);
    return 0;
}
