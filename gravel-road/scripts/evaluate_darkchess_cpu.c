// Exact-episode CPU benchmark using the arena's native FP32 PufferNet runtime.
#include "../ocean/darkchess/darkchess.h"
#include "../src/puffercpu.c"
#include <time.h>

static int policy_action(PufferNet* net, const float* observation,
        const unsigned char* mask, uint64_t* random_state) {
    if (net) {
        linear(net->encoder, (float*)observation);
        mingru(net->mingru, net->encoder->output);
        linear(net->decoder, net->mingru->output);
    }
    int ids[DC_MAX_MOVES], count = 0;
    for (int i = 0; i < DC_ACTIONS; i++) if (mask[i]) {
        assert(count < DC_MAX_MOVES);
        ids[count++] = i;
    }
    assert(count > 0);
    if (count == 1) return ids[0];
    if (!net) return ids[dc_random(random_state) % count];
    double probabilities[DC_MAX_MOVES], maximum = -INFINITY, total = 0;
    for (int i = 0; i < count; i++) {
        double value = net->decoder->output[ids[i]];
        assert(isfinite(value));
        if (value > maximum) maximum = value;
        probabilities[i] = value;
    }
    for (int i = 0; i < count; i++) {
        probabilities[i] = exp(probabilities[i] - maximum);
        total += probabilities[i];
    }
    double target = (double)(dc_random(random_state) >> 11) * 0x1.0p-53 * total;
    for (int i = 0; i < count; i++) {
        target -= probabilities[i];
        if (target < 0) return ids[i];
    }
    return ids[count - 1];
}

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "Usage: eval_cpu WEIGHTS_OR_uniform HIDDEN LAYERS BOT GAMES SEED\n");
        return 2;
    }
    int hidden = atoi(argv[2]), layers = atoi(argv[3]), bot = atoi(argv[4]);
    int games = atoi(argv[5]), seed = atoi(argv[6]);
    assert(hidden >= 8 && hidden <= 2048 && hidden % 8 == 0);
    assert(layers >= 1 && layers <= 16 && games >= 2 && games % 2 == 0);
    assert(bot == 1 || bot == 2);
    int learned = strcmp(argv[1], "uniform") != 0;
    Weights* weights = NULL;
    PufferNet* net = NULL;
    if (learned) {
        size_t count = (size_t)hidden * DC_OBS_SIZE + (size_t)(DC_ACTIONS + 1) * hidden
            + (size_t)layers * 3 * hidden * hidden;
        struct stat info;
        assert(stat(argv[1], &info) == 0 && info.st_size == (off_t)(count * sizeof(float)));
        weights = load_weights(argv[1]);
        assert(weights);
        for (size_t i = 0; i < count; i++) assert(isfinite(weights->data[i]));
        int sizes[1] = {DC_ACTIONS};
        net = make_puffernet(weights, 1, DC_OBS_SIZE, hidden, layers, sizes, 1);
    }
    Env env = {0};
    Dict args = {0};
    dict_set(&args, "num_agents", 1);
    dict_set(&args, "num_bots", 1);
    dict_set(&args, "bot_policy", bot);
    dict_set(&args, "max_plies", DC_MAX_PLIES);
    dict_set(&args, "seed", seed);
    dict_set(&args, "entropy_min", 0.001);
    dict_set(&args, "entropy_max", 0.001);
    puf_init(&env, &args);
    dict_clear(&args);
    float observation[DC_OBS_SIZE], action, reward, terminal;
    unsigned char mask[DC_ACTIONS];
    env.agents[0].observations = observation;
    env.agents[0].actions = &action;
    env.agents[0].rewards = &reward;
    env.agents[0].terminals = &terminal;
    env.agents[0].action_mask = mask;
    puf_reset(&env);
    uint64_t actor_rng = (uint64_t)(unsigned int)seed ^ UINT64_C(0x24c1554f97a38e62);
    int outcomes[2][3] = {{0}}; // Each color: losses, draws, wins.
    clock_t started = clock();
    for (int game = 0; game < games; game++) {
        int color = game % 2 ? -1 : 1;
        env.agent_color[0] = color;
        env.agent_color[1] = -color;
        dc_write_observations(&env);
        if (net) memset(net->mingru->state, 0, (size_t)layers * hidden * sizeof(float));
        do {
            action = (float)policy_action(net, observation, mask, &actor_rng);
            puf_step(&env);
        } while (!terminal);
        outcomes[game % 2][(int)reward + 1]++;
        if ((game + 1) % 250 == 0) {
            fprintf(stderr, "games=%d/%d score=%.4f cpu_seconds=%.1f\n", game + 1, games,
                env.log.perf / env.log.n, (double)(clock() - started) / CLOCKS_PER_SEC);
        }
    }
    printf("{\"policy\":\"%s\",\"opponent\":\"%s\",\"games\":%d,"
        "\"wins\":%.0f,\"draws\":%.0f,\"losses\":%.0f,\"score\":%.9f,"
        "\"white\":{\"wins\":%d,\"draws\":%d,\"losses\":%d},"
        "\"black\":{\"wins\":%d,\"draws\":%d,\"losses\":%d},"
        "\"invalid_actions\":%.0f,\"mean_plies\":%.4f,\"seed\":%d,"
        "\"coefficient\":0.001,\"sampling_temperature\":1,\"cpu_seconds\":%.3f}\n",
        learned ? "leader" : "uniform", bot == 1 ? "uniform" : "greedy", games,
        env.log.wins, env.log.draws, env.log.losses, (double)env.log.perf / env.log.n,
        outcomes[0][2], outcomes[0][1], outcomes[0][0],
        outcomes[1][2], outcomes[1][1], outcomes[1][0],
        env.log.invalids, env.log.episode_length / env.log.n, seed,
        (double)(clock() - started) / CLOCKS_PER_SEC);
    if (net) free_puffernet(net);
    free(weights);
    return 0;
}
