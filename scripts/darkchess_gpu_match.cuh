#pragma once
#include "darkchess_gpu_policy.cuh"

// The game rules, legal moves and sampling match the CPU reference. Only the
// neural forward passes move to CUDA; every lane is a complete independent game.
static DCLeagueOpponentResult matchup(const char* candidate, int hidden, int layers,
        Opponent opponent, int games, int seed, float coefficient, int max_plies) {
    int batch = games < 256 ? games : 256;
    DCGpuPolicy a(candidate, hidden, layers, batch);
    DCGpuPolicy* b = opponent.random ? nullptr
        : new DCGpuPolicy(opponent.path, opponent.hidden, opponent.layers, batch);
    DCGpuPolicy* policies[2] = {&a, b};
    struct Lane {
        Env env = {};
        float observations[2][DC_LEGACY_OBS_SIZE] = {}, actions[2] = {}, rewards[2] = {}, terminals[2] = {};
        unsigned char masks[2][DC_ACTIONS] = {};
        uint64_t rng[2] = {};
        bool done = false;
    };
    std::vector<Lane> lanes(batch);
    DCLeagueOpponentResult result = {};
    for (int start = 0; start < games; start += batch) {
        int count = games - start < batch ? games - start : batch;
        a.reset(); if (b) b->reset();
        for (int i = 0; i < count; i++) {
            Lane& lane = lanes[i];
            lane = Lane{};
            Dict args = {};
            dict_set(&args, "num_agents", 2); dict_set(&args, "num_bots", 0);
            dict_set(&args, "bot_policy", 1); dict_set(&args, "max_plies", max_plies);
            dict_set(&args, "seed", seed);
            dict_set(&args,"visible_king_safety",dc_eval_visible_king_safety);
            puf_init(&lane.env, &args); dict_clear(&args);
            for (int side = 0; side < 2; side++) {
                lane.observations[side][DC_LOG_COEF_FEATURE] = logf(coefficient);
                lane.observations[side][DC_COEF_FEATURE] = coefficient;
                Agent& agent = lane.env.agents[side];
                agent.observations = lane.observations[side]; agent.actions = &lane.actions[side];
                agent.rewards = &lane.rewards[side]; agent.terminals = &lane.terminals[side];
                agent.action_mask = lane.masks[side];
            }
            puf_reset(&lane.env);
            lane.env.num_bots = opponent.random;
            int game = start + i;
            lane.env.agent_color[0] = game % 2 ? -1 : 1;
            lane.env.agent_color[1] = -lane.env.agent_color[0];
            dc_write_observations(&lane.env);
            uint64_t paired = ((uint64_t)(unsigned int)seed << 32)
                ^ ((uint64_t)(game / 2 + 1) * UINT64_C(0x9e3779b97f4a7c15));
            for (int side = 0; side < 2; side++) lane.rng[side] = paired
                ^ (lane.env.agent_color[side] == 1 ? UINT64_C(0xa17ce54375b9812f) : UINT64_C(0x721c932aad587eff));
            if (opponent.random) lane.env.random_state = lane.rng[1];
        }
        int remaining = count;
        for (int ply = 0; remaining && ply < max_plies; ply++) {
            // Advance BOTH memories on every ply, including the non-moving side.
            for (int side = 0; side < 2; side++) {
                if (!policies[side]) continue;
                DCGpuPolicy& policy = *policies[side];
                for (int i = 0; i < count; i++) if (!lanes[i].done)
                    memcpy(policy.host_input.data() + (size_t)i * policy.observations,
                        lanes[i].observations[side], policy.observations * sizeof(float));
                policy.forward();
                for (int i = 0; i < count; i++) if (!lanes[i].done)
                    lanes[i].actions[side] = (float)sample_action(
                        policy.host_logits.data() + (size_t)i * (DC_ACTIONS + 1),
                        lanes[i].masks[side], &lanes[i].rng[side]);
            }
            for (int i = 0; i < count; i++) {
                Lane& lane = lanes[i];
                if (lane.done) continue;
                puf_step(&lane.env);
                if (!lane.terminals[0]) continue;
                lane.done = true; remaining--;
                int outcome = (int)lane.rewards[0];
                result.wins += outcome > 0; result.draws += outcome == 0; result.losses += outcome < 0;
                if ((start + i) % 2 == 0) {
                    result.white_wins += outcome > 0; result.white_draws += outcome == 0; result.white_losses += outcome < 0;
                } else {
                    result.black_wins += outcome > 0; result.black_draws += outcome == 0; result.black_losses += outcome < 0;
                }
                result.invalids += (int)lane.env.log.invalids;
                result.plies += lane.env.log.episode_length;
            }
        }
        assert(remaining == 0 && "GPU evaluation did not finish every game");
    }
    delete b;
    return result;
}
