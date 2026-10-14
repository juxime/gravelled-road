#include "ocean/darkchess/darkchess.h"
#include "src/sweep_resume.h"

int main(void) {
    DCGame game;
    dc_reset(&game);
    unsigned char labels[2][64];
    for (int side = 0; side < 2; side++) {
        int color = side ? -1 : 1;
        char view[65];
        float observations[DC_OBS_SIZE];
        dc_view(&game.board, color, view);
        dc_encode_view(view, color, 0, 0, observations);
        dc_reconstruction_targets(&game.board, view, color, labels[side]);
        int empty = 0, pieces = 0, ignored = 0;
        for (int square = 0; square < 64; square++) {
            int hidden = observations[square * 14 + 13] == 1;
            assert(hidden == (labels[side][square] != DC_RECON_IGNORE));
            ignored += !hidden;
            empty += hidden && labels[side][square] == 0;
            pieces += hidden && labels[side][square] > 0;
        }
        assert(empty == 16 && pieces == 16 && ignored == 32);
        assert(labels[side][7 * 8 + 4] == DC_KING);
    }
    assert(memcmp(labels[0], labels[1], 64) == 0 && "Black rank orientation differs from observations");

    // Change a hidden enemy piece without changing anything observable.
    DCBoard changed = game.board;
    changed.cells[56] = -DC_QUEEN;
    char before_view[65], after_view[65];
    float before_obs[DC_OBS_SIZE], after_obs[DC_OBS_SIZE];
    unsigned char before_target[64], after_target[64];
    dc_view(&game.board, 1, before_view); dc_view(&changed, 1, after_view);
    dc_encode_view(before_view, 1, 0, 0, before_obs); dc_encode_view(after_view, 1, 0, 0, after_obs);
    dc_reconstruction_targets(&game.board, before_view, 1, before_target);
    dc_reconstruction_targets(&changed, after_view, 1, after_target);
    assert(memcmp(before_obs, after_obs, sizeof(before_obs)) == 0);
    assert(before_target[56] == DC_ROOK && after_target[56] == DC_QUEEN);

    Env env = {0}; Dict args = {0};
    dict_set(&args, "num_agents", 2); dict_set(&args, "num_bots", 0);
    dict_set(&args, "bot_policy", 1); dict_set(&args, "max_plies", 10000); dict_set(&args, "seed", 73);
    puf_init(&env, &args); dict_clear(&args);
    float obs[2][DC_OBS_SIZE], actions[2], rewards[2], terminals[2];
    unsigned char masks[2][DC_ACTIONS], targets[2][64];
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i]; env.agents[i].actions = actions + i;
        env.agents[i].rewards = rewards + i; env.agents[i].terminals = terminals + i;
        env.agents[i].action_mask = masks[i]; env.agents[i].auxiliary_targets = targets[i];
    }
    puf_reset(&env);
    for (int step = 0; step < 1000; step++) {
        for (int side = 0; side < 2; side++) {
            char view[65]; unsigned char expected[64];
            dc_view(&env.game.board, env.agent_color[side], view);
            dc_reconstruction_targets(&env.game.board, view, env.agent_color[side], expected);
            assert(memcmp(expected, targets[side], 64) == 0);
            int selected = -1;
            for (int a = 0; a < DC_ACTIONS; a++) if (masks[side][a]) { selected = a; break; }
            assert(selected >= 0); actions[side] = selected;
        }
        puf_step(&env);
    }
    assert(env.log.invalids == 0);

    Ini old = {0}, current = {0};
    puf_ini_load_env(&old, "darkchess", 0, NULL); puf_ini_load_env(&current, "darkchess", 0, NULL);
    Dict* metrics = puf_ini_section(&old, "metrics", 1);
    puf_ini_set(metrics, "score", "0.5"); puf_ini_set(metrics, "uptime", "1");
    float score, cost, value;
    assert(sweep_history_read(&old, &current, NULL, 0, "score", NULL, &score, &cost) == 1);
    puf_ini_put(&current, "auxiliary.board_reconstruction", "1");
    assert(sweep_history_read(&old, &current, NULL, 0, "score", NULL, &score, &cost) == -1);
    puf_ini_put(&old, "auxiliary.board_reconstruction", "1");
    puf_ini_put(&old, "train.reconstruction_lambda", "0.1");
    puf_ini_put(&current, "train.reconstruction_lambda", "0.2");
    assert(sweep_history_read(&old, &current, NULL, 0, "score", NULL, &score, &cost) == -1);
    SweepParam param = {"train", "reconstruction_lambda"};
    assert(sweep_history_read(&old, &current, &param, 1, "score", &value, &score, &cost) == 1);
    assert(fabsf(value - 0.1f) < 1e-6);
    puts("Reconstruction labels: perspective, hidden-only masking, no observation leakage, temporal alignment, sweep isolation passed");
    return 0;
}
