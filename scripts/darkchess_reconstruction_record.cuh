#pragma once

// One recorded game; every frame describes the board BEFORE its chosen action.
static int record_reconstruction_game(int argc, char** argv) {
    if (argc != 13 && argc != 14) {
        fprintf(stderr, "Usage: gpu_eval record MODEL HEAD H L OPPONENT OH OL SEED white|black MAX_PLIES OUT.json\n");
        return 2;
    }
    int h = number(argv[4], 8, 2048), layers = number(argv[5], 1, 16);
    int oh = number(argv[7], 8, 2048), ol = number(argv[8], 1, 16);
    int seed = number(argv[9], 0, INT_MAX - 808), max_plies = number(argv[11], 1, DC_MAX_PLIES);
    if (strcmp(argv[10], "white") && strcmp(argv[10], "black")) return 2;
    int color = !strcmp(argv[10], "white") ? 1 : -1;
    FILE* head = fopen(argv[3], "rb");
    assert(head && "Reconstruction sidecar is required for recordings");
    uint32_t header[4];
    assert(fread(header, sizeof(header), 1, head) == 1 && header[0] == DC_RECON_MAGIC
        && header[1] == 1 && header[2] == (uint32_t)h && header[3] == DC_RECON_OUTPUTS);
    std::vector<float> head_weights((size_t)DC_RECON_OUTPUTS * (h + 1));
    assert(fread(head_weights.data(), sizeof(float), head_weights.size(), head) == head_weights.size()
        && fgetc(head) == EOF);
    fclose(head);
    for (float x : head_weights) assert(std::isfinite(x));
    DCGpuPolicy learner(argv[2], h, layers, 1);
    bool random = !strcmp(argv[6], "uniform_random");
    DCGpuPolicy* opponent = random ? nullptr : new DCGpuPolicy(argv[6], oh, ol, 1);
    Env env = {};
    Dict args = {};
    dict_set(&args, "num_agents", 2); dict_set(&args, "num_bots", 0);
    dict_set(&args, "bot_policy", 1); dict_set(&args, "max_plies", max_plies);
    dict_set(&args, "seed", seed);
    dict_set(&args,"visible_king_safety",argc==14?number(argv[13],0,1):0);
    puf_init(&env, &args); dict_clear(&args);
    float obs[2][DC_LEGACY_OBS_SIZE] = {}, actions[2] = {}, rewards[2] = {}, terminals[2] = {};
    unsigned char masks[2][DC_ACTIONS] = {};
    for (int side = 0; side < 2; side++) {
        obs[side][DC_LOG_COEF_FEATURE] = logf(0.001f); obs[side][DC_COEF_FEATURE] = 0.001f;
        env.agents[side].observations = obs[side]; env.agents[side].actions = &actions[side];
        env.agents[side].rewards = &rewards[side]; env.agents[side].terminals = &terminals[side];
        env.agents[side].action_mask = masks[side];
    }
    puf_reset(&env);
    env.agent_color[0] = color; env.agent_color[1] = -color;
    dc_write_observations(&env);
    uint64_t rng[2] = {((uint64_t)seed << 32) ^ UINT64_C(0xa17ce54375b9812f),
                       ((uint64_t)seed << 32) ^ UINT64_C(0x721c932aad587eff)};
    env.random_state = rng[1];
    FILE* out = fopen(argv[12], "w");
    assert(out);
    fprintf(out, "{\"format\":1,\"color\":\"%s\",\"seed\":%d,\"hidden\":%d,\"layers\":%d,\"classes\":[\"empty\",\"pawn\",\"knight\",\"bishop\",\"rook\",\"queen\",\"king\"],\"frames\":[",
        argv[10], seed, h, layers);
    int frames = 0, outcome = 0;
    while (frames < max_plies) {
        memcpy(learner.host_input.data(), obs[0], learner.observations * sizeof(float));
        learner.forward();
        actions[0] = sample_action(learner.host_logits.data(), masks[0], &rng[0]);
        if (opponent) {
            memcpy(opponent->host_input.data(), obs[1], opponent->observations * sizeof(float));
            opponent->forward();
            actions[1] = sample_action(opponent->host_logits.data(), masks[1], &rng[1]);
        } else if (env.game.board.turn != color) {
            actions[1] = dc_bot_action(&env);
        }
        std::vector<float> features = learner.features();
        char view[65], observed[65] = {}, actual[65] = {}, move[8] = {};
        dc_view(&env.game.board, color, view);
        int flip = color == 1 ? 0 : 56;
        for (int square = 0; square < 64; square++) {
            int p = dc_symbol(view[square ^ flip]);
            if (p != DC_UNKNOWN) p *= color;
            observed[square] = p == DC_UNKNOWN ? '?' : p < 0 ? "-pnbrqk"[-p] : "-PNBRQK"[p];
            p = env.game.board.cells[square ^ flip] * color;
            actual[square] = p < 0 ? "-pnbrqk"[-p] : "-PNBRQK"[p];
        }
        int mover = env.game.board.turn == color ? 0 : 1;
        DCMove moves[DC_MAX_MOVES];
        int count = dc_moves(&env.game.board, env.game.board.turn, moves);
        for (int i = 0; i < count; i++)
            if (dc_action(moves[i], env.game.board.turn) == (int)actions[mover]) dc_uci(moves[i], move);
        fprintf(out, "%s{\"ply\":%d,\"learnerTurn\":%s,\"move\":\"%s\",\"observed\":\"%s\",\"actual\":\"%s\",\"probabilities\":[",
            frames ? "," : "", env.game.board.ply, mover == 0 ? "true" : "false", move, observed, actual);
        for (int square = 0; square < 64; square++) {
            float z[7], maximum = -INFINITY, sum = 0;
            for (int c = 0; c < 7; c++) {
                int row = square * 7 + c;
                z[c] = head_weights[(size_t)DC_RECON_OUTPUTS * h + row];
                for (int j = 0; j < h; j++) z[c] += head_weights[(size_t)row * h + j] * features[j];
                maximum = fmaxf(maximum, z[c]);
            }
            for (int c = 0; c < 7; c++) sum += expf(z[c] - maximum);
            fprintf(out, "%s[", square ? "," : "");
            for (int c = 0; c < 7; c++) fprintf(out, "%s%.8g", c ? "," : "", expf(z[c] - maximum) / sum);
            fputc(']', out);
        }
        fputs("]}", out); frames++;
        // Random is sampled from its fogged board exactly once, like a policy.
        puf_step(&env);
        if (terminals[0]) { outcome = (int)rewards[0]; break; }
    }
    fprintf(out, "],\"outcome\":%d,\"frame_count\":%d}\n", outcome, frames);
    assert(fclose(out) == 0);
    delete opponent;
    return 0;
}
