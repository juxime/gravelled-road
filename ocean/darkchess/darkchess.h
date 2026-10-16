#pragma once
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "rules.h"
#include "reconstruction.h"
#include "visible_safety.h"
#include "engine_opponent.h"

typedef float obs_t;
#define PUF_HAS_BOT_POLICY
#include "pufferenv.h"

#define OBS_SIZE DC_OBS_SIZE
#define ACT_SIZES {DC_ACTIONS}
#define NUM_ATNS 1
// Use beta * KL(policy || uniform_legal); beta is a scheduled trainer scalar.
#define PUF_ENTROPY_UNIFORM_KL

struct Log {
    float perf, score, episode_return, episode_length, n;
    float wins, draws, losses, invalids;
    float white_episodes, black_episodes, white_wins, black_wins;
    float white_steps, black_steps, white_active_steps, black_active_steps;
    float safety_removed;
    float engine_moves,engine_seconds,engine_errors,engine_terminals;
    float engine_episodes,engine_wins;
    float opening_episodes,opening_wins,opening_steps,mixed_steps,opening_prefix_sum;
    float engine_cache_hits;
};

struct Env {
    int num_agents;
    Log log;
    Agent agents[2];
    int tag, boundary_reached;
    unsigned int rng;
    DCGame game;
    uint64_t random_state;
    int agent_color[2], num_bots, bot_policy, max_plies;
    float random_opponent_percent;
    float learner_black_percent;
    float engine_move_probability;
    int visible_king_safety;
    int engine_skill,engine_neural_fallback,fixed_sparring_mode;
    int engine_opening_moves,opponent_moves;
};

static void dc_write_observations(Env* env) {
    const DCBoard* board = &env->game.board;
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(board, board->turn, moves);
    for (int i = 0; i < env->num_agents; i++) {
        Agent* agent = &env->agents[i];
        int color = env->agent_color[i];
        char view[65];
        dc_view(board, color, view);
        dc_encode_view(view, color, board->ply, 0, agent->observations);
        if (agent->auxiliary_targets)
            dc_reconstruction_targets(board, view, color, agent->auxiliary_targets);
        memset(agent->action_mask, 0, DC_ACTIONS);
        if (board->turn != color || board->done) {
            agent->action_mask[DC_NOOP] = 1;
        } else {
            for (int m = 0; m < count; m++) agent->action_mask[dc_action(moves[m], color)] = 1;
            if(env->visible_king_safety) {
                unsigned char filtered[DC_ACTIONS];
                int removed=dc_visible_safety_mask(agent->observations,agent->action_mask,filtered);
                memcpy(agent->action_mask,filtered,DC_ACTIONS);
                if(i==0) env->log.safety_removed+=removed;
            }
        }
    }
}

static void dc_new_episode(Env* env) {
    dc_reset(&env->game);
    env->opponent_moves=0;
    if(env->bot_policy==3)
        dc_engine_curriculum(&env->random_opponent_percent,&env->engine_move_probability,
            &env->engine_skill,&env->engine_neural_fallback,&env->engine_opening_moves);
    // Alternate randomly by episode, including historical-opponent games.
    uint64_t color_draw=dc_random(&env->random_state);
    // Preserve the original RNG path exactly for the default 50/50 curriculum.
    env->agent_color[0] = env->learner_black_percent==0.5f
        ? (color_draw&1?1:-1)
        : ((double)(color_draw>>11)*0x1.0p-53<env->learner_black_percent?-1:1);
    env->agent_color[1] = -env->agent_color[0];
    if (env->num_agents == 2 && env->random_opponent_percent > 0)
        env->num_bots = (double)(dc_random(&env->random_state) >> 11) * 0x1.0p-53
            < env->random_opponent_percent;
    if(env->fixed_sparring_mode)env->num_bots=env->fixed_sparring_mode>0;
    dc_write_observations(env);
}

void puf_reset(Env* env) {
    env->boundary_reached = 0;
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].rewards[0] = 0;
        env->agents[i].terminals[0] = 0;
    }
    dc_new_episode(env);
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = (int)dict_get(kwargs, "num_agents");
    env->num_bots = (int)dict_get(kwargs, "num_bots");
    env->fixed_sparring_mode=0;
    env->engine_opening_moves=(int)dict_get(kwargs,"engine_opening_moves");
    assert(env->engine_opening_moves>=0);
    env->engine_skill=(int)dict_get(kwargs,"engine_skill");
    env->engine_neural_fallback=(int)dict_get(kwargs,"engine_neural_fallback");
    env->bot_policy = (int)dict_get(kwargs, "bot_policy");
    env->max_plies = (int)dict_get(kwargs, "max_plies");
    env->random_opponent_percent = dict_find(kwargs, "random_opponent_percent")
        ? dict_get(kwargs, "random_opponent_percent") : 0;
    env->learner_black_percent=dict_find(kwargs,"learner_black_percent")
        ?dict_get(kwargs,"learner_black_percent"):0.5f;
    env->visible_king_safety=dict_find(kwargs,"visible_king_safety")
        ?dict_get(kwargs,"visible_king_safety")!=0:0;
    env->engine_move_probability=dict_find(kwargs,"engine_move_probability")
        ?dict_get(kwargs,"engine_move_probability"):1;
    assert(isfinite(env->engine_move_probability)&&env->engine_move_probability>=0&&env->engine_move_probability<=1);
    assert(isfinite(env->learner_black_percent)&&env->learner_black_percent>=0&&env->learner_black_percent<=1);
    assert(isfinite(env->random_opponent_percent) && env->random_opponent_percent >= 0
        && env->random_opponent_percent <= 1);
    assert((env->num_agents == 2 && env->num_bots == 0)
        || (env->num_agents == 1 && env->num_bots == 1));
    assert(env->max_plies > 0 && env->max_plies <= DC_MAX_PLIES);
    assert(env->bot_policy >= 1 && env->bot_policy <= 3);
    env->random_state = ((uint64_t)(unsigned int)dict_get(kwargs, "seed") << 32) | env->rng;
    env->agents[0].policy = 0;
    env->agents[1].policy = 1;
}

void puf_set_bot_policy(Env* env, int bot_policy) {
    assert(bot_policy >= 1 && bot_policy <= 3);
    env->bot_policy = bot_policy;
}

static int dc_bot_action(Env* env) {
    // An opening opponent uses exactly its first N turns, independently of
    // White/Black or PPO horizon boundaries. The neural RNN still sees all plies.
    int opening=env->engine_opening_moves>0;
    int ask_engine=env->bot_policy==3&&(opening ? env->opponent_moves<env->engine_opening_moves
        : (env->engine_move_probability>=1||
           (double)(dc_random(&env->random_state)>>11)*0x1.0p-53<env->engine_move_probability));
    env->opponent_moves++;
    if(env->bot_policy==3&&ask_engine) {
        double began=dc_engine_clock();
        unsigned long hits=dc_engine_cache_hits;
        int action=dc_engine_action_at_skill(&env->game.board,env->engine_skill);
        env->log.engine_cache_hits+=(float)(dc_engine_cache_hits-hits);
        env->log.engine_moves++;env->log.engine_seconds+=(float)(dc_engine_clock()-began);
        if(action>=0)return action;
        env->log.engine_errors+=action==-1;env->log.engine_terminals+=action==-2;
        // UCI cannot express every native terminal or fog-rule move. Continue
        // through the native referee using the configured fog-only fallback.
    }
    if(env->bot_policy==3&&env->engine_neural_fallback) {
        // This action comes from the dedicated frozen fog GPU policy. Its
        // recurrent state observes every ply, including Stockfish overrides.
        float raw=env->agents[1].actions[0];
        return isfinite(raw)&&raw>=0&&raw<DC_ACTIONS&&raw==floorf(raw)?(int)raw:-1;
    }
    // The tactical fallback sees the same fogged board as the policy.
    DCBoard view_board = env->game.board;
    int color = view_board.turn;
    char view[65];
    dc_view(&view_board, color, view);
    for (int i = 0; i < 64; i++) view_board.cells[i] = (int8_t)dc_symbol(view[i]);
    view_board.castling &= color == 1 ? 3 : 12;
    DCMove moves[DC_MAX_MOVES];
    int count = dc_moves(&view_board, color, moves);
    assert(count > 0);
    if(env->visible_king_safety) {
        float observation[DC_OBS_SIZE]; unsigned char original[DC_ACTIONS]={0},filtered[DC_ACTIONS];
        dc_encode_view(view,color,view_board.ply,0,observation);
        for(int i=0;i<count;i++) original[dc_action(moves[i],color)]=1;
        dc_visible_safety_mask(observation,original,filtered);
        int kept=0;
        for(int i=0;i<count;i++) if(filtered[dc_action(moves[i],color)]) moves[kept++]=moves[i];
        count=kept; assert(count>0);
    }
    if (env->bot_policy == 1) return dc_action(moves[dc_random(&env->random_state) % count], color);
    static const float values[8] = {0, 1, 3, 3, 5, 9, 1000, 0};
    float best = -1e30f;
    int chosen = 0;
    for (int i = 0; i < count; i++) {
        DCMove move = moves[i];
        DCBoard after = view_board;
        int captured = dc_apply(&after, move);
        float score = values[abs(captured)] + (move.promotion ? values[move.promotion] - 1 : 0);
        DCMove replies[DC_MAX_MOVES];
        int replies_count = dc_moves(&after, -color, replies), unsafe = 0;
        for (int j = 0; j < replies_count; j++)
            unsafe |= after.cells[replies[j].to] == color * DC_KING;
        score -= unsafe ? 2000.0f : 0.0f;
        score += (float)(dc_random(&env->random_state) >> 40) * 0x1.0p-24f * 0.1f;
        if (score > best) { best = score; chosen = i; }
    }
    return dc_action(moves[chosen], color);
}

void puf_step(Env* env) {
    DCBoard* board = &env->game.board;
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].rewards[0] = 0;
        env->agents[i].terminals[0] = 0;
    }
    env->boundary_reached = 0;
    int mover = env->agent_color[0] == board->turn ? 0 : 1;
    if(env->num_bots&&env->bot_policy==3) {
        if(env->engine_opening_moves)env->log.opening_steps++;
        else env->log.mixed_steps++;
    }
    if(env->agent_color[0]==1) {
        env->log.white_steps++; env->log.white_active_steps+=mover==0;
    } else {
        env->log.black_steps++; env->log.black_active_steps+=mover==0;
    }
    int action;
    if (mover == 1 && env->num_bots) {
        action = dc_bot_action(env);
    } else {
        float raw = env->agents[mover].actions[0];
        action = isfinite(raw) && raw >= 0 && raw < DC_ACTIONS && raw == floorf(raw) ? (int)raw : -1;
    }
    int invalid = dc_step(&env->game, action, env->max_plies) < 0;
    if (invalid) {
        board->done = 1;
        board->winner = -board->turn;
        env->log.invalids += 1;
    }
    if (board->done) {
        int result = board->winner * env->agent_color[0];
        if(env->num_bots&&env->bot_policy==3) {
            env->log.engine_episodes++;env->log.engine_wins+=result>0;
            if(env->engine_opening_moves) {
                env->log.opening_episodes++;env->log.opening_wins+=result>0;
                env->log.opening_prefix_sum+=env->engine_opening_moves;
            }
        }
        env->log.perf += (result + 1) * 0.5f;
        env->log.score += result;
        env->log.episode_return += result;
        env->log.episode_length += board->ply;
        env->log.wins += result > 0;
        env->log.draws += result == 0;
        env->log.losses += result < 0;
        env->log.n += 1;
        if(env->agent_color[0]==1) {env->log.white_episodes++;env->log.white_wins+=result>0;}
        else {env->log.black_episodes++;env->log.black_wins+=result>0;}
        for (int i = 0; i < env->num_agents; i++) {
            env->agents[i].rewards[0] = (float)(board->winner * env->agent_color[i]);
            env->agents[i].terminals[0] = 1;
        }
        env->boundary_reached = 1;
        // Same-step reset preserves the terminal rewards/flags for the learner.
        dc_new_episode(env);
    } else {
        dc_write_observations(env);
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
    dict_set(out, "wins", log->wins);
    dict_set(out, "draws", log->draws);
    dict_set(out, "losses", log->losses);
    dict_set(out, "invalids", log->invalids);
    dict_set(out,"white_win_rate",log->white_episodes?log->white_wins/log->white_episodes:0);
    dict_set(out,"black_win_rate",log->black_episodes?log->black_wins/log->black_episodes:0);
    float episodes=log->white_episodes+log->black_episodes;
    dict_set(out,"black_episode_fraction",episodes?log->black_episodes/episodes:0);
    float steps=log->white_steps+log->black_steps;
    dict_set(out,"black_transition_fraction",steps?log->black_steps/steps:0);
    dict_set(out,"safety_removed_per_game",log->safety_removed);
    dict_set(out,"engine_win_rate",log->engine_episodes?log->engine_wins/log->engine_episodes:0);
    dict_set(out,"engine_episode_fraction",episodes?log->engine_episodes/episodes:0);
    dict_set(out,"opening_engine_win_rate",log->opening_episodes?log->opening_wins/log->opening_episodes:0);
    dict_set(out,"opening_stockfish_moves",log->opening_episodes?log->opening_prefix_sum/log->opening_episodes:0);
    float mixed=log->engine_episodes-log->opening_episodes;
    dict_set(out,"mixed_engine_win_rate",mixed?(log->engine_wins-log->opening_wins)/mixed:0);
    dict_set(out,"opening_transition_fraction",steps?log->opening_steps/steps:0);
    dict_set(out,"mixed_transition_fraction",steps?log->mixed_steps/steps:0);
    dict_set(out,"engine_milliseconds_per_move",log->engine_moves?1000*log->engine_seconds/log->engine_moves:0);
    dict_set(out,"engine_errors_per_move",log->engine_moves?log->engine_errors/log->engine_moves:0);
    dict_set(out,"engine_cache_hit_rate",log->engine_moves?log->engine_cache_hits/log->engine_moves:0);
    dict_set(out,"engine_native_terminals_per_move",log->engine_moves?log->engine_terminals/log->engine_moves:0);
}

void puf_render(Env* env) {
    char view[65];
    dc_view(&env->game.board, env->agent_color[0], view);
    for (int rank = 7; rank >= 0; rank--) printf("%.8s\n", view + rank * 8);
}

void puf_close(Env* env) { (void)env; }
