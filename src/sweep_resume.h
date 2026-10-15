#pragma once

// Completed INI artifacts are the durable sweep history. Only a final, finite
// objective is eligible; an interrupted training run has no final metrics.
#include "ini.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char section[64];
    char key[64];
} SweepParam;

static DictItem* sweep_find(Ini* ini, const char* section, const char* key) {
    for (int i = 0; i < ini->num_sections; i++) {
        if (!strcmp(ini->sections[i].name, section))
            return dict_find(&ini->sections[i], key);
    }
    return NULL;
}

// Reject incompatible search spaces instead of silently assigning an old
// score to a different optimization problem.
static int sweep_history_read(Ini* old, Ini* current, SweepParam* params,
        int count, const char* metric, float* values, float* score, float* cost) {
    DictItem* y = sweep_find(old, "metrics", metric);
    DictItem* c = sweep_find(old, "metrics", "uptime");
    if (!y || !c || y->len || c->len || !isfinite(y->value)
            || !isfinite(c->value) || c->value <= 0) return 0;
    DictItem* layout = sweep_find(current, "base", "rollout_layout_version");
    if (layout && layout->value > 0) {
        DictItem* prior = sweep_find(old, "base", "rollout_layout_version");
        if (!prior || prior->value != layout->value) return -1;
    }
    DictItem* teacher = sweep_find(current, "teacher", "enabled");
    DictItem* old_teacher = sweep_find(old, "teacher", "enabled");
    int use_teacher = teacher && teacher->value != 0;
    int used_teacher = old_teacher && old_teacher->value != 0;
    if (use_teacher != used_teacher) return -1;
    // Old ordinary PPO histories have implicit defaults for these optional
    // features. Never import their scores into a branching or guarded profile.
    const char* optional[][2] = {{"branching", "enabled"},
        {"env", "visible_king_safety"}, {"env", "learner_black_percent"}};
    const double defaults[] = {0, 0, 0.5};
    for (size_t i = 0; i < sizeof(defaults)/sizeof(defaults[0]); i++) {
        int tuned = 0;
        for (int k = 0; k < count; k++) tuned |= !strcmp(params[k].section, optional[i][0])
            && !strcmp(params[k].key, optional[i][1]);
        DictItem* a = sweep_find(old, optional[i][0], optional[i][1]);
        DictItem* b = sweep_find(current, optional[i][0], optional[i][1]);
        if (!tuned && (a ? a->value : defaults[i]) != (b ? b->value : defaults[i])) return -1;
    }
    DictItem* branching = sweep_find(current, "branching", "enabled");
    if (branching && branching->value != 0) {
        for (int section = 0; section < current->num_sections; section++) {
            Dict* fields = &current->sections[section];
            if (strcmp(fields->name, "branching")) continue;
            for (int field = 0; field < fields->size; field++) {
                DictItem* b = &fields->items[field];
                int tuned = 0;
                for (int k = 0; k < count; k++) tuned |= !strcmp(params[k].section, "branching")
                    && !strcmp(params[k].key, b->key);
                if (tuned) continue;
                DictItem* a = sweep_find(old, "branching", b->key);
                if (!a) return -1;
                if ((a->str || b->str) && (!a->str || !b->str || strcmp(a->str,b->str))) return -1;
                if (!a->str && !b->str && a->value != b->value) return -1;
            }
        }
    }
    DictItem* reconstruction = sweep_find(current, "auxiliary", "board_reconstruction");
    DictItem* old_reconstruction = sweep_find(old, "auxiliary", "board_reconstruction");
    int use_reconstruction = reconstruction && reconstruction->value != 0;
    if (use_reconstruction != (old_reconstruction && old_reconstruction->value != 0)) return -1;
    if (use_reconstruction) {
        int tuning_lambda = 0;
        for (int p = 0; p < count; p++)
            tuning_lambda |= !strcmp(params[p].section, "train")
                && !strcmp(params[p].key, "reconstruction_lambda");
        DictItem* a = sweep_find(old, "train", "reconstruction_lambda");
        DictItem* b = sweep_find(current, "train", "reconstruction_lambda");
        if (!a || !b || (!tuning_lambda && a->value != b->value)) return -1;
        a = sweep_find(old, "auxiliary", "head_load");
        b = sweep_find(current, "auxiliary", "head_load");
        if (!a || !b || !a->str || !b->str || strcmp(a->str, b->str)) return -1;
    }
    if (use_teacher) {
        const char* fields[] = {"model_path", "weights_sha256", "hidden_size", "num_layers"};
        for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
            DictItem* a = sweep_find(old, "teacher", fields[i]);
            DictItem* b = sweep_find(current, "teacher", fields[i]);
            if (!a || !b || !a->str || !b->str || strcmp(a->str, b->str)) return -1;
        }
    }
    DictItem* paragon_games = sweep_find(current, "selfplay", "eval_paragon_games");
    if (paragon_games && paragon_games->value > 0) {
        const char* fields[][2] = {
            {"selfplay", "eval_paragon_games"}, {"selfplay", "eval_paragon_id"},
            {"selfplay", "eval_paragon_seed"}, {"base", "load_model_path"},
            {"base", "observation_size"}, {"train", "entropy_schedule"},
            {"policy", "hidden_size"}, {"policy", "num_layers"},
            {"vec", "total_agents"}, {"train", "minibatch_size"},
            {"train", "horizon"}, {"base", "checkpoint_interval"},
            {"env", "max_plies"},
        };
        for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
            DictItem* a = sweep_find(old, fields[i][0], fields[i][1]);
            DictItem* b = sweep_find(current, fields[i][0], fields[i][1]);
            if (!a || !b || !a->str || !b->str || strcmp(a->str, b->str)) return -1;
        }
        // Gamma is no longer part of the parameter vector when fixed. Do not
        // silently project observations from a different discount into this
        // smaller search space, even if they face the same opponent archive.
        DictItem* fixed_gamma = sweep_find(current, "sweep.train.gamma", "enabled");
        if (fixed_gamma && fixed_gamma->value == 0) {
            DictItem* old_enabled = sweep_find(old, "sweep.train.gamma", "enabled");
            DictItem* a = sweep_find(old, "train", "gamma");
            DictItem* b = sweep_find(current, "train", "gamma");
            if (!old_enabled || old_enabled->value != 0 || !a || !b
                    || a->len || b->len || !isfinite(a->value) || a->value != b->value) return -1;
        }
    }
    DictItem* league_games = sweep_find(current, "selfplay", "eval_league_games");
    if (league_games && league_games->value > 0) {
        const char* keys[] = {"eval_league_games", "eval_league_id", "eval_league_seed"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
            DictItem* a = sweep_find(old, "selfplay", keys[i]);
            DictItem* b = sweep_find(current, "selfplay", keys[i]);
            if (!a || !b || !a->str || !b->str || strcmp(a->str, b->str)) return -1;
        }
    }
    const char* same[][2] = {
        {"base", "env_name"}, {"sweep", "goal"},
        {"sweep", "metric_distribution"}, {"sweep", "metric"},
        {"selfplay", "eval_bot_games"}, {"selfplay", "eval_bots"},
        {"bot_eval", "entropy_min"}, {"bot_eval", "entropy_max"},
    };
    for (size_t i = 0; i < sizeof(same) / sizeof(same[0]); i++) {
        DictItem* a = sweep_find(old, same[i][0], same[i][1]);
        DictItem* b = sweep_find(current, same[i][0], same[i][1]);
        if (!a && !b) continue;
        if (!a || !b) return -1;
        if ((a->str || b->str) && (!a->str || !b->str || strcmp(a->str, b->str))) return -1;
        if (!a->str && !b->str && a->value != b->value) return -1;
    }
    const char* fields[] = {"distribution", "min", "max", "scale"};
    for (int p = 0; p < count; p++) {
        char section[160];
        snprintf(section, sizeof(section), "sweep.%s.%s", params[p].section, params[p].key);
        for (size_t k = 0; k < sizeof(fields) / sizeof(fields[0]); k++) {
            DictItem* a = sweep_find(old, section, fields[k]);
            DictItem* b = sweep_find(current, section, fields[k]);
            if (!a || !b) return -1;
            if ((a->str || b->str) && (!a->str || !b->str || strcmp(a->str, b->str))) return -1;
            if (!a->str && !b->str && a->value != b->value) return -1;
        }
        DictItem* item = sweep_find(old, params[p].section, params[p].key);
        if (!item || item->len || !isfinite(item->value)) return -1;
        values[p] = (float)item->value;
    }
    *score = (float)y->value;
    *cost = (float)c->value;
    return 1;
}

static int sweep_ini_filter(const struct dirent* entry) {
    size_t n = strlen(entry->d_name);
    return !strncmp(entry->d_name, "sweep_", 6) && n > 4
        && !strcmp(entry->d_name + n - 4, ".ini");
}
