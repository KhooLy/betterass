#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sketch.h"

#define WIDEST 3.0
#define MAX_STEP 64

struct ba_sketch *ba_sketch_new(void)
{
    static uint64_t last;
    struct ba_sketch *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->refs = 1;
    s->id = __atomic_add_fetch(&last, 1, __ATOMIC_RELAXED);
    s->size = sizeof(*s);
    for (int i = 0; i < SKETCH_PARTS; i++)
        s->parts[i].hole = -1;
    return s;
}

struct ba_sketch *ba_sketch_ref(struct ba_sketch *s)
{
    __atomic_add_fetch(&s->refs, 1, __ATOMIC_RELAXED);
    return s;
}

void ba_sketch_unref(struct ba_sketch *s)
{
    if (!s || __atomic_sub_fetch(&s->refs, 1, __ATOMIC_ACQ_REL))
        return;
    for (int i = 0; i < 4; i++)
        free(s->layers[i / 2].pts[i % 2]);
    for (int i = 0; i < 2; i++)
        ba_tiles_free(s->layers[i].tiles);
    for (int i = 0; i < SKETCH_PARTS; i++) {
        free(s->parts[i].look);
        free(s->parts[i].cuts);
    }
    for (int i = 0; i < s->n_prints; i++)
        ba_sketch_unref(s->prints[i].letter);
    free(s->prints);
    ba_sketch_unref(s->src);
    ba_sketch_unref(s->clip);
    free(s);
}

bool ba_sketch_bounds(const struct ba_path *p, struct ba_rect crop, struct ba_rect *box)
{
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < p->n; i++) {
        x0 = p->x[i] < x0 ? p->x[i] : x0;
        x1 = p->x[i] > x1 ? p->x[i] : x1;
        y0 = p->y[i] < y0 ? p->y[i] : y0;
        y1 = p->y[i] > y1 ? p->y[i] : y1;
    }
    *box = (struct ba_rect) {
        .x0 = floorf(x0 > crop.x0 ? x0 : crop.x0), .y0 = floorf(y0 > crop.y0 ? y0 : crop.y0),
        .x1 = ceilf(x1 < crop.x1 ? x1 : crop.x1), .y1 = ceilf(y1 < crop.y1 ? y1 : crop.y1),
    };
    return box->x0 < box->x1 && box->y0 < box->y1;
}

bool ba_sketch_path(struct ba_sketch *s, int layer, int side, struct ba_scratch *scratch,
                    const struct ba_rect *box)
{
    struct ba_layer *l = &s->layers[layer];
    const struct ba_path *p = &scratch->path;
    struct ba_point *pts;
    if (scratch->cap_pts < 3 * p->n + 1) {
        int cap = 4 * p->n + 1024;
        float *grown = realloc(scratch->pts, cap * sizeof(*pts));
        if (!grown)
            return false;
        scratch->pts = grown;
        scratch->cap_pts = cap;
    }
    pts = (struct ba_point *) scratch->pts;
    l->w = box->x1 - box->x0;
    l->h = box->y1 - box->y0;
    int n = 0;
    for (int c = 0, i = 0; c < p->n_ends; c++) {
        int end = p->end[c];
        if (i == end)
            continue;
        bool joined = false;
        struct ba_point a = {p->x[end - 1] - box->x0, p->y[end - 1] - box->y0};
        for (; i < end; i++) {
            struct ba_point b = {p->x[i] - box->x0, p->y[i] - box->y0};
            bool seen = (a.y > 0 || b.y > 0) && (a.y < l->h || b.y < l->h) &&
                        (a.x < l->w + MAX_STEP || b.x < l->w + MAX_STEP);
            if (seen && !joined) {
                if (n)
                    pts[n++] = (struct ba_point) {SKETCH_BREAK, 0};
                pts[n++] = a;
            }
            if (seen)
                pts[n++] = b;
            joined = seen;
            a = b;
        }
    }
    l->pts[side] = malloc((n + 1) * sizeof(*pts));
    if (!l->pts[side])
        return false;
    memcpy(l->pts[side], pts, n * sizeof(*pts));
    l->n[side] = n;
    s->size += (n + 1) * sizeof(*pts);
    return true;
}

static int coarsen(double *var)
{
    int step = 1;
    while (*var / ((double) step * step) > WIDEST && step < MAX_STEP)
        step *= 2;
    double sq = (double) step * step;
    *var = (*var - (sq - 1) / 4) / sq;
    return step;
}

static int round_up(int v, int step)
{
    return (v + step - 1) / step * step;
}

void ba_sketch_blur(struct ba_layer *l, double var_x, double var_y, int be)
{
    l->step_x = l->step_y = 1;
    if (var_x < 1e-3 && var_y < 1e-3 && !be)
        return;
    if (be > 4 || (be && fmax(var_x, var_y) > WIDEST)) {
        var_x += be * 0.5;
        var_y += be * 0.5;
        be = 0;
    }
    l->pad_x = ceil(3 * sqrt(var_x)) + be;
    l->pad_y = ceil(3 * sqrt(var_y)) + be;
    l->step_x = coarsen(&var_x);
    l->step_y = coarsen(&var_y);
    l->pad_x = round_up(l->pad_x, l->step_x) + (l->step_x > 1 ? l->step_x : 0);
    l->pad_y = round_up(l->pad_y, l->step_y) + (l->step_y > 1 ? l->step_y : 0);
    l->var_x = var_x;
    l->var_y = var_y;
    l->soften = be;
}

struct ba_grid ba_grid_of(const struct ba_layer *l)
{
    int w = (l->w + l->step_x - 1) / l->step_x, h = (l->h + l->step_y - 1) / l->step_y;
    int pad_x = l->pad_x / l->step_x, pad_y = l->pad_y / l->step_y;
    return (struct ba_grid) {w, h, pad_x, pad_y, w + 2 * pad_x + 2, h + 2 * pad_y};
}

ASS_Scene *ass_scene_ref(ASS_Scene *scene)
{
    __atomic_add_fetch(&scene->refs, 1, __ATOMIC_RELAXED);
    return scene;
}

void ass_scene_unref(ASS_Scene *scene)
{
    if (!scene || __atomic_sub_fetch(&scene->refs, 1, __ATOMIC_ACQ_REL))
        return;
    for (int i = 0; i < scene->n; i++)
        ba_sketch_unref(scene->sketches[i]);
    free(scene->sketches);
    free(scene->parts);
    free(scene);
}

int ass_scene_parts(const ASS_Scene *scene, const ASS_ScenePart **parts)
{
    *parts = scene->parts;
    return scene->n;
}
