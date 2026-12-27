#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ass/ass_gpu.h>

#include "shaders.h"
#include "sketch.h"

#define ATLAS_START 4096
#define ATLAS_MAX 8192
#define ATLAS_START_ES 2048
#define ATLAS_MAX_ES 4096
#define MAX_CELLS (24 << 20)
#define MIN_CELLS (2 << 20)
#define WHITE 8
#define CLEAR_GROUP 128
#define EDGE_GROUP 64
#define ROW_GROUP 32
#define TILE 8
#define ROW_LIMIT 1024
#define INPUT_SETS 8

enum { CLEAR, EDGES, SUM, ACROSS, DOWN, PAINT, CLIP, LIFT, DROP, STAGES };
enum { CELLS, POINTS, LAYERS, PARTS, WORK, WEIGHTS, BUFFERS, ATLAS = BUFFERS, BINDS };

struct layer {
    uint32_t cells[2], small, wide;
    int32_t stride, w, h, small_w, small_h;
    int32_t pad_x, pad_y, step_x, step_y;
    int32_t kernel_x, reach_x, kernel_y, reach_y, blurred;
};

struct part {
    int32_t x, y, w, h, layer, hole;
    int32_t hole_x, hole_y;
    float shift_x, shift_y;
    int32_t clip_x, clip_y, clip_w, clip_h, inverse, off_x, off_y;
    int32_t spare;
};

struct work {
    uint32_t v[4];
};

struct run {
    const struct ba_point *v;
    int n;
};

struct slot {
    uint64_t id;
    ASS_GPUPlace at[SKETCH_PARTS];
};

struct shelf {
    int y, h, x;
};

#define VEC(type) struct { type *v; int n, cap; }

struct ass_gpu {
    pl_gpu gpu;
    pl_fmt fmt;
    pl_pass passes[STAGES];
    pl_timer timers[STAGES];
    pl_buf cells;
    pl_buf inputs[INPUT_SETS][BUFFERS];
    pl_buf *bufs;
    int set;
    pl_tex atlas;
    int atlas_start, atlas_max;

    struct slot *slots;
    int n_slots, cap_slots;
    VEC(struct shelf) shelves;
    int bottom;
    bool blank;

    VEC(const struct ba_sketch *) fresh;
    VEC(struct run) runs;
    int n_points;
    VEC(struct layer) layers;
    VEC(struct part) parts;
    VEC(struct work) lists[STAGES];
    int groups[STAGES];
    VEC(struct work) work;
    VEC(float) weights;
    size_t n_edge_cells, n_cells;
    bool broken;
};

static bool reserve(void *vec, int n, size_t size)
{
    VEC(char) *v = vec;
    if (n <= v->cap)
        return true;
    int cap = v->cap * 2 > n ? v->cap * 2 : n + 16;
    char *p = realloc(v->v, cap * size);
    if (!p)
        return false;
    v->v = p;
    v->cap = cap;
    return true;
}

#define PUSH(vec) (reserve(vec, (vec)->n + 1, sizeof(*(vec)->v)) ? &(vec)->v[(vec)->n++] : NULL)

#define USES(which) (1 << (which))

static const struct {
    const char *text, *define;
    int uses;
} stages[STAGES] = {
    [CLEAR] = {clear_glsl, "", USES(CELLS) | USES(WORK)},
    [EDGES] = {edges_glsl, "", USES(CELLS) | USES(POINTS) | USES(LAYERS) | USES(WORK)},
    [SUM] = {sum_glsl, "", USES(CELLS) | USES(LAYERS) | USES(WORK)},
    [ACROSS] = {
        blur_glsl, "#define ACROSS\n", USES(CELLS) | USES(LAYERS) | USES(WORK) | USES(WEIGHTS),
    },
    [DOWN] = {blur_glsl, "", USES(CELLS) | USES(LAYERS) | USES(WORK) | USES(WEIGHTS)},
    [PAINT] = {
        paint_glsl, "", USES(CELLS) | USES(LAYERS) | USES(PARTS) | USES(WORK) | USES(ATLAS),
    },
    [CLIP] = {paint_glsl, "#define CLIP\n", USES(PARTS) | USES(WORK) | USES(ATLAS)},
    [LIFT] = {
        paint_glsl, "#define CLIP\n#define LIFT\n",
        USES(CELLS) | USES(PARTS) | USES(WORK) | USES(ATLAS),
    },
    [DROP] = {
        paint_glsl, "#define CLIP\n#define DROP\n",
        USES(CELLS) | USES(PARTS) | USES(WORK) | USES(ATLAS),
    },
};

static const struct {
    const char *name, *decl;
} binds[BINDS] = {
    [CELLS] = {"Cells", "buffer Cells { uint cells[]; }"},
    [POINTS] = {"Points", "readonly buffer Points { vec2 points[]; }"},
    [LAYERS] = {"Layers", "readonly buffer Layers { Layer layers[]; }"},
    [PARTS] = {"Parts", "readonly buffer Parts { Part parts[]; }"},
    [WORK] = {"Work", "readonly buffer Work { uvec4 work[]; }"},
    [WEIGHTS] = {"Weights", "readonly buffer Weights { float weights[]; }"},
    [ATLAS] = {"atlas", "uniform image2D atlas"},
};

static pl_pass make_pass(pl_gpu gpu, pl_fmt fmt, int stage)
{
    char head[1024], *text;
    int len = snprintf(head, sizeof(head), "#version %d%s\n%s#define STAGE %d\n%s%s",
                       gpu->glsl.version, gpu->glsl.gles ? " es" : "",
                       gpu->glsl.gles ? "precision highp float;\nprecision highp int;\n"
                                        "precision highp image2D;\n" : "",
                       stage, stages[stage].uses & USES(LAYERS) ? "#define HAS_LAYERS\n" : "",
                       stages[stage].define);
    char decls[1024];
    int at = 0, n = 0, used[PL_DESC_TYPE_COUNT] = {0};
    struct pl_desc descs[BINDS];
    for (int i = 0; i < BINDS; i++) {
        if (!(stages[stage].uses & USES(i)))
            continue;
        enum pl_desc_type type = i < BUFFERS ? PL_DESC_BUF_STORAGE : PL_DESC_STORAGE_IMG;
        int binding = used[pl_desc_namespace(gpu, type)]++;
        descs[n++] = (struct pl_desc) {
            .name = binds[i].name, .type = type, .binding = binding,
            .access = i == CELLS || (i == ATLAS && stage == CLIP) ? PL_DESC_ACCESS_READWRITE :
                      i == ATLAS && stage != LIFT ? PL_DESC_ACCESS_WRITEONLY :
                      PL_DESC_ACCESS_READONLY,
        };
        const char *access = i != ATLAS || stage == CLIP ? "" :
                             stage == LIFT ? "readonly " : "writeonly ";
        at += snprintf(decls + at, sizeof(decls) - at, "layout(%s, binding=%d) %s%s;\n",
                       i < BUFFERS ? "std430" : fmt->glsl_format, binding, access,
                       binds[i].decl);
    }
    size_t cap = len + sizeof(structs_glsl) + at + sizeof(common_glsl) +
                 strlen(stages[stage].text) + 1;
    text = malloc(cap);
    if (!text)
        return NULL;
    snprintf(text, cap, "%s%s%s%s%s", head, structs_glsl, decls, common_glsl, stages[stage].text);
    pl_pass pass = pl_pass_create(gpu, &(struct pl_pass_params) {
        .type = PL_PASS_COMPUTE,
        .glsl_shader = text,
        .descriptors = descs,
        .num_descriptors = n,
    });
    free(text);
    return pass;
}

void ass_gpu_destroy(ASS_GPU *g)
{
    if (!g)
        return;
    for (int i = 0; i < STAGES; i++) {
        pl_pass_destroy(g->gpu, &g->passes[i]);
        pl_timer_destroy(g->gpu, &g->timers[i]);
        free(g->lists[i].v);
    }
    pl_buf_destroy(g->gpu, &g->cells);
    for (int i = 0; i < INPUT_SETS; i++) {
        for (int j = 0; j < BUFFERS; j++)
            pl_buf_destroy(g->gpu, &g->inputs[i][j]);
    }
    pl_tex_destroy(g->gpu, &g->atlas);
    void *lists[] = {
        g->slots, g->shelves.v, g->fresh.v, g->runs.v, g->layers.v, g->parts.v, g->work.v,
        g->weights.v,
    };
    for (size_t i = 0; i < sizeof(lists) / sizeof(lists[0]); i++)
        free(lists[i]);
    free(g);
}

static struct slot *find_slot(const ASS_GPU *g, uint64_t id)
{
    int i = id * 0x9e3779b97f4a7c15u >> 32 & (g->cap_slots - 1);
    while (g->slots[i].id && g->slots[i].id != id)
        i = (i + 1) & (g->cap_slots - 1);
    return &g->slots[i];
}

static bool grow_slots(ASS_GPU *g)
{
    if (g->n_slots * 2 < g->cap_slots)
        return true;
    struct slot *old = g->slots;
    int n = g->cap_slots;
    g->slots = calloc(n ? n * 2 : 1024, sizeof(*old));
    if (!g->slots) {
        g->slots = old;
        return false;
    }
    g->cap_slots = n ? n * 2 : 1024;
    for (int i = 0; i < n; i++) {
        if (old[i].id)
            *find_slot(g, old[i].id) = old[i];
    }
    free(old);
    return true;
}

static bool reset_atlas(ASS_GPU *g, int size)
{
    if (g->slots)
        memset(g->slots, 0, g->cap_slots * sizeof(*g->slots));
    g->n_slots = g->shelves.n = g->fresh.n = 0;
    g->bottom = WHITE;
    g->blank = true;
    if (g->atlas && g->atlas->params.w == size)
        return true;
    return pl_tex_recreate(g->gpu, &g->atlas, &(struct pl_tex_params) {
        .w = size, .h = size, .format = g->fmt, .sampleable = true, .storable = true,
        .host_readable = g->fmt->caps & PL_FMT_CAP_HOST_READABLE,
    });
}

static bool place(ASS_GPU *g, int w, int h, ASS_GPUPlace *at)
{
    int size = g->atlas->params.w, tall = (h + 7) & ~7;
    if (h > 256)
        tall = h;
    if (w > size)
        return false;
    for (int i = 0; i < g->shelves.n; i++) {
        struct shelf *s = &g->shelves.v[i];
        if (s->h >= h && s->h <= tall + (tall >> 2) && s->x + w <= size) {
            *at = (ASS_GPUPlace) {s->x, s->y, w, h};
            s->x += w;
            return true;
        }
    }
    if (g->bottom + h > size)
        return false;
    if (g->bottom + tall > size)
        tall = h;
    struct shelf *s = PUSH(&g->shelves);
    if (!s)
        return false;
    *s = (struct shelf) {g->bottom, tall, w};
    *at = (ASS_GPUPlace) {0, g->bottom, w, h};
    g->bottom += tall;
    return true;
}

static bool admit(ASS_GPU *g, const struct ba_sketch *s)
{
    if (!grow_slots(g))
        return false;
    if (find_slot(g, s->id)->id)
        return true;
    if (s->src && (!admit(g, s->src) || !admit(g, s->clip)))
        return false;
    struct slot slot = {.id = s->id};
    for (int i = 0; i < SKETCH_PARTS; i++) {
        if (s->parts[i].w && !place(g, s->parts[i].w, s->parts[i].h, &slot.at[i]))
            return false;
    }
    if (!grow_slots(g))
        return false;
    const struct ba_sketch **fresh = PUSH(&g->fresh);
    if (!fresh)
        return false;
    *fresh = s;
    *find_slot(g, s->id) = slot;
    g->n_slots++;
    return true;
}

static bool admit_all(ASS_GPU *g, const ASS_Scene *scene)
{
    for (int i = 0; i < scene->n; i++) {
        if (scene->sketches[i] && !admit(g, scene->sketches[i]))
            return false;
    }
    return true;
}

static bool settle(ASS_GPU *g, const ASS_Scene *scene)
{
    g->fresh.n = 0;
    if (!g->atlas && !reset_atlas(g, g->atlas_start))
        return false;
    if (admit_all(g, scene))
        return true;
    for (int size = g->atlas->params.w; size <= g->atlas_max; size *= 2) {
        if (!reset_atlas(g, size))
            return false;
        if (admit_all(g, scene))
            return true;
    }
    return false;
}

static void add_work(ASS_GPU *g, int stage, uint32_t index, int groups, uint32_t a, uint32_t b)
{
    struct work *w = PUSH(&g->lists[stage]);
    if (!w) {
        g->broken = true;
        return;
    }
    *w = (struct work) {{index, g->groups[stage], a, b}};
    g->groups[stage] += groups;
}

static void add_tiles(ASS_GPU *g, int stage, int index, int w, int h)
{
    int across = (w + TILE - 1) / TILE, down = (h + TILE - 1) / TILE;
    add_work(g, stage, index, across * down, across, 0);
}

static int add_kernel(ASS_GPU *g, double var, int soften, int32_t *reach)
{
    double k[64] = {1}, sum = 0;
    int n = var > 1e-3 ? ceil(3 * sqrt(var)) : 0;
    n = n > 40 ? 40 : n;
    for (int i = 0; i <= n && n; i++) {
        k[i] = exp(-i * i / (2 * var));
        sum += i ? 2 * k[i] : k[i];
    }
    for (int i = 0; i <= n && n; i++)
        k[i] /= sum;
    for (int pass = 0; pass < soften; pass++) {
        double prev = k[1];
        n++;
        for (int i = 0; i <= n; i++) {
            double cur = k[i];
            k[i] = cur * 0.5 + (prev + k[i + 1]) * 0.25;
            prev = cur;
        }
    }
    int at = g->weights.n;
    if (!reserve(&g->weights, at + n + 1, sizeof(float))) {
        g->broken = true;
        return 0;
    }
    for (int i = 0; i <= n; i++)
        g->weights.v[at + i] = k[i];
    g->weights.n += n + 1;
    *reach = n;
    return at;
}

static void add_edges(ASS_GPU *g, const struct ba_layer *l, int index, int side)
{
    int n = l->n[side];
    if (n < 2)
        return;
    struct run *run = PUSH(&g->runs);
    if (!run) {
        g->broken = true;
        return;
    }
    *run = (struct run) {l->pts[side], n};
    add_work(g, EDGES, index, (n + EDGE_GROUP - 2) / EDGE_GROUP, g->n_points, (n - 1) << 1 | side);
    g->n_points += n;
}

static int steps(int size, int step)
{
    return (size + step - 1) / step;
}

static size_t edge_cells(const struct ba_layer *l)
{
    if (!l->w)
        return 0;
    return (size_t) (steps(l->w, l->step_x) + 2) * steps(l->h, l->step_y) * (l->n[1] ? 2 : 1);
}

static bool blurred(const struct ba_layer *l)
{
    return l->pad_x || l->pad_y;
}

static size_t blur_cells(const struct ba_layer *l)
{
    if (!blurred(l))
        return 0;
    size_t w = steps(l->w + 2 * l->pad_x, l->step_x);
    size_t h = steps(l->h + 2 * l->pad_y, l->step_y);
    return 2 * w * h;
}

static int add_layer(ASS_GPU *g, const struct ba_layer *l)
{
    if (!l->w)
        return -1;
    struct layer *out = PUSH(&g->layers);
    if (!out) {
        g->broken = true;
        return -1;
    }
    int index = g->layers.n - 1;
    int w = steps(l->w, l->step_x), h = steps(l->h, l->step_y);
    *out = (struct layer) {
        .cells = {g->n_edge_cells, l->n[1] ? g->n_edge_cells + (w + 2) * h : 0},
        .stride = w + 2, .w = w, .h = h,
        .pad_x = l->pad_x / l->step_x, .pad_y = l->pad_y / l->step_y,
        .step_x = l->step_x, .step_y = l->step_y,
        .blurred = blurred(l),
    };
    g->n_edge_cells += edge_cells(l);
    add_edges(g, l, index, 0);
    add_edges(g, l, index, 1);
    add_work(g, SUM, index, steps(h, ROW_GROUP), 0, 0);
    if (!out->blurred)
        return index;
    out->small_w = w + 2 * out->pad_x;
    out->small_h = h + 2 * out->pad_y;
    out->kernel_x = add_kernel(g, l->var_x, l->soften, &out->reach_x);
    out->kernel_y = add_kernel(g, l->var_y, l->soften, &out->reach_y);
    add_tiles(g, ACROSS, index, out->small_w, out->small_h);
    add_tiles(g, DOWN, index, out->small_w, out->small_h);
    return index;
}

static void add_part(ASS_GPU *g, int stage, const struct part *p)
{
    struct part *out = PUSH(&g->parts);
    if (!out) {
        g->broken = true;
        return;
    }
    *out = *p;
    add_tiles(g, stage, g->parts.n - 1, p->w, p->h);
}

static void add_sketch(ASS_GPU *g, const struct ba_sketch *s)
{
    int first = add_layer(g, &s->layers[0]), second = add_layer(g, &s->layers[1]);
    const struct slot *slot = find_slot(g, s->id);
    for (int i = 0; i < SKETCH_PARTS; i++) {
        const struct ba_part *p = &s->parts[i];
        if (!p->w)
            continue;
        add_part(g, PAINT, &(struct part) {
            .x = slot->at[i].x, .y = slot->at[i].y, .w = p->w, .h = p->h,
            .layer = p->layer ? second : first, .hole = p->hole < 0 ? -1 : first,
            .hole_x = p->hole_x, .hole_y = p->hole_y,
            .shift_x = p->shift_x, .shift_y = p->shift_y,
        });
    }
}

static void add_clip(ASS_GPU *g, const struct ba_sketch *s)
{
    const ASS_GPUPlace *at = &find_slot(g, s->id)->at[0];
    const ASS_GPUPlace *src = &find_slot(g, s->src->id)->at[s->src_part];
    const ASS_GPUPlace *clip = &find_slot(g, s->clip->id)->at[0];
    bool es = g->gpu->glsl.gles;
    add_part(g, es ? LIFT : CLIP, &(struct part) {
        .layer = g->n_cells,
        .x = at->x, .y = at->y, .w = at->w, .h = at->h,
        .off_x = src->x + s->src_x, .off_y = src->y + s->src_y,
        .hole_x = s->clip_x, .hole_y = s->clip_y,
        .clip_x = clip->x, .clip_y = clip->y, .clip_w = clip->w, .clip_h = clip->h,
        .inverse = s->inverse,
    });
    if (es) {
        add_tiles(g, DROP, g->parts.n - 1, at->w, at->h);
        g->n_cells += (size_t) at->w * at->h;
    }
}

static bool fit_buffer(ASS_GPU *g, int which, size_t size)
{
    pl_buf *buf = which == CELLS ? &g->cells : &g->bufs[which];
    if (*buf && (*buf)->params.size >= size)
        return true;
    size_t cap = which == CELLS ? MIN_CELLS * 4 : 65536;
    while (cap < size)
        cap *= 2;
    if (cap > g->gpu->limits.max_ssbo_size)
        cap = size;
    if (cap > g->gpu->limits.max_ssbo_size)
        return false;
    pl_buf_destroy(g->gpu, buf);
    *buf = pl_buf_create(g->gpu, &(struct pl_buf_params) {
        .size = cap, .storable = true, .host_writable = which != CELLS,
        .host_mapped = which != CELLS && cap <= g->gpu->limits.max_mapped_size,
        .memory_type = PL_BUF_MEM_DEVICE,
    });
    return *buf;
}

ASS_GPU *ass_gpu_create(pl_gpu gpu)
{
    bool es = gpu->glsl.gles;
    pl_fmt fmt = pl_find_named_fmt(gpu, es ? "rgba8" : "r8");
    unsigned caps = PL_FMT_CAP_STORABLE | PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR;
    if (!gpu->glsl.compute || gpu->glsl.version < (es ? 310 : 430) ||
        gpu->glsl.max_group_threads < CLEAR_GROUP || !fmt || (fmt->caps & caps) != caps ||
        gpu->limits.max_ssbo_size < MIN_CELLS * 4 ||
        gpu->limits.max_tex_2d_dim < (es ? ATLAS_MAX_ES : ATLAS_START))
        return NULL;
    ASS_GPU *g = calloc(1, sizeof(*g));
    if (!g)
        return NULL;
    g->gpu = gpu;
    g->fmt = fmt;
    g->atlas_start = es ? ATLAS_START_ES : ATLAS_START;
    if (es)
        g->atlas_max = ATLAS_MAX_ES;
    else
        g->atlas_max = gpu->limits.max_tex_2d_dim < ATLAS_MAX ? ATLAS_START : ATLAS_MAX;
    for (int i = 0; i < STAGES; i++) {
        if (es ? i == CLIP : i == LIFT || i == DROP)
            continue;
        g->passes[i] = make_pass(gpu, fmt, i);
        g->timers[i] = pl_timer_create(gpu);
        if (!g->passes[i]) {
            ass_gpu_destroy(g);
            return NULL;
        }
    }
    g->bufs = g->inputs[0];
    if (!reset_atlas(g, g->atlas_start) || !fit_buffer(g, CELLS, MIN_CELLS * 4)) {
        ass_gpu_destroy(g);
        return NULL;
    }
    return g;
}

static void write_input(ASS_GPU *g, int which, size_t at, const void *data, size_t size)
{
    pl_buf buf = g->bufs[which];
    if (buf->data)
        memcpy(buf->data + at, data, size);
    else
        pl_buf_write(g->gpu, buf, at, data, size);
}

static bool send(ASS_GPU *g, int which, const void *data, size_t size)
{
    if (!fit_buffer(g, which, size ? size : 16))
        return false;
    if (size)
        write_input(g, which, 0, data, size);
    return true;
}

static bool send_points(ASS_GPU *g)
{
    if (!fit_buffer(g, POINTS, (g->n_points ? g->n_points : 1) * sizeof(struct ba_point)))
        return false;
    size_t at = 0;
    for (int i = 0; i < g->runs.n; i++) {
        size_t size = g->runs.v[i].n * sizeof(struct ba_point);
        write_input(g, POINTS, at, g->runs.v[i].v, size);
        at += size;
    }
    return true;
}

static void run_stage(ASS_GPU *g, int stage, int groups)
{
    if (!groups)
        return;
    struct pl_desc_binding bound[BINDS] = {0};
    int n = 0;
    for (int i = 0; i < BINDS; i++) {
        if (stages[stage].uses & USES(i))
            bound[n++].object = i == CELLS ? g->cells : i < BUFFERS ? g->bufs[i] : (void *) g->atlas;
    }
    pl_pass_run(g->gpu, &(struct pl_pass_run_params) {
        .pass = g->passes[stage],
        .desc_bindings = bound,
        .timer = g->timers[stage],
        .compute_groups = {
            groups < ROW_LIMIT ? groups : ROW_LIMIT, (groups + ROW_LIMIT - 1) / ROW_LIMIT, 1,
        },
    });
}

static void next_inputs(ASS_GPU *g)
{
    for (int i = 0; i < INPUT_SETS; i++) {
        g->set = (g->set + 1) % INPUT_SETS;
        g->bufs = g->inputs[g->set];
        if (!g->bufs[WORK] || !pl_buf_poll(g->gpu, g->bufs[WORK], 0))
            return;
    }
    while (pl_buf_poll(g->gpu, g->bufs[WORK], UINT64_MAX))
        continue;
}

static bool flush(ASS_GPU *g)
{
    if (!g->parts.n)
        return !g->broken;
    size_t total = g->n_edge_cells + g->n_cells;
    for (int i = 0; i < g->layers.n; i++) {
        struct layer *l = &g->layers.v[i];
        if (!l->blurred)
            continue;
        l->small = g->n_edge_cells;
        l->wide = l->small + l->small_w * l->small_h;
        g->n_edge_cells = l->wide + l->small_w * l->small_h;
    }
    size_t edges = total - g->n_cells;
    g->work.n = 0;
    bool ok = !g->broken && reserve(&g->work, STAGES, sizeof(*g->work.v));
    if (ok)
        g->work.n = STAGES;
    for (int i = 0; ok && i < STAGES; i++) {
        int n = g->lists[i].n;
        ok = reserve(&g->work, g->work.n + n, sizeof(*g->work.v));
        if (!ok)
            break;
        g->work.v[i] = (struct work) {{g->work.n, g->groups[i], n}};
        if (n)
            memcpy(g->work.v + g->work.n, g->lists[i].v, n * sizeof(*g->work.v));
        g->work.n += n;
    }
    if (ok) {
        g->work.v[CLEAR].v[0] = edges;
        g->groups[CLEAR] = (edges + CLEAR_GROUP - 1) / CLEAR_GROUP;
    }
    next_inputs(g);
    ok = ok && fit_buffer(g, CELLS, (total ? total : 1) * 4) &&
         send_points(g) &&
         send(g, LAYERS, g->layers.v, g->layers.n * sizeof(*g->layers.v)) &&
         send(g, PARTS, g->parts.v, g->parts.n * sizeof(*g->parts.v)) &&
         send(g, WORK, g->work.v, g->work.n * sizeof(*g->work.v)) &&
         send(g, WEIGHTS, g->weights.v, g->weights.n * sizeof(*g->weights.v));
    for (int i = 0; ok && i < STAGES; i++)
        run_stage(g, i, g->groups[i]);
    for (int i = 0; i < STAGES; i++)
        g->lists[i].n = g->groups[i] = 0;
    g->n_points = g->runs.n = g->layers.n = g->parts.n = g->weights.n = 0;
    g->n_edge_cells = g->n_cells = 0;
    return ok;
}

static bool paint(ASS_GPU *g)
{
    if (g->blank)
        add_part(g, PAINT, &(struct part) {.w = WHITE, .h = WHITE, .layer = -1});
    bool ok = true;
    for (int i = 0; ok && i < g->fresh.n; i++) {
        const struct ba_sketch *s = g->fresh.v[i];
        if (s->src)
            continue;
        size_t edges = edge_cells(&s->layers[0]) + edge_cells(&s->layers[1]);
        size_t soft = blur_cells(&s->layers[0]) + blur_cells(&s->layers[1]);
        if (g->n_edge_cells + g->n_cells && g->n_edge_cells + g->n_cells + edges + soft > MAX_CELLS)
            ok = flush(g);
        g->n_cells += soft;
        add_sketch(g, s);
    }
    ok = ok && flush(g);
    for (int i = 0; ok && i < g->fresh.n; i++) {
        const struct ba_sketch *s = g->fresh.v[i];
        if (!s->src)
            continue;
        const ASS_GPUPlace *at = &find_slot(g, s->id)->at[0];
        if (g->n_cells && g->n_cells + (size_t) at->w * at->h > MAX_CELLS)
            ok = flush(g);
        add_clip(g, s);
    }
    return ok && flush(g);
}

uint64_t ass_gpu_elapsed(ASS_GPU *g)
{
    uint64_t sum = 0, ns;
    for (int i = 0; i < STAGES; i++) {
        while ((ns = pl_timer_query(g->gpu, g->timers[i])))
            sum += ns;
    }
    return sum;
}

bool ass_gpu_behind(ASS_GPU *g)
{
    return g->bufs && g->bufs[WORK] && pl_buf_poll(g->gpu, g->bufs[WORK], 0);
}

bool ass_gpu_draw(ASS_GPU *g, const ASS_Scene *scene, pl_tex *atlas, ASS_GPUPlace *places)
{
    g->broken = false;
    if (!settle(g, scene) || !paint(g)) {
        reset_atlas(g, g->atlas_start);
        return false;
    }
    g->blank = false;
    g->fresh.n = 0;
    for (int i = 0; i < scene->n; i++) {
        const ASS_ScenePart *p = &scene->parts[i];
        if (!scene->sketches[i]) {
            places[i] = (ASS_GPUPlace) {2, 2, 4, 4};
            continue;
        }
        const ASS_GPUPlace *at = &find_slot(g, scene->sketches[i]->id)->at[p->part];
        places[i] = (ASS_GPUPlace) {at->x + p->src_x, at->y + p->src_y, p->w, p->h};
    }
    *atlas = g->atlas;
    return true;
}
