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
#define RIM_LEAST 64
#define ROW_LIMIT 1024
#define INPUT_SETS 8

enum { CLEAR, EDGES, SUM, ACROSS, DOWN, INK, PAINT, CAST, CLIP, LIFT, DROP, STAGES };
enum { CELLS, POINTS, LAYERS, PARTS, WORK, WEIGHTS, PRINTS, BUFFERS, ATLAS = BUFFERS, LETTERS, BINDS };
enum { MASK_SHEET, LETTER_SHEET, SHEETS };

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
    uint32_t what, at;
};

struct print {
    float m[3][4], at[4];
};

struct grid {
    int w, h, pad_x, pad_y, stride, rows;
};

struct rim {
    uint64_t *v;
    int across, down, words;
    double lo[2], hi[2];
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

struct sheet {
    pl_tex tex;
    struct slot *slots;
    int n_slots, cap_slots;
    VEC(struct shelf) shelves;
    int bottom, resets;
    VEC(const struct ba_sketch *) fresh;
};

struct ass_gpu {
    pl_gpu gpu;
    pl_fmt fmt;
    pl_pass passes[STAGES];
    pl_timer timers[STAGES];
    pl_buf cells;
    pl_buf inputs[INPUT_SETS][BUFFERS];
    pl_buf *bufs;
    int set;
    struct sheet sheets[SHEETS], *full;
    int atlas_start, atlas_max;
    bool blank;

    VEC(struct run) runs;
    int n_points;
    VEC(struct layer) layers;
    VEC(struct part) parts;
    VEC(struct print) prints;
    VEC(struct work) lists[STAGES];
    VEC(float) weights;
    VEC(uint64_t) marks;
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
    [INK] = {
        paint_glsl, "", USES(CELLS) | USES(LAYERS) | USES(PARTS) | USES(WORK) | USES(ATLAS),
    },
    [PAINT] = {
        paint_glsl, "", USES(CELLS) | USES(LAYERS) | USES(PARTS) | USES(WORK) | USES(ATLAS),
    },
    [CAST] = {
        paint_glsl, "#define CAST\n",
        USES(PARTS) | USES(WORK) | USES(PRINTS) | USES(ATLAS) | USES(LETTERS),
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
    [WORK] = {"Work", "readonly buffer Work { uvec2 work[]; }"},
    [WEIGHTS] = {"Weights", "readonly buffer Weights { float weights[]; }"},
    [PRINTS] = {"Prints", "readonly buffer Prints { Print prints[]; }"},
    [ATLAS] = {"atlas", "uniform image2D atlas"},
    [LETTERS] = {"letters", "uniform sampler2D letters"},
};

static pl_pass make_pass(pl_gpu gpu, pl_fmt fmt, int stage)
{
    char head[1024], *text;
    int len = snprintf(head, sizeof(head), "#version %d%s\n%s#define STAGE %d\n%s%s",
                       gpu->glsl.version, gpu->glsl.gles ? " es" : "",
                       gpu->glsl.gles ? "precision highp float;\nprecision highp int;\n"
                                        "precision highp image2D;\n"
                                        "precision highp sampler2D;\n" : "",
                       stage, stages[stage].uses & USES(LAYERS) ? "#define HAS_LAYERS\n" : "",
                       stages[stage].define);
    char decls[1024];
    int at = 0, n = 0, used[PL_DESC_TYPE_COUNT] = {0};
    struct pl_desc descs[BINDS];
    for (int i = 0; i < BINDS; i++) {
        if (!(stages[stage].uses & USES(i)))
            continue;
        enum pl_desc_type type = i < BUFFERS ? PL_DESC_BUF_STORAGE :
                                 i == ATLAS ? PL_DESC_STORAGE_IMG : PL_DESC_SAMPLED_TEX;
        int binding = used[pl_desc_namespace(gpu, type)]++;
        descs[n++] = (struct pl_desc) {
            .name = binds[i].name, .type = type, .binding = binding,
            .access = i == CELLS || (i == ATLAS && stage == CLIP) ? PL_DESC_ACCESS_READWRITE :
                      i == ATLAS && stage != LIFT ? PL_DESC_ACCESS_WRITEONLY :
                      PL_DESC_ACCESS_READONLY,
        };
        if (i == LETTERS) {
            at += snprintf(decls + at, sizeof(decls) - at, "layout(binding=%d) %s;\n",
                           binding, binds[i].decl);
            continue;
        }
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
    for (int i = 0; i < SHEETS; i++) {
        struct sheet *s = &g->sheets[i];
        pl_tex_destroy(g->gpu, &s->tex);
        free(s->slots);
        free(s->shelves.v);
        free(s->fresh.v);
    }
    void *lists[] = {
        g->runs.v, g->layers.v, g->parts.v, g->prints.v, g->weights.v,
        g->marks.v,
    };
    for (size_t i = 0; i < sizeof(lists) / sizeof(lists[0]); i++)
        free(lists[i]);
    free(g);
}

static struct slot *find_slot(const struct sheet *s, uint64_t id)
{
    int i = id * 0x9e3779b97f4a7c15u >> 32 & (s->cap_slots - 1);
    while (s->slots[i].id && s->slots[i].id != id)
        i = (i + 1) & (s->cap_slots - 1);
    return &s->slots[i];
}

static bool grow_slots(struct sheet *s)
{
    if (s->n_slots * 2 < s->cap_slots)
        return true;
    struct slot *old = s->slots;
    int n = s->cap_slots;
    s->slots = calloc(n ? n * 2 : 1024, sizeof(*old));
    if (!s->slots) {
        s->slots = old;
        return false;
    }
    s->cap_slots = n ? n * 2 : 1024;
    for (int i = 0; i < n; i++) {
        if (old[i].id)
            *find_slot(s, old[i].id) = old[i];
    }
    free(old);
    return true;
}

static bool reset_sheet(ASS_GPU *g, struct sheet *s, int size)
{
    bool masks = s == &g->sheets[MASK_SHEET];
    if (s->slots)
        memset(s->slots, 0, s->cap_slots * sizeof(*s->slots));
    s->n_slots = s->shelves.n = s->fresh.n = 0;
    s->bottom = masks ? WHITE : 0;
    if (masks)
        g->blank = true;
    if (s->tex && s->tex->params.w == size)
        return true;
    return pl_tex_recreate(g->gpu, &s->tex, &(struct pl_tex_params) {
        .w = size, .h = size, .format = g->fmt, .sampleable = true, .storable = true,
        .host_readable = g->fmt->caps & PL_FMT_CAP_HOST_READABLE,
    });
}

static bool reset_sheets(ASS_GPU *g)
{
    bool ok = true;
    for (int i = 0; i < SHEETS; i++)
        ok = reset_sheet(g, &g->sheets[i], g->atlas_start) && ok;
    return ok;
}

static bool place(struct sheet *s, int w, int h, ASS_GPUPlace *at)
{
    int size = s->tex->params.w, tall = (h + 7) & ~7;
    if (h > 256)
        tall = h;
    if (w > size)
        return false;
    for (int i = 0; i < s->shelves.n; i++) {
        struct shelf *k = &s->shelves.v[i];
        if (k->h >= h && k->h <= tall + (tall >> 2) && k->x + w <= size) {
            *at = (ASS_GPUPlace) {k->x, k->y, w, h};
            k->x += w;
            return true;
        }
    }
    if (s->bottom + h > size)
        return false;
    if (s->bottom + tall > size)
        tall = h;
    struct shelf *k = PUSH(&s->shelves);
    if (!k)
        return false;
    *k = (struct shelf) {s->bottom, tall, w};
    *at = (ASS_GPUPlace) {0, s->bottom, w, h};
    s->bottom += tall;
    return true;
}

static bool admit(ASS_GPU *g, struct sheet *to, const struct ba_sketch *s)
{
    if (!grow_slots(to))
        return false;
    if (find_slot(to, s->id)->id)
        return true;
    if (s->src && (!admit(g, to, s->src) || !admit(g, to, s->clip)))
        return false;
    for (int i = 0; i < s->n_prints; i++) {
        if (!admit(g, &g->sheets[LETTER_SHEET], s->prints[i].letter))
            return false;
    }
    struct slot slot = {.id = s->id};
    for (int i = 0; i < SKETCH_PARTS; i++) {
        if (s->parts[i].w && !place(to, s->parts[i].w, s->parts[i].h, &slot.at[i])) {
            g->full = to;
            return false;
        }
    }
    if (!grow_slots(to))
        return false;
    const struct ba_sketch **fresh = PUSH(&to->fresh);
    if (!fresh)
        return false;
    *fresh = s;
    *find_slot(to, s->id) = slot;
    to->n_slots++;
    return true;
}

static bool admit_all(ASS_GPU *g, const ASS_Scene *scene)
{
    g->full = NULL;
    for (int i = 0; i < scene->n; i++) {
        if (scene->sketches[i] && !admit(g, &g->sheets[MASK_SHEET], scene->sketches[i]))
            return false;
    }
    return true;
}

static bool settle(ASS_GPU *g, const ASS_Scene *scene)
{
    struct sheet *masks = &g->sheets[MASK_SHEET], *letters = &g->sheets[LETTER_SHEET];
    masks->fresh.n = letters->fresh.n = masks->resets = letters->resets = 0;
    while (!admit_all(g, scene)) {
        struct sheet *s = g->full;
        if (!s)
            return false;
        int size = s->tex->params.w;
        if (s->resets++)
            size *= 2;
        if (size > g->atlas_max || !reset_sheet(g, s, size))
            return false;
        if (s == letters && !reset_sheet(g, masks, masks->tex->params.w))
            return false;
    }
    return true;
}

static struct work *add_work(ASS_GPU *g, int stage, int groups)
{
    int n = g->lists[stage].n;
    if (!reserve(&g->lists[stage], n + groups, sizeof(*g->lists[stage].v))) {
        g->broken = true;
        return NULL;
    }
    g->lists[stage].n += groups;
    return g->lists[stage].v + n;
}

static void add_tiles(ASS_GPU *g, int stage, int index, int w, int h)
{
    int across = (w + TILE - 1) / TILE, down = (h + TILE - 1) / TILE;
    struct work *to = add_work(g, stage, across * down);
    for (int y = 0; to && y < down; y++) {
        for (int x = 0; x < across; x++)
            *to++ = (struct work) {index, y << 16 | x};
    }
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
    struct work *to = add_work(g, EDGES, (n + EDGE_GROUP - 2) / EDGE_GROUP);
    for (int at = 0; to && at < n - 1; at += EDGE_GROUP) {
        int count = n - 1 - at < EDGE_GROUP ? n - 1 - at : EDGE_GROUP;
        *to++ = (struct work) {index << 8 | count << 1 | side, g->n_points + at};
    }
    g->n_points += n;
}

static int steps(int size, int step)
{
    return (size + step - 1) / step;
}

static struct grid grid_of(const struct ba_layer *l)
{
    int w = steps(l->w, l->step_x), h = steps(l->h, l->step_y);
    int pad_x = l->pad_x / l->step_x, pad_y = l->pad_y / l->step_y;
    return (struct grid) {w, h, pad_x, pad_y, w + 2 * pad_x + 2, h + 2 * pad_y};
}

static size_t edge_cells(const struct ba_layer *l)
{
    if (!l->w)
        return 0;
    struct grid at = grid_of(l);
    return (size_t) at.stride * (at.rows + (l->n[1] ? at.h : 0));
}

static bool blurred(const struct ba_layer *l)
{
    return l->pad_x || l->pad_y;
}

static size_t blur_cells(const struct ba_layer *l)
{
    if (!blurred(l))
        return 0;
    struct grid at = grid_of(l);
    return (size_t) at.stride * at.rows;
}

static void mark_line(struct rim *rim, const double a[2], const double b[2])
{
    double far = fmax(fabs(b[0] - a[0]), fabs(b[1] - a[1]));
    int n = far < TILE ? 1 : far / TILE + 1, x0 = (int) a[0] / TILE, y0 = (int) a[1] / TILE;
    for (int i = 1; i <= n; i++) {
        int x1 = (int) (a[0] + (b[0] - a[0]) * i / n) / TILE;
        int y1 = (int) (a[1] + (b[1] - a[1]) * i / n) / TILE;
        for (int y = y0 < y1 ? y0 : y1; y <= (y0 < y1 ? y1 : y0); y++) {
            uint64_t *row = rim->v + y * rim->words;
            row[x0 / 64] |= UINT64_C(1) << x0 % 64;
            row[x1 / 64] |= UINT64_C(1) << x1 % 64;
        }
        x0 = x1;
        y0 = y1;
    }
}

static void widen(struct rim *rim, int times)
{
    while (times--) {
        for (int y = 0; y < rim->down; y++) {
            uint64_t *row = rim->v + y * rim->words, last = 0;
            for (int i = 0; i < rim->words; i++) {
                uint64_t v = row[i], next = i + 1 < rim->words ? row[i + 1] : 0;
                row[i] = v | v << 1 | last >> 63 | v >> 1 | next << 63;
                last = v;
            }
        }
    }
}

static void heighten(struct rim *rim, int times)
{
    while (times--) {
        for (int i = 0; i < rim->words; i++) {
            uint64_t last = 0;
            for (int y = 0; y < rim->down; y++) {
                uint64_t *at = rim->v + y * rim->words + i, v = *at;
                *at |= last | (y + 1 < rim->down ? at[rim->words] : 0);
                last = v;
            }
        }
    }
}

static void add_marked(ASS_GPU *g, int stage, int index, const struct rim *rim)
{
    int found = 0, n = rim->words * rim->down;
    uint64_t end = rim->across % 64 ? (UINT64_C(1) << rim->across % 64) - 1 : UINT64_MAX;
    for (int i = 0; i < n; i++) {
        if (i % rim->words == rim->words - 1)
            rim->v[i] &= end;
        found += __builtin_popcountll(rim->v[i]);
    }
    struct work *to = add_work(g, stage, found);
    for (int i = 0; to && i < n; i++) {
        for (uint64_t v = rim->v[i]; v; v &= v - 1) {
            int x = i % rim->words * 64 + __builtin_ctzll(v);
            *to++ = (struct work) {index, i / rim->words << 16 | x};
        }
    }
}

static void mark_edge(struct rim *rim, const double a[2], const double b[2])
{
    bool inside = true;
    for (int i = 0; i < 2; i++) {
        inside = inside && fmin(a[i], b[i]) >= rim->lo[i] && fmax(a[i], b[i]) <= rim->hi[i];
    }
    if (inside) {
        mark_line(rim, a, b);
        return;
    }
    double cuts[6] = {0};
    int n = 1;
    for (int i = 0; i < 2; i++) {
        for (int side = 0; side < 2 && a[i] != b[i]; side++) {
            double t = ((side ? rim->hi[i] : rim->lo[i]) - a[i]) / (b[i] - a[i]);
            if (t <= 0 || t >= 1)
                continue;
            int k = n++;
            for (; cuts[k - 1] > t; k--)
                cuts[k] = cuts[k - 1];
            cuts[k] = t;
        }
    }
    cuts[n] = 1;
    double from[2], to[2];
    for (int k = 0; k <= n; k++) {
        for (int i = 0; i < 2; i++)
            to[i] = fmin(fmax(a[i] + (b[i] - a[i]) * cuts[k], rim->lo[i]), rim->hi[i]);
        if (k)
            mark_line(rim, from, to);
        memcpy(from, to, sizeof(from));
    }
}

static void add_blur(ASS_GPU *g, const struct ba_layer *l, int index)
{
    const struct layer *at = &g->layers.v[index];
    struct rim rim = {
        .across = steps(at->small_w, TILE), .down = steps(at->small_h, TILE),
        .words = steps(at->small_w, 64 * TILE),
        .lo = {at->pad_x, at->pad_y}, .hi = {at->pad_x + at->w - 0.01, at->pad_y + at->h - 0.01},
    };
    if (rim.across * rim.down < RIM_LEAST) {
        add_tiles(g, ACROSS, index, at->small_w, at->small_h);
        add_tiles(g, DOWN, index, at->small_w, at->small_h);
        return;
    }
    size_t size = rim.words * rim.down * sizeof(*rim.v);
    if (!reserve(&g->marks, rim.words * rim.down, sizeof(*rim.v))) {
        g->broken = true;
        return;
    }
    rim.v = memset(g->marks.v, 0, size);
    for (int side = 0; side < 2; side++) {
        const struct ba_point *p = l->pts[side];
        for (int i = 0; i + 1 < l->n[side]; i++) {
            if (p[i].x == SKETCH_BREAK || p[i + 1].x == SKETCH_BREAK)
                continue;
            double a[2] = {p[i].x / l->step_x + at->pad_x, p[i].y / l->step_y + at->pad_y};
            double b[2] = {p[i + 1].x / l->step_x + at->pad_x, p[i + 1].y / l->step_y + at->pad_y};
            mark_edge(&rim, a, b);
        }
    }
    widen(&rim, steps(at->reach_x + 1, TILE));
    heighten(&rim, steps(at->reach_y + 1, TILE));
    add_marked(g, DOWN, index, &rim);
    heighten(&rim, steps(at->reach_y, TILE));
    add_marked(g, ACROSS, index, &rim);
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
    struct grid at = grid_of(l);
    uint32_t cells = g->n_edge_cells;
    *out = (struct layer) {
        .cells = {
            cells + at.pad_y * at.stride + at.pad_x,
            l->n[1] ? cells + (uint32_t) (at.stride * at.rows) : 0,
        },
        .small = cells, .stride = at.stride, .w = at.w, .h = at.h,
        .small_w = at.stride - 2, .small_h = at.rows, .pad_x = at.pad_x, .pad_y = at.pad_y,
        .step_x = l->step_x, .step_y = l->step_y,
        .blurred = blurred(l),
    };
    g->n_edge_cells += edge_cells(l);
    add_edges(g, l, index, 0);
    add_edges(g, l, index, 1);
    struct work *to = add_work(g, SUM, steps(at.h, ROW_GROUP));
    for (int y = 0; to && y < at.h; y += ROW_GROUP)
        *to++ = (struct work) {index, y};
    if (!out->blurred)
        return index;
    out->kernel_x = add_kernel(g, l->var_x, l->soften, &out->reach_x);
    out->kernel_y = add_kernel(g, l->var_y, l->soften, &out->reach_y);
    add_blur(g, l, index);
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

static void add_sketch(ASS_GPU *g, int stage, const struct ba_sketch *s)
{
    int first = add_layer(g, &s->layers[0]), second = add_layer(g, &s->layers[1]);
    const struct slot *slot = find_slot(&g->sheets[stage == INK ? LETTER_SHEET : MASK_SHEET], s->id);
    for (int i = 0; i < SKETCH_PARTS; i++) {
        const struct ba_part *p = &s->parts[i];
        if (!p->w)
            continue;
        add_part(g, stage, &(struct part) {
            .x = slot->at[i].x, .y = slot->at[i].y, .w = p->w, .h = p->h,
            .off_x = -p->margin, .off_y = -p->margin,
            .layer = p->layer ? second : first, .hole = p->hole < 0 ? -1 : first,
            .hole_x = p->hole_x, .hole_y = p->hole_y,
            .shift_x = p->shift_x, .shift_y = p->shift_y,
        });
    }
}

static void add_cast(ASS_GPU *g, const struct ba_sketch *s)
{
    const struct slot *slot = find_slot(&g->sheets[MASK_SHEET], s->id);
    int first = g->prints.n;
    if (!reserve(&g->prints, first + s->n_prints, sizeof(*g->prints.v))) {
        g->broken = true;
        return;
    }
    g->prints.n += s->n_prints;
    for (int i = 0; i < s->n_prints; i++) {
        const struct ba_print *p = &s->prints[i];
        const ASS_GPUPlace *at = &find_slot(&g->sheets[LETTER_SHEET], p->letter->id)->at[0];
        struct print *out = &g->prints.v[first + i];
        *out = (struct print) {.at = {at->x, at->y, at->w, at->h}};
        for (int j = 0; j < 3; j++)
            memcpy(out->m[j], p->m[j], sizeof(p->m[j]));
        out->m[0][3] = p->last;
    }
    for (int i = 0; i < SKETCH_PARTS; i++) {
        const struct ba_part *p = &s->parts[i];
        if (!p->w)
            continue;
        add_part(g, CAST, &(struct part) {
            .x = slot->at[i].x, .y = slot->at[i].y, .w = p->w, .h = p->h,
            .layer = first + p->layer, .hole = p->hole < 0 ? -1 : first,
            .hole_x = p->hole_x, .hole_y = p->hole_y,
            .shift_x = p->shift_x, .shift_y = p->shift_y,
        });
    }
}

static void add_clip(ASS_GPU *g, const struct ba_sketch *s)
{
    const struct sheet *masks = &g->sheets[MASK_SHEET];
    const ASS_GPUPlace *at = &find_slot(masks, s->id)->at[0];
    const ASS_GPUPlace *src = &find_slot(masks, s->src->id)->at[s->src_part];
    const ASS_GPUPlace *clip = &find_slot(masks, s->clip->id)->at[0];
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
    if (!reset_sheets(g) || !fit_buffer(g, CELLS, MIN_CELLS * 4)) {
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
        if (!(stages[stage].uses & USES(i)))
            continue;
        if (i == CELLS)
            bound[n].object = g->cells;
        else if (i < BUFFERS)
            bound[n].object = g->bufs[i];
        else
            bound[n].object = g->sheets[i == LETTERS || stage == INK ? LETTER_SHEET : MASK_SHEET].tex;
        if (i == LETTERS)
            bound[n].sample_mode = PL_TEX_SAMPLE_LINEAR;
        n++;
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

static bool send_work(ASS_GPU *g, uint32_t edges)
{
    struct work heads[STAGES];
    int n = STAGES;
    for (int i = 0; i < STAGES; i++) {
        heads[i] = (struct work) {n, g->lists[i].n};
        n += g->lists[i].n;
    }
    heads[CLEAR].what = edges;
    if (!fit_buffer(g, WORK, n * sizeof(*heads)))
        return false;
    write_input(g, WORK, 0, heads, sizeof(heads));
    size_t at = sizeof(heads);
    for (int i = 0; i < STAGES; i++) {
        size_t size = g->lists[i].n * sizeof(*heads);
        if (size)
            write_input(g, WORK, at, g->lists[i].v, size);
        at += size;
    }
    return true;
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
        l->wide = g->n_edge_cells;
        g->n_edge_cells += l->stride * l->small_h;
    }
    size_t edges = total - g->n_cells;
    next_inputs(g);
    bool ok = !g->broken && fit_buffer(g, CELLS, (total ? total : 1) * 4) &&
         send_points(g) &&
         send(g, LAYERS, g->layers.v, g->layers.n * sizeof(*g->layers.v)) &&
         send(g, PARTS, g->parts.v, g->parts.n * sizeof(*g->parts.v)) &&
         send(g, PRINTS, g->prints.v, g->prints.n * sizeof(*g->prints.v)) &&
         send_work(g, edges) &&
         send(g, WEIGHTS, g->weights.v, g->weights.n * sizeof(*g->weights.v));
    if (ok)
        run_stage(g, CLEAR, (edges + CLEAR_GROUP - 1) / CLEAR_GROUP);
    for (int i = EDGES; ok && i < STAGES; i++)
        run_stage(g, i, g->lists[i].n);
    for (int i = 0; i < STAGES; i++)
        g->lists[i].n = 0;
    g->n_points = g->runs.n = g->layers.n = g->parts.n = 0;
    g->prints.n = g->weights.n = 0;
    g->n_edge_cells = g->n_cells = 0;
    return ok;
}

static bool paint_sheet(ASS_GPU *g, int stage, const struct sheet *to)
{
    bool ok = true;
    for (int i = 0; ok && i < to->fresh.n; i++) {
        const struct ba_sketch *s = to->fresh.v[i];
        if (s->src || s->n_prints)
            continue;
        size_t edges = edge_cells(&s->layers[0]) + edge_cells(&s->layers[1]);
        size_t soft = blur_cells(&s->layers[0]) + blur_cells(&s->layers[1]);
        if (g->n_edge_cells + g->n_cells && g->n_edge_cells + g->n_cells + edges + soft > MAX_CELLS)
            ok = flush(g);
        g->n_cells += soft;
        add_sketch(g, stage, s);
    }
    return ok;
}

static bool paint(ASS_GPU *g)
{
    const struct sheet *masks = &g->sheets[MASK_SHEET];
    if (g->blank)
        add_part(g, PAINT, &(struct part) {.w = WHITE, .h = WHITE, .layer = -1});
    bool ok = paint_sheet(g, INK, &g->sheets[LETTER_SHEET]) && paint_sheet(g, PAINT, masks) &&
              flush(g);
    for (int i = 0; ok && i < masks->fresh.n; i++) {
        if (masks->fresh.v[i]->n_prints)
            add_cast(g, masks->fresh.v[i]);
    }
    for (int i = 0; ok && i < masks->fresh.n; i++) {
        const struct ba_sketch *s = masks->fresh.v[i];
        if (!s->src)
            continue;
        const ASS_GPUPlace *at = &find_slot(masks, s->id)->at[0];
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
        reset_sheets(g);
        return false;
    }
    g->blank = false;
    const struct sheet *masks = &g->sheets[MASK_SHEET];
    for (int i = 0; i < scene->n; i++) {
        const ASS_ScenePart *p = &scene->parts[i];
        if (!scene->sketches[i]) {
            places[i] = (ASS_GPUPlace) {2, 2, 4, 4};
            continue;
        }
        const ASS_GPUPlace *at = &find_slot(masks, scene->sketches[i]->id)->at[p->part];
        places[i] = (ASS_GPUPlace) {at->x + p->src_x, at->y + p->src_y, p->w, p->h};
    }
    *atlas = masks->tex;
    return true;
}
