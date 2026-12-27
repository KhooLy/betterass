#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sketch.h"

#define LEAST 64
#define COARSE 4
#define WORTH 0.75

enum { EMPTY = 1, SOLID, MIXED };

struct rim {
    uint64_t *v;
    int16_t *turns[2];
    int across, down, words;
    double lo[2], hi[2];
};

struct view {
    int across, down;
    int *ends;
    uint8_t *coarse;
};

static int steps(int size, int step)
{
    return (size + step - 1) / step;
}

static void mark_line(struct rim *rim, const double a[2], const double b[2])
{
    double far = fmax(fabs(b[0] - a[0]), fabs(b[1] - a[1]));
    int n = far < SKETCH_TILE ? 1 : far / SKETCH_TILE + 1;
    int x0 = (int) a[0] / SKETCH_TILE, y0 = (int) a[1] / SKETCH_TILE;
    for (int i = 1; i <= n; i++) {
        int x1 = (int) (a[0] + (b[0] - a[0]) * i / n) / SKETCH_TILE;
        int y1 = (int) (a[1] + (b[1] - a[1]) * i / n) / SKETCH_TILE;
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

static void count_turns(struct rim *rim, const double a[2], const double b[2], int side)
{
    int turn = a[1] < b[1] ? 1 : -1;
    const double *top = turn > 0 ? a : b, *low = turn > 0 ? b : a;
    if (low[1] <= rim->lo[1] || top[1] > rim->hi[1])
        return;
    double slope = (b[0] - a[0]) / (b[1] - a[1]);
    int y = fmax(top[1], rim->lo[1]) / SKETCH_TILE, end = fmin(low[1], rim->hi[1]) / SKETCH_TILE;
    for (; y <= end; y++) {
        double at = fmin(fmax(y * SKETCH_TILE + SKETCH_TILE / 2, rim->lo[1]), rim->hi[1]);
        if (at < top[1] || at >= low[1])
            continue;
        double x = fmin(fmax(a[0] + (at - a[1]) * slope, rim->lo[0]), rim->hi[0]);
        rim->turns[side][y * rim->across + (int) x / SKETCH_TILE] += turn;
    }
}

static void trace(struct rim *rim, const struct ba_layer *l, const struct ba_grid *g)
{
    for (int side = 0; side < 2; side++) {
        const struct ba_point *p = l->pts[side];
        for (int i = 0; i + 1 < l->n[side]; i++) {
            if (p[i].x == SKETCH_BREAK || p[i + 1].x == SKETCH_BREAK)
                continue;
            double a[2] = {p[i].x / l->step_x + g->pad_x, p[i].y / l->step_y + g->pad_y};
            double b[2] = {p[i + 1].x / l->step_x + g->pad_x, p[i + 1].y / l->step_y + g->pad_y};
            mark_edge(rim, a, b);
            if (a[1] != b[1])
                count_turns(rim, a, b, side);
        }
    }
    int x0 = rim->lo[0] / SKETCH_TILE, x1 = rim->hi[0] / SKETCH_TILE;
    int y0 = rim->lo[1] / SKETCH_TILE, y1 = rim->hi[1] / SKETCH_TILE;
    for (int side = 0; side < 2 && l->n[side]; side++) {
        for (int y = y0; y <= y1; y++) {
            int16_t *row = rim->turns[side] + y * rim->across;
            uint64_t *marks = rim->v + y * rim->words;
            int sum = 0;
            for (int x = x0; x <= x1; x++) {
                int turn = row[x];
                row[x] = sum;
                if (sum && (y == y0 || y == y1 || x == x1))
                    marks[x / 64] |= UINT64_C(1) << x % 64;
                sum += turn;
            }
        }
    }
}

static int next(const uint64_t *row, int x, int end, bool set)
{
    while (x < end) {
        uint64_t v = (set ? row[x / 64] : ~row[x / 64]) >> x % 64;
        if (v) {
            x += __builtin_ctzll(v);
            return x < end ? x : end;
        }
        x = (x / 64 + 1) * 64;
    }
    return end;
}

static int count(struct rim *rim)
{
    uint64_t end = rim->across % 64 ? (UINT64_C(1) << rim->across % 64) - 1 : UINT64_MAX;
    int n = 0;
    for (int i = 0; i < rim->words * rim->down; i++) {
        if (i % rim->words == rim->words - 1)
            rim->v[i] &= end;
        n += __builtin_popcountll(rim->v[i]);
    }
    return n;
}

static bool list(struct ba_list *out, struct rim *rim)
{
    out->v = malloc((count(rim) + 1) * sizeof(*out->v));
    if (!out->v)
        return false;
    for (int i = 0; i < rim->words * rim->down; i++) {
        for (uint64_t v = rim->v[i]; v; v &= v - 1) {
            int x = i % rim->words * 64 + __builtin_ctzll(v);
            out->v[out->n++] = i / rim->words << 16 | x;
        }
    }
    return true;
}

static bool list_runs(struct ba_tiles *t, struct rim *rim)
{
    t->runs = malloc((count(rim) + 1) * sizeof(*t->runs));
    if (!t->runs)
        return false;
    for (int y = 0; y < rim->down; y++) {
        const uint64_t *row = rim->v + y * rim->words;
        for (int x = next(row, 0, rim->across, true), end; x < rim->across;
             x = next(row, end, rim->across, true)) {
            int i = y * rim->across + x;
            end = next(row, x, rim->across, false);
            t->runs[t->n_runs++] = (struct ba_tile_run) {
                x, y, end - x, {rim->turns[0][i], rim->turns[1][i]},
            };
        }
    }
    return true;
}

static bool know(struct ba_tiles *t, const struct rim *rim)
{
    int stride = rim->across + 1;
    t->known = malloc(stride * (rim->down + 1));
    if (!t->known)
        return false;
    memset(t->known, EMPTY, stride * (rim->down + 1));
    for (int y = 0; y < rim->down; y++) {
        const int16_t *a = rim->turns[0] + y * rim->across, *b = rim->turns[1] + y * rim->across;
        uint8_t *restrict row = t->known + y * stride;
        for (int x = 0; x < rim->across; x++)
            row[x] = EMPTY + ((a[x] | b[x]) != 0);
    }
    for (int i = 0; i < t->last.n; i++)
        t->known[(t->last.v[i] >> 16) * stride + (t->last.v[i] & 0xffff)] = MIXED;
    return true;
}

void ba_tiles_free(struct ba_tiles *t)
{
    if (!t)
        return;
    free(t->first.v);
    free(t->last.v);
    free(t->runs);
    free(t->known);
    free(t);
}

static struct ba_tiles *tiles_of(const struct ba_layer *l)
{
    struct ba_grid g = ba_grid_of(l);
    struct rim rim = {
        .across = steps(g.stride - 2, SKETCH_TILE), .down = steps(g.rows, SKETCH_TILE),
        .words = steps(g.stride - 2, 64 * SKETCH_TILE),
        .lo = {g.pad_x, g.pad_y}, .hi = {g.pad_x + g.w - 0.01, g.pad_y + g.h - 0.01},
    };
    int n = rim.across * rim.down;
    if (n < LEAST)
        return NULL;
    struct ba_tiles *t = calloc(1, sizeof(*t));
    rim.v = calloc(rim.words * rim.down, sizeof(*rim.v));
    rim.turns[0] = calloc(2 * n, sizeof(*rim.turns[0]));
    bool ok = t && rim.v && rim.turns[0];
    if (ok) {
        t->across = rim.across;
        t->down = rim.down;
        rim.turns[1] = rim.turns[0] + n;
        trace(&rim, l, &g);
        bool blurred = g.pad_x || g.pad_y;
        int more_x = steps(g.pad_x + 1, SKETCH_TILE), more_y = steps(g.pad_y + 1, SKETCH_TILE);
        if (blurred) {
            widen(&rim, more_x);
            heighten(&rim, more_y);
        }
        ok = list(&t->last, &rim) && know(t, &rim);
        heighten(&rim, more_y);
        if (blurred)
            ok = ok && list(&t->first, &rim);
        widen(&rim, more_x);
        ok = ok && list_runs(t, &rim);
    }
    free(rim.v);
    free(rim.turns[0]);
    if (ok)
        return t;
    ba_tiles_free(t);
    return NULL;
}

static int tile_at(int cell, int size)
{
    return cell < 0 || cell >= size * SKETCH_TILE ? size : cell / SKETCH_TILE;
}

static void reach(int *ends, int n, int start, int more, int step, int size)
{
    for (int i = 0; i < n; i++) {
        int from = start + i * SKETCH_TILE - more, to = start + i * SKETCH_TILE + SKETCH_TILE - 1;
        if (step > 1) {
            from = floor((from + 0.5) / step - 0.5);
            to = floor((to + 0.5) / step - 0.5) + 1;
        }
        ends[2 * i] = tile_at(from, size);
        ends[2 * i + 1] = tile_at(to, size);
    }
}

static void look_at(const struct ba_layer *l, struct view *v, uint8_t *out, int x, int y, int more)
{
    const struct ba_tiles *t = l->tiles;
    if (!t) {
        memset(out, MIXED, v->across * v->down);
        return;
    }
    int across = v->across, stride = t->across + 1, *cols = v->ends, *rows = v->ends + 2 * v->across;
    reach(cols, v->across, x, more, l->step_x, t->across);
    reach(rows, v->down, y, more, l->step_y, t->down);
    for (int i = 0; i < v->down; i++, out += v->across) {
        const uint8_t *a = t->known + rows[2 * i] * stride, *b = t->known + rows[2 * i + 1] * stride;
        for (int k = 0; k < across; k++) {
            int from = cols[2 * k], to = cols[2 * k + 1];
            out[k] = a[from] | a[to] | b[from] | b[to];
        }
    }
}

static void cut_part(struct ba_part *p, const struct view *v)
{
    int size = COARSE * SKETCH_TILE, n = 0, above = 0;
    int across = steps(v->across, COARSE), down = steps(v->down, COARSE);
    struct ba_cut *cuts = malloc(across * down * sizeof(*cuts));
    double kept = 0;
    for (int y = 0; cuts && y < down; y++) {
        const uint8_t *row = v->coarse + y * across;
        int first = n, end;
        for (int x = 0; x < across; x = end) {
            for (end = x + 1; end < across && row[end] == row[x]; end++)
                continue;
            if (row[x] == EMPTY)
                continue;
            struct ba_cut c = {x * size, y * size, end * size, (y + 1) * size, row[x] == SOLID};
            c.x1 = c.x1 < p->w ? c.x1 : p->w;
            c.y1 = c.y1 < p->h ? c.y1 : p->h;
            if (!c.solid)
                kept += (double) (c.x1 - c.x0) * (c.y1 - c.y0);
            int k = above;
            while (k < first && (cuts[k].x0 != c.x0 || cuts[k].x1 != c.x1 ||
                                 cuts[k].y1 != c.y0 || cuts[k].solid != c.solid))
                k++;
            if (k < first)
                cuts[k].y1 = c.y1;
            else
                cuts[n++] = c;
        }
        while (above < first && cuts[above].y1 < y * size)
            above++;
    }
    if (!cuts || kept > WORTH * p->w * p->h) {
        free(cuts);
        return;
    }
    p->cuts = cuts;
    p->n_cuts = n;
}

static void merge(uint8_t *restrict look, uint8_t *restrict value, const uint8_t *restrict hole, int n)
{
    for (int i = 0; i < n; i++) {
        uint8_t a = value[i], b = hole[i];
        uint8_t left = b == MIXED ? MIXED : b ^ MIXED;
        look[i] = (a == MIXED ? 0 : a) | (b == MIXED ? 0 : b << 2);
        value[i] = a == SOLID ? left : a;
    }
}

static void shrink(uint8_t *restrict out, uint8_t *restrict v, int across, int down)
{
    for (int y = 1; y < down; y++) {
        for (int x = 0; x < across; x++)
            v[x] |= v[y * across + x];
    }
    int whole = across / COARSE;
    for (int x = 0; x < whole; x++) {
        const uint8_t *at = v + x * COARSE;
        out[x] = at[0] | at[1] | at[2] | at[3];
    }
    for (int x = whole * COARSE; x < across; x++)
        out[whole] |= v[x];
}

static void look_part(struct ba_sketch *s, struct ba_part *p)
{
    struct view v = {.across = steps(p->w, SKETCH_TILE), .down = steps(p->h, SKETCH_TILE)};
    int n = v.across * v.down, wide = steps(v.across, COARSE);
    uint8_t *room = calloc(3, n);
    p->look = malloc(n);
    v.ends = malloc(2 * (v.across + v.down) * sizeof(*v.ends));
    if (room && p->look && v.ends) {
        uint8_t *value = room, *hole = room + n;
        bool shifted = p->shift_x || p->shift_y;
        v.coarse = room + 2 * n;
        s->size += n;
        look_at(&s->layers[p->layer], &v, value, 0, 0, shifted);
        if (p->hole >= 0)
            look_at(&s->layers[p->hole], &v, hole, p->hole_x, p->hole_y, shifted);
        else
            memset(hole, EMPTY, n);
        merge(p->look, value, hole, n);
        for (int y = 0; y < v.down; y += COARSE)
            shrink(v.coarse + y / COARSE * wide, value + y * v.across, v.across,
                   v.down - y < COARSE ? v.down - y : COARSE);
        cut_part(p, &v);
    } else {
        free(p->look);
        p->look = NULL;
    }
    free(v.ends);
    free(room);
}

void ba_sketch_tiles(struct ba_sketch *s)
{
    for (int i = 0; i < 2; i++) {
        struct ba_layer *l = &s->layers[i];
        if (l->w && !l->tiles)
            l->tiles = tiles_of(l);
        if (l->tiles)
            s->size += l->tiles->across * l->tiles->down * 4;
    }
    for (int i = 0; i < SKETCH_PARTS; i++) {
        struct ba_part *p = &s->parts[i];
        if (p->w && (s->layers[p->layer].tiles || (p->hole >= 0 && s->layers[p->hole].tiles)))
            look_part(s, p);
    }
}
