#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "raster.h"
#include "spare.h"
#include "sys.h"

#define ALIGN 64
#define BAND_CELLS (1 << 16)
#define BLUR_KEEP 0.8
#define SPILL 3
#define EDGES 128
#define MAX_PIECES 12

static int align_up(int v, int a)
{
    return (v + a - 1) & ~(a - 1);
}

static void *alloc_aligned(size_t size)
{
    return ba_aligned_alloc(ALIGN, (size + ALIGN - 1) & ~(size_t) (ALIGN - 1));
}

bool ba_bitmap_alloc(struct ba_bitmap *b, int x, int y, int w, int h)
{
    *b = (struct ba_bitmap) {.x = x, .y = y};
    if (w <= 0 || h <= 0)
        return true;
    int stride = align_up(w, ALIGN);
    if (h > INT32_MAX / 2 / stride)
        return false;
    b->px = ba_spare_get((size_t) stride * h, &b->room);
    if (!b->px)
        return false;
    b->w = w;
    b->h = h;
    b->stride = stride;
    return true;
}

void ba_bitmap_free(struct ba_bitmap *b)
{
    ba_spare_put(b->px, b->room);
    *b = (struct ba_bitmap) {0};
}

static float lesser(float a, float b)
{
    return a < b ? a : b;
}

static float greater(float a, float b)
{
    return a > b ? a : b;
}

struct band {
    float *acc;
    uint8_t *hit;
    int w, h, stride, hit_stride;
};

static inline void add_cell(struct band *b, int y, int x, float a, float c)
{
    float *row = b->acc + (size_t) y * b->stride;
    row[x] += a;
    row[x + 1] += c;
    uint8_t *hit = b->hit + (size_t) y * b->hit_stride;
    hit[x >> 4] = 1;
    hit[(x + 1) >> 4] = 1;
}

static inline void add_row(struct band *b, int y, float x0, float x1, float dy)
{
    int i0 = x0, i1 = x1;
    if (i0 == i1) {
        float part = dy * ((x0 + x1) * 0.5f - i0);
        add_cell(b, y, i0, dy - part, part);
        return;
    }
    if (x0 > x1) {
        float t = x0;
        x0 = x1;
        x1 = t;
        int k = i0;
        i0 = i1;
        i1 = k;
    }
    float per = dy / (x1 - x0);
    float first = i0 + 1 - x0;
    float area = per * first * first * 0.5f;
    add_cell(b, y, i0, area, per * first - area);
    for (int i = i0 + 1; i < i1; i++)
        add_cell(b, y, i, per * 0.5f, per * 0.5f);
    float last = x1 - i1;
    area = per * last * last * 0.5f;
    add_cell(b, y, i1, per * last - area, area);
}

static void add_clamped(struct band *b, int y, float x0, float x1, float dy)
{
    float w = b->w;
    float lo = lesser(x0, x1), hi = greater(x0, x1), span = hi - lo;
    if (hi <= 0) {
        add_cell(b, y, 0, dy, 0);
        return;
    }
    if (lo >= w)
        return;
    if (lo < 0) {
        float out = dy * -lo / span;
        add_cell(b, y, 0, out, 0);
        dy -= out;
        span = hi;
        lo = 0;
    }
    if (hi > w) {
        dy *= (w - lo) / span;
        hi = w;
    }
    add_row(b, y, lo, hi, dy);
}

static void add_edge(struct band *b, float x0, float y0, float x1, float y1)
{
    float dir = 1;
    if (y0 > y1) {
        float t = y0;
        y0 = y1;
        y1 = t;
        t = x0;
        x0 = x1;
        x1 = t;
        dir = -1;
    }
    if (y1 <= 0 || y0 >= b->h || y0 == y1)
        return;
    float w = b->w;
    float xmin = lesser(x0, x1), xmax = greater(x0, x1);
    bool inside = xmin >= 0 && xmax <= w;
    int row = y0;
    if (y0 >= 0 && y1 <= row + 1) {
        if (inside)
            add_row(b, row, x0, x1, dir * (y1 - y0));
        else
            add_clamped(b, row, x0, x1, dir * (y1 - y0));
        return;
    }
    float slope = (x1 - x0) / (y1 - y0);
    float from = greater(y0, 0), to = lesser(y1, b->h);
    float x = lesser(greater(x0 + (from - y0) * slope, xmin), xmax);
    for (int y = from; y < b->h && from < to; y++) {
        float next = lesser(y + 1, to);
        float nx = lesser(greater(x0 + (next - y0) * slope, xmin), xmax);
        if (inside)
            add_row(b, y, x, nx, dir * (next - from));
        else
            add_clamped(b, y, x, nx, dir * (next - from));
        x = nx;
        from = next;
    }
}

typedef float vec4 __attribute__((vector_size(16)));
typedef int32_t ivec4 __attribute__((vector_size(16)));

INLINE vec4 running_sum(vec4 v, vec4 *sum)
{
    vec4 zero = {0};
    v += __builtin_shufflevector(zero, v, 0, 4, 5, 6);
    v += __builtin_shufflevector(zero, v, 0, 1, 4, 5);
    v += *sum;
    *sum = __builtin_shufflevector(v, v, 3, 3, 3, 3);
    return v;
}

INLINE ivec4 coverage(vec4 v)
{
    vec4 one = {1, 1, 1, 1};
    vec4 a = (vec4) ((ivec4) v & 0x7fffffff);
    ivec4 big = a > one;
    a = (vec4) (((ivec4) a & ~big) | ((ivec4) one & big));
    return __builtin_convertvector(a * 255 + 0.5f, ivec4);
}

INLINE void resolve_block(uint8_t *dst, float *acc, vec4 *sum)
{
    typedef uint8_t bytes16 __attribute__((vector_size(16)));
    vec4 v[4], none = {0};
    memcpy(v, acc, sizeof(v));
    ivec4 all = {0};
    for (int i = 0; i < 4; i++)
        all |= coverage(running_sum(v[i], sum)) << 8 * i;
    bytes16 out = (bytes16) all;
    out = __builtin_shufflevector(out, out, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    memcpy(dst, &out, sizeof(out));
    for (int i = 0; i < 4; i++)
        memcpy(acc + 4 * i, &none, sizeof(none));
}

INLINE int skip_blocks(const uint8_t *hit, int i, int blocks)
{
    if (++i >= blocks || hit[i])
        return i;
    const uint8_t *next = memchr(hit + i, 1, blocks - i);
    return next ? next - hit : blocks;
}

KERNEL("avx2", void, resolve_rows, (struct ba_bitmap *out, const struct band *b, int y),
       (out, b, y))
{
    int blocks = (b->w + 15) / 16;
    for (int row = 0; row < b->h; row++) {
        uint8_t *dst = out->px + (size_t) (y + row) * out->stride;
        float *acc = b->acc + (size_t) row * b->stride;
        uint8_t *hit = b->hit + (size_t) row * b->hit_stride;
        vec4 sum = {0};
        for (int i = 0; i < blocks; i++) {
            if (!hit[i]) {
                int end = skip_blocks(hit, i, blocks);
                memset(dst + 16 * i, coverage(sum)[0], 16 * (end - i));
                i = end;
                if (i == blocks)
                    break;
            }
            hit[i] = 0;
            resolve_block(dst + 16 * i, acc + 16 * i, &sum);
        }
        for (int x = b->w; x < b->w + SPILL; x++) {
            acc[x] = 0;
            hit[x >> 4] = 0;
        }
    }
}

static bool band_room(struct ba_scratch *s, size_t acc, size_t hit)
{
    if (acc > s->n_acc) {
        ba_aligned_free(s->acc);
        s->acc = alloc_aligned(acc * sizeof(float));
        s->n_acc = s->acc ? acc : 0;
        if (s->acc)
            memset(s->acc, 0, acc * sizeof(float));
    }
    if (hit > s->n_hit) {
        free(s->hit);
        s->hit = calloc(hit, 1);
        s->n_hit = s->hit ? hit : 0;
    }
    return s->acc && s->hit;
}

struct step {
    float a[EDGES], b[EDGES], c[EDGES];
    int32_t y[EDGES], x[EDGES];
};

struct edges {
    float x0[EDGES], y0[EDGES], x1[EDGES], y1[EDGES];
    struct step step[2];
    int32_t hard[EDGES];
};

#define LOAD(v, from) memcpy(&(v), from, sizeof(v))
#define STORE(to, v) memcpy(to, &(v), sizeof(v))
#define LESSER(a, b) PICK((a) < (b), a, b)
#define GREATER(a, b) PICK((a) > (b), a, b)

INLINE void weigh_step(struct step *s, int i, const floats *x0, const floats *x1,
                       const floats *dy, ints *hard)
{
    floats zero = {0}, tiny = zero + 1e-6f;
    floats lo = LESSER(*x0, *x1), hi = GREATER(*x0, *x1);
    ints cell = __builtin_convertvector(lo, ints);
    floats at = __builtin_convertvector(cell, floats);
    floats left = at + 1 - lo, right = hi - at - 1, span = hi - lo;
    right = GREATER(right, zero);
    floats per = 0.5f / GREATER(span, tiny);
    floats bent = left * left * per, plain = left - span * 0.5f;
    floats first = PICK(right > 0, bent, plain);
    floats both = 1 - right * right * per;
    floats a = *dy * first, b = *dy * (both - first), c = *dy * (1 - both);
    STORE(s->x + i, cell);
    STORE(s->a + i, a);
    STORE(s->b + i, b);
    STORE(s->c + i, c);
    *hard |= right > 1;
}

KERNEL("avx2", void, split_edges, (struct edges *restrict e, float w, float h, int n), (e, w, h, n))
{
    floats zero = {0}, one = zero + 1, tiny = zero + 1e-6f;
    ints last = (ints) {0} + ((int32_t) h - 1);
    for (int i = n; i % LANES; i++)
        e->x0[i] = e->y0[i] = e->x1[i] = e->y1[i] = 0;
    for (int i = 0; i < n; i += LANES) {
        floats x0, y0, x1, y1;
        LOAD(x0, e->x0 + i);
        LOAD(y0, e->y0 + i);
        LOAD(x1, e->x1 + i);
        LOAD(y1, e->y1 + i);
        ints down = y0 < y1;
        floats top = PICK(down, y0, y1), bottom = PICK(down, y1, y0);
        floats xt = PICK(down, x0, x1), xb = PICK(down, x1, x0), dir = PICK(down, one, -one);
        floats xmin = LESSER(x0, x1), xmax = GREATER(x0, x1);
        ints row = __builtin_convertvector(top, ints), next = row + 1;
        floats at = __builtin_convertvector(row, floats), turn = at + 1, tall = bottom - top;
        turn = LESSER(bottom, turn);
        tall = GREATER(tall, tiny);
        floats xm = xt + (xb - xt) * ((turn - top) / tall);
        xm = GREATER(xm, xmin);
        xm = LESSER(xm, xmax);
        xm = PICK(bottom > turn, xm, xb);
        floats upper = dir * (turn - top), lower = dir * (bottom - turn);
        ints hard = ~((xmin >= 0) & (xmax <= w) & (top >= 0) & (bottom <= h) &
                      (bottom <= at + 2));
        weigh_step(&e->step[0], i, &xt, &xm, &upper, &hard);
        weigh_step(&e->step[1], i, &xm, &xb, &lower, &hard);
        row = (ints) PICK(row < last, row, last);
        next = (ints) PICK(next < last, next, last);
        STORE(e->hard + i, hard);
        STORE(e->step[0].y + i, row);
        STORE(e->step[1].y + i, next);
    }
}

static void add_step(struct band *b, const struct step *s, int i)
{
    int x = s->x[i];
    float *cell = b->acc + (size_t) s->y[i] * b->stride + x;
    uint8_t *hit = b->hit + (size_t) s->y[i] * b->hit_stride;
    cell[0] += s->a[i];
    cell[1] += s->b[i];
    cell[2] += s->c[i];
    hit[x >> 4] = 1;
    hit[(x + 2) >> 4] = 1;
}

static void add_pieces(struct band *b, struct edges *e, int n)
{
    split_edges(e, b->w, b->h, n);
    for (int i = 0; i < n; i++) {
        if (e->hard[i]) {
            add_edge(b, e->x0[i], e->y0[i], e->x1[i], e->y1[i]);
            continue;
        }
        add_step(b, &e->step[0], i);
        add_step(b, &e->step[1], i);
    }
}

static int cut_edge(struct edges *out, int n, const struct edges *e, int i, int pieces)
{
    float x = e->x0[i], y = e->y0[i], part = 1.0f / pieces;
    float dx = (e->x1[i] - x) * part, dy = (e->y1[i] - y) * part;
    for (int k = 0; k < pieces; k++) {
        out->x0[n + k] = x + k * dx;
        out->y0[n + k] = y + k * dy;
        out->x1[n + k] = x + (k + 1) * dx;
        out->y1[n + k] = y + (k + 1) * dy;
    }
    out->x1[n + pieces - 1] = e->x1[i];
    out->y1[n + pieces - 1] = e->y1[i];
    return n + pieces;
}

static void add_edges(struct band *b, struct edges *e, struct edges *cut, int n)
{
    int n_cut = 0;
    split_edges(e, b->w, b->h, n);
    for (int i = 0; i < n; i++) {
        if (!e->hard[i]) {
            add_step(b, &e->step[0], i);
            add_step(b, &e->step[1], i);
            continue;
        }
        float reach = greater(fabsf(e->x1[i] - e->x0[i]), fabsf(e->y1[i] - e->y0[i]));
        if (!(reach < MAX_PIECES - 1)) {
            add_edge(b, e->x0[i], e->y0[i], e->x1[i], e->y1[i]);
            continue;
        }
        if (n_cut > EDGES - MAX_PIECES) {
            add_pieces(b, cut, n_cut);
            n_cut = 0;
        }
        n_cut = cut_edge(cut, n_cut, e, i, (int) (reach * 1.01f) + 1);
    }
    add_pieces(b, cut, n_cut);
}

KERNEL("avx2", void, subtract,
       (float *restrict d, const float *restrict s, float v, int n),
       (d, s, v, n))
{
    for (int i = 0; i < n; i++)
        d[i] = s[i] - v;
}

static int drop_unseen(struct edges *e, float w, float h, int n)
{
    int kept = 0, wall = -1;
    for (int i = 0; i < n; i++) {
        float x0 = e->x0[i], y0 = e->y0[i], x1 = e->x1[i], y1 = e->y1[i];
        if ((y0 <= 0 && y1 <= 0) || (y0 >= h && y1 >= h) || (x0 >= w && x1 >= w))
            continue;
        if (x0 <= 0 && x1 <= 0) {
            x0 = x1 = 0;
            y0 = lesser(greater(y0, 0), h);
            y1 = lesser(greater(y1, 0), h);
            if (wall >= 0 && e->y1[wall] == y0) {
                e->y1[wall] = y1;
                continue;
            }
            wall = kept;
        }
        e->x0[kept] = x0;
        e->y0[kept] = y0;
        e->x1[kept] = x1;
        e->y1[kept++] = y1;
    }
    return kept;
}

static void add_path(struct band *band, const struct ba_path *p, float dx, float dy, bool cut_off)
{
    struct edges e, cut;
    for (int from = 0, c = 0; from < p->n; from += EDGES) {
        int n = p->n - from < EDGES ? p->n - from : EDGES;
        subtract(e.x1, p->x + from, dx, n);
        subtract(e.y1, p->y + from, dy, n);
        memcpy(e.x0 + 1, e.x1, (n - 1) * sizeof(float));
        memcpy(e.y0 + 1, e.y1, (n - 1) * sizeof(float));
        e.x0[0] = from ? p->x[from - 1] - dx : 0;
        e.y0[0] = from ? p->y[from - 1] - dy : 0;
        for (; c < p->n_ends; c++) {
            int start = c ? p->end[c - 1] : 0;
            if (start >= from + n)
                break;
            if (start < from || start == p->end[c])
                continue;
            e.x0[start - from] = p->x[p->end[c] - 1] - dx;
            e.y0[start - from] = p->y[p->end[c] - 1] - dy;
        }
        if (cut_off)
            n = drop_unseen(&e, band->w, band->h, n);
        add_edges(band, &e, &cut, n);
    }
}

KERNEL("avx2", void, extent, (const float *v, int n, float *low, float *high), (v, n, low, high))
{
    floats lo, hi, at;
    for (int k = 0; k < LANES; k++) {
        lo[k] = 1e9f;
        hi[k] = -1e9f;
    }
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        LOAD(at, v + i);
        lo = LESSER(at, lo);
        hi = GREATER(at, hi);
    }
    *low = lo[0];
    *high = hi[0];
    for (int k = 1; k < LANES; k++) {
        *low = lesser(*low, lo[k]);
        *high = greater(*high, hi[k]);
    }
    for (; i < n; i++) {
        *low = lesser(v[i], *low);
        *high = greater(v[i], *high);
    }
}

void ba_path_bounds(const struct ba_path *p, float b[4])
{
    extent(p->x, p->n, &b[0], &b[2]);
    extent(p->y, p->n, &b[1], &b[3]);
}

bool ba_raster(struct ba_scratch *s, struct ba_bitmap *b, struct ba_rect crop)
{
    float at[4];
    ba_path_bounds(&s->path, at);
    int x0 = floorf(greater(at[0], crop.x0)), y0 = floorf(greater(at[1], crop.y0));
    int x1 = ceilf(lesser(at[2], crop.x1)), y1 = ceilf(lesser(at[3], crop.y1));
    if (x0 >= x1 || y0 >= y1)
        return ba_bitmap_alloc(b, 0, 0, 0, 0);
    if (!ba_bitmap_alloc(b, x0, y0, x1 - x0, y1 - y0))
        return false;

    struct band band = {.w = b->w, .stride = align_up(b->w + SPILL, 16)};
    band.hit_stride = band.stride / 16;
    int rows = BAND_CELLS / band.stride;
    rows = rows < 16 ? 16 : rows;
    rows = rows > b->h ? b->h : rows;
    if (!band_room(s, (size_t) rows * band.stride, (size_t) rows * band.hit_stride)) {
        ba_bitmap_free(b);
        return false;
    }
    band.acc = s->acc;
    band.hit = s->hit;
    for (int y = 0; y < b->h; y += rows) {
        band.h = b->h - y < rows ? b->h - y : rows;
        bool cut_off = at[0] < x0 || at[1] < y0 + y || at[2] > x1 ||
                       at[3] > y0 + y + band.h;
        add_path(&band, &s->path, x0, y0 + y, cut_off);
        resolve_rows(b, &band, y);
    }
    return true;
}

struct overlap {
    int x0, y0, x1, y1;
};

static bool intersect(struct overlap *o, const struct ba_bitmap *a,
                      const struct ba_bitmap *b, int dx, int dy)
{
    int bx = b->x + dx, by = b->y + dy;
    o->x0 = a->x > bx ? a->x : bx;
    o->y0 = a->y > by ? a->y : by;
    o->x1 = a->x + a->w < bx + b->w ? a->x + a->w : bx + b->w;
    o->y1 = a->y + a->h < by + b->h ? a->y + a->h : by + b->h;
    return o->x0 < o->x1 && o->y0 < o->y1;
}

static uint8_t *pixel(const struct ba_bitmap *b, int x, int y)
{
    return b->px + (size_t) (y - b->y) * b->stride + (x - b->x);
}

KERNEL("avx2", void, max_row, (uint8_t *restrict d, const uint8_t *restrict s, int n), (d, s, n))
{
    for (int i = 0; i < n; i++)
        d[i] = d[i] > s[i] ? d[i] : s[i];
}

KERNEL("avx2", void, cut_row, (uint8_t *restrict d, const uint8_t *restrict s, int n), (d, s, n))
{
    for (int i = 0; i < n; i++)
        d[i] = d[i] > s[i] ? d[i] - (s[i] >> 1) : 0;
}

KERNEL("avx2", void, mul_row,
       (uint8_t *restrict d, const uint8_t *restrict a, const uint8_t *restrict b, int n, uint8_t flip),
       (d, a, b, n, flip))
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (a[i] * (uint8_t) (b[i] ^ flip) + 255) >> 8;
}

KERNEL("avx2", bool, row_within,
       (const uint8_t *restrict a, const uint8_t *restrict b, int n, uint8_t slack),
       (a, b, n, slack))
{
    uint8_t over = 0;
    for (int i = 0; i < n; i++) {
        uint8_t room = b[i] > 255 - slack ? 255 : b[i] + slack;
        over |= a[i] > room;
    }
    return !over;
}

bool ba_bitmap_within(const struct ba_bitmap *a, const struct ba_bitmap *b, int slack)
{
    if (!a->px)
        return true;
    if (!b->px || a->x < b->x || a->y < b->y || a->x + a->w > b->x + b->w ||
        a->y + a->h > b->y + b->h)
        return false;
    for (int y = a->y; y < a->y + a->h; y++) {
        if (!row_within(pixel(a, a->x, y), pixel(b, a->x, y), a->w, slack))
            return false;
    }
    return true;
}

void ba_bitmap_max(struct ba_bitmap *dst, const struct ba_bitmap *src)
{
    struct overlap o;
    if (!dst->px || !src->px || !intersect(&o, dst, src, 0, 0))
        return;
    for (int y = o.y0; y < o.y1; y++)
        max_row(pixel(dst, o.x0, y), pixel(src, o.x0, y), o.x1 - o.x0);
}

void ba_bitmap_cut(struct ba_bitmap *dst, const struct ba_bitmap *hole)
{
    struct overlap o;
    if (!dst->px || !hole->px || !intersect(&o, dst, hole, 0, 0))
        return;
    for (int y = o.y0; y < o.y1; y++)
        cut_row(pixel(dst, o.x0, y), pixel(hole, o.x0, y), o.x1 - o.x0);
}

bool ba_bitmap_mul(struct ba_bitmap *out, const struct ba_bitmap *a,
                   const struct ba_bitmap *clip, int dx, int dy, bool inverse)
{
    struct overlap o = {0};
    bool hit = a->px && clip->px && intersect(&o, a, clip, dx, dy);
    if (inverse) {
        if (!ba_bitmap_alloc(out, a->x, a->y, a->w, a->h))
            return false;
        if (a->px)
            memcpy(out->px, a->px, (size_t) a->stride * a->h);
    } else if (!ba_bitmap_alloc(out, o.x0, o.y0, hit ? o.x1 - o.x0 : 0, o.y1 - o.y0)) {
        return false;
    }
    for (int y = o.y0; hit && y < o.y1; y++)
        mul_row(pixel(out, o.x0, y), pixel(a, o.x0, y),
                pixel(clip, o.x0 - dx, y - dy), o.x1 - o.x0, inverse ? 255 : 0);
    return true;
}

bool ba_bitmap_shift(struct ba_bitmap *out, const struct ba_bitmap *src, double dx, double dy)
{
    int ix = floor(dx), iy = floor(dy);
    int fx = lrint((dx - ix) * 128), fy = lrint((dy - iy) * 128);
    if (!ba_bitmap_alloc(out, src->x + ix, src->y + iy, src->px ? src->w + 1 : 0, src->h + 1))
        return false;
    int w00 = (128 - fx) * (128 - fy), w10 = fx * (128 - fy);
    int w01 = (128 - fx) * fy, w11 = fx * fy;
    for (int y = 0; y < out->h; y++) {
        const uint8_t *cur = y < src->h ? src->px + (size_t) y * src->stride : NULL;
        const uint8_t *up = y ? src->px + (size_t) (y - 1) * src->stride : NULL;
        uint8_t *d = out->px + (size_t) y * out->stride;
        for (int x = 0; x < out->w; x++) {
            int a = cur && x < src->w ? cur[x] : 0, b = cur && x ? cur[x - 1] : 0;
            int c = up && x < src->w ? up[x] : 0, e = up && x ? up[x - 1] : 0;
            d[x] = (a * w00 + b * w10 + c * w01 + e * w11 + 8192) >> 14;
        }
    }
    return true;
}

static bool plane_size(struct ba_plane *p, int w, int h)
{
    p->w = w;
    p->h = h;
    p->stride = align_up(w, 32) + 64;
    size_t need = (size_t) p->stride * h;
    if (need > p->size) {
        ba_aligned_free(p->px);
        p->px = alloc_aligned(need * 2);
        p->size = p->px ? need : 0;
    }
    return p->px;
}

static uint16_t *plane_row(const struct ba_plane *p, int y)
{
    return p->px + (size_t) y * p->stride + 32;
}

INLINE void widen(uint16_t *restrict d, const uint8_t *restrict s, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = s[i] << 6;
}

INLINE void narrow(uint8_t *restrict d, const uint16_t *restrict s, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t v = (uint16_t) (s[i] + 32) >> 6;
        d[i] = v > 255 ? 255 : v;
    }
}

INLINE void lerp3(uint16_t *restrict d, const uint16_t *near, const uint16_t *far, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (3 * near[i] + far[i] + 2) >> 2;
}

INLINE void tri(uint16_t *restrict d, const uint16_t *a, const uint16_t *b,
                const uint16_t *c, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (a[i] + 2 * b[i] + c[i] + 2) >> 2;
}

INLINE void grow_row(uint16_t *restrict d, const uint16_t *restrict s, int n)
{
    for (int i = 0; i < n; i++) {
        d[2 * i] = (uint16_t) (3 * s[i] + s[i - 1] + 2) >> 2;
        d[2 * i + 1] = (uint16_t) (3 * s[i] + s[i + 1] + 2) >> 2;
    }
}

INLINE uint16_t weigh_pair(const uint16_t *a, const uint16_t *b, uint16_t w, int i)
{
    return (uint32_t) (uint16_t) (a[i] + b[i]) * w >> 16;
}

INLINE void weigh(uint16_t *restrict d, const uint16_t *const *at, const uint16_t *w,
                  int r, int n)
{
    const uint16_t *const *a = at, *const *b = at;
    uint16_t bias = (r + 1) / 2, mid = w[0];
    int t = r & 1 ? 1 : 2;
    n = align_up(n, 32);
    if (r & 1) {
        const uint16_t *restrict c = at[0], *restrict a1 = a[-1], *restrict b1 = b[1];
        for (int i = 0; i < n; i++)
            d[i] = ((uint32_t) c[i] * mid >> 16) + bias + weigh_pair(a1, b1, w[1], i);
    } else {
        const uint16_t *restrict c = at[0];
        const uint16_t *restrict a1 = a[-1], *restrict b1 = b[1];
        const uint16_t *restrict a2 = a[-2], *restrict b2 = b[2];
        for (int i = 0; i < n; i++)
            d[i] = ((uint32_t) c[i] * mid >> 16) + bias + weigh_pair(a1, b1, w[1], i) +
                   weigh_pair(a2, b2, w[2], i);
    }
    for (t++; t <= r; t += 2) {
        const uint16_t *restrict a1 = a[-t], *restrict b1 = b[t];
        const uint16_t *restrict a2 = a[-t - 1], *restrict b2 = b[t + 1];
        for (int i = 0; i < n; i++)
            d[i] += weigh_pair(a1, b1, w[t], i) + weigh_pair(a2, b2, w[t + 1], i);
    }
}

static void clear_edges(const struct ba_plane *p)
{
    for (int y = 0; y < p->h; y++) {
        memset(plane_row(p, y) - 32, 0, 64);
        memset(plane_row(p, y) + p->w, 0, 2 * (p->stride - 32 - p->w));
    }
}

static int make_kernel(uint16_t *w, double var)
{
    int r = ceil(3 * sqrt(var));
    double g[32], sum = 1;
    r = r < 1 ? 1 : r > 30 ? 30 : r;
    g[0] = 1;
    for (int i = 1; i <= r; i++) {
        g[i] = exp(-i * i / (2 * var));
        sum += 2 * g[i];
    }
    for (int i = 0; i <= r; i++)
        w[i] = lrint(fmin(g[i] / sum * 65536, 65535));
    return r;
}

struct blur {
    struct ba_scratch *s;
    struct ba_plane *p, *q;
};

static bool next_plane(struct blur *b, int w, int h)
{
    if (!plane_size(b->q, w, h))
        return false;
    clear_edges(b->p);
    if (b->s->n_blank < (size_t) b->p->stride) {
        free(b->s->blank);
        b->s->blank = calloc(b->p->stride, 2);
        b->s->n_blank = b->s->blank ? b->p->stride : 0;
    }
    return b->s->blank;
}

static const uint16_t *row_or_blank(const struct blur *b, int y)
{
    return y < 0 || y >= b->p->h ? b->s->blank + 32 : plane_row(b->p, y);
}

static void swap_planes(struct blur *b)
{
    struct ba_plane *t = b->p;
    b->p = b->q;
    b->q = t;
}

KERNEL("avx2", bool, grow_across, (struct blur *b), (b))
{
    int w = b->p->w, h = b->p->h;
    if (!next_plane(b, w * 2, h))
        return false;
    for (int y = 0; y < h; y++)
        grow_row(plane_row(b->q, y), plane_row(b->p, y), w);
    swap_planes(b);
    return true;
}

KERNEL("avx2", bool, grow_down, (struct blur *b), (b))
{
    int w = b->p->w, h = b->p->h;
    if (!next_plane(b, w, h * 2))
        return false;
    for (int y = 0; y < 2 * h; y++)
        lerp3(plane_row(b->q, y), plane_row(b->p, y / 2),
              row_or_blank(b, y & 1 ? y / 2 + 1 : y / 2 - 1), w);
    swap_planes(b);
    return true;
}

#define PATCH 32
#define UNEVEN 0xffff

INLINE void find_flat(uint16_t *restrict out, const uint16_t *restrict s, int w)
{
    for (int x = 0; x < w; x += PATCH) {
        int from = x - 1, n = (w - x < PATCH ? w - x : PATCH) + 2;
        uint16_t odd = 0, v = s[x];
        for (int i = 0; i < n; i++)
            odd |= s[from + i] ^ v;
        *out++ = odd ? UNEVEN : v;
    }
}

INLINE uint16_t toward(uint16_t near, uint16_t far)
{
    return (uint16_t) (3 * near + far + 2) >> 2;
}

INLINE uint8_t level_of(uint16_t v)
{
    v = (uint16_t) (v + 32) >> 6;
    return v > 255 ? 255 : v;
}

INLINE void grow_patch(uint8_t *restrict d, const uint16_t *restrict near,
                       const uint16_t *restrict far)
{
    for (int i = 0; i < PATCH; i++) {
        uint16_t left = toward(near[i - 1], far[i - 1]), mid = toward(near[i], far[i]);
        uint16_t right = toward(near[i + 1], far[i + 1]);
        d[2 * i] = level_of(toward(mid, left));
        d[2 * i + 1] = level_of(toward(mid, right));
    }
}

KERNEL("avx2", bool, grow_out, (struct blur *b, struct ba_bitmap *out), (b, out))
{
    int w = b->p->w, h = b->p->h, patches = (w + PATCH - 1) / PATCH;
    if (!next_plane(b, 4 * patches, 1))
        return false;
    uint16_t *flat[3];
    for (int i = 0; i < 3; i++)
        flat[i] = b->q->px + i * patches;
    memset(flat[0], 0, patches * sizeof(uint16_t));
    find_flat(flat[1], plane_row(b->p, 0), w);
    for (int y = 0; y < h; y++) {
        const uint16_t *cur = plane_row(b->p, y);
        const uint16_t *above = row_or_blank(b, y - 1), *below = row_or_blank(b, y + 1);
        uint8_t *d = out->px + (size_t) 2 * y * out->stride;
        find_flat(flat[2], below, w);
        for (int i = 0; i < patches; i++) {
            int x = i * PATCH;
            uint16_t v = flat[1][i];
            if (v != UNEVEN && v == flat[0][i] && v == flat[2][i]) {
                uint16_t level = (v + 32) >> 6;
                level = level > 255 ? 255 : level;
                memset(d + 2 * x, level, 2 * PATCH);
                memset(d + out->stride + 2 * x, level, 2 * PATCH);
                continue;
            }
            grow_patch(d + 2 * x, cur + x, above + x);
            grow_patch(d + out->stride + 2 * x, cur + x, below + x);
        }
        uint16_t *first = flat[0];
        flat[0] = flat[1];
        flat[1] = flat[2];
        flat[2] = first;
    }
    return true;
}

struct kernel {
    uint16_t w[36];
    int r;
};

struct image {
    const struct ba_bitmap *b;
    int x, y, w, h;
};

#define LANE 32
#define BLOCK 64
#define STRIP 512
#define ROW (STRIP + 128)
#define RING 64
#define TRACK_FROM 16384

struct strip {
    const struct blur *b;
    const struct image *in;
    const struct kernel *kx, *ky;
    struct ba_bitmap *out;
    uint16_t *ring, *line;
    int x, n, w, h, blocks;
    bool track;
    int runs[STRIP / BLOCK];
};

static uint16_t *ring_row(const struct strip *s, int y)
{
    return s->ring + (size_t) (y & (RING - 1)) * ROW;
}

INLINE bool same_bytes(const uint8_t *restrict a, const uint8_t *restrict b, int n)
{
    uint8_t odd = 0;
    for (int i = 0; i < n; i++)
        odd |= a[i] ^ b[i];
    return !odd;
}

INLINE void compare_above(const struct strip *s, int y, bool *same, int blocks)
{
    const struct ba_bitmap *b = s->in->b;
    int row = y - s->in->y, left = s->in->x - s->x;
    if (row < 0 || row > b->h || !y) {
        memset(same, y > 0, blocks);
        return;
    }
    const uint8_t *px = row < b->h ? b->px + (size_t) row * b->stride : NULL;
    const uint8_t *above = row ? b->px + (size_t) (row - 1) * b->stride : NULL;
    for (int i = 0; i < blocks; i++) {
        int from = (i - 1) * BLOCK - left, to = from + BLOCK;
        if (from >= 0 && to <= b->w && px && above) {
            same[i] = same_bytes(px + from, above + from, BLOCK);
            continue;
        }
        from = from > 0 ? from : 0;
        to = to < b->w ? to : b->w;
        same[i] = from >= to || (px && above && same_bytes(px + from, above + from, to - from));
    }
}

INLINE const uint16_t *source_row(const struct strip *s, int y)
{
    const struct ba_bitmap *b = s->in->b;
    uint16_t *line = s->line + 32;
    int row = y - s->in->y, left = s->in->x - s->x, end = s->n + 32;
    if (row < 0 || row >= b->h) {
        memset(line - 32, 0, 2 * (end + 32));
        return line;
    }
    int from = left > -32 ? left : -32, to = left + b->w < end ? left + b->w : end;
    if (from >= to) {
        memset(line - 32, 0, 2 * (end + 32));
        return line;
    }
    memset(line - 32, 0, 2 * (from + 32));
    widen(line + from, b->px + (size_t) row * b->stride + from - left, to - from);
    memset(line + to, 0, 2 * (end - to));
    return line;
}

INLINE void across(const struct strip *s, uint16_t *d, const uint16_t *line, int from, int n)
{
    const uint16_t *at[61];
    int r = s->kx->r;
    line += from;
    if (!r) {
        memcpy(d + from, line, 2 * n);
        return;
    }
    if (s->track && !memcmp(line - r, line - r + 1, 2 * (n + 2 * r - 1))) {
        for (int i = 0; i < n; i++)
            d[from + i] = line[0];
        return;
    }
    for (int t = -r; t <= r; t++)
        at[r + t] = line + t;
    weigh(d + from, at + r, s->kx->w, r, n);
}

INLINE void down(const struct strip *s, int y, int from, int n, bool still)
{
    uint16_t sum[STRIP];
    const uint16_t *at[61], *v = ring_row(s, y) + from;
    int r = s->ky->r;
    if (r && !still) {
        for (int t = -r; t <= r; t++)
            at[r + t] = y + t < 0 || y + t >= s->h ? s->b->s->blank : ring_row(s, y + t) + from;
        weigh(sum, at + r, s->ky->w, r, n);
        v = sum;
    }
    if (s->out)
        narrow(s->out->px + (size_t) y * s->out->stride + s->x + from, v, align_up(n, LANE));
    else
        memcpy(plane_row(s->b->p, y) + s->x + from, v, 2 * n);
}

INLINE int run_end(const bool *same, int i, int blocks)
{
    int end = i + 1;
    while (end < blocks && same[end] == same[i])
        end++;
    return end;
}

INLINE int span(const struct strip *s, int from, int to)
{
    return (to * BLOCK < s->n ? to * BLOCK : s->n) - from * BLOCK;
}

INLINE void filter_row(struct strip *s, int y)
{
    uint16_t *d = ring_row(s, y);
    if (!s->track) {
        across(s, d, source_row(s, y), 0, s->n);
        return;
    }
    bool same[STRIP / BLOCK + 2];
    int moved = 0;
    compare_above(s, y, same, s->blocks + 2);
    for (int i = 0; i < s->blocks; i++) {
        same[i] = same[i] && same[i + 1] && same[i + 2];
        s->runs[i] = same[i] ? s->runs[i] + 1 : 1;
        moved += !same[i];
    }
    const uint16_t *line = moved ? source_row(s, y) : NULL;
    for (int i = 0, end; i < s->blocks; i = end) {
        end = run_end(same, i, s->blocks);
        if (same[i])
            memcpy(d + i * BLOCK, ring_row(s, y - 1) + i * BLOCK, 2 * span(s, i, end));
        else
            across(s, d, line, i * BLOCK, span(s, i, end));
    }
}

INLINE void finish_row(const struct strip *s, int y)
{
    int r = s->ky->r;
    if (!s->track) {
        down(s, y, 0, s->n, false);
        return;
    }
    bool still[STRIP / BLOCK], inside = y >= r && y + r < s->h;
    for (int i = 0; i < s->blocks; i++)
        still[i] = inside && s->runs[i] > 2 * r;
    for (int i = 0, end; i < s->blocks; i = end) {
        end = run_end(still, i, s->blocks);
        down(s, y, i * BLOCK, span(s, i, end), still[i]);
    }
}

KERNEL("avx2", void, filter_strip, (struct strip *s), (s))
{
    int r = s->ky->r;
    for (int y = 0; y < s->h + r; y++) {
        if (y < s->h)
            filter_row(s, y);
        else
            memset(s->runs, 0, sizeof(s->runs));
        if (y >= r)
            finish_row(s, y - r);
    }
}

static bool convolve(struct blur *b, const struct image *in, double var_x, double var_y,
                     struct ba_bitmap *out)
{
    struct kernel kx = {0}, ky = {0};
    kx.r = var_x >= 1e-3 ? make_kernel(kx.w, var_x) : 0;
    ky.r = var_y >= 1e-3 ? make_kernel(ky.w, var_y) : 0;
    int w = in->w, h = in->h;
    struct ba_scratch *s = b->s;
    if (!s->ring)
        s->ring = alloc_aligned((RING + 1) * ROW * sizeof(*s->ring));
    if (s->n_blank < ROW) {
        free(s->blank);
        s->blank = calloc(ROW, 2);
        s->n_blank = s->blank ? ROW : 0;
    }
    if (!s->ring || !s->blank || (!out && !plane_size(b->p, w, h)))
        return false;
    struct strip strip = {
        .b = b, .in = in, .kx = &kx, .ky = &ky, .out = out,
        .ring = s->ring, .line = s->ring + RING * ROW,
        .w = w, .h = h, .track = (size_t) w * h >= TRACK_FROM,
    };
    for (; strip.x < w; strip.x += STRIP) {
        strip.n = align_up(w - strip.x < STRIP ? w - strip.x : STRIP, LANE);
        strip.blocks = (strip.n + BLOCK - 1) / BLOCK;
        filter_strip(&strip);
    }
    return true;
}

KERNEL("avx2", void, store, (struct ba_bitmap *out, const struct ba_plane *p), (out, p))
{
    for (int y = 0; y < out->h; y++)
        narrow(out->px + (size_t) y * out->stride, plane_row(p, y), out->w);
}

KERNEL("avx2", bool, soften, (struct blur *b), (b))
{
    int w = b->p->w, h = b->p->h;
    if (!next_plane(b, w, h))
        return false;
    for (int y = 0; y < h; y++)
        tri(plane_row(b->q, y), row_or_blank(b, y - 1), plane_row(b->p, y),
            row_or_blank(b, y + 1), w);
    clear_edges(b->q);
    for (int y = 0; y < h; y++) {
        const uint16_t *s = plane_row(b->q, y);
        tri(plane_row(b->p, y), s - 1, s, s + 1, w);
    }
    return true;
}

static int pick_level(double *var)
{
    int level = 0;
    while (level < 10 && *var >= BLUR_KEEP * (1 << 2 * (level + 1)))
        level++;
    double scale = 1 << 2 * level;
    *var = (*var - (scale - 1) / 3) / scale;
    return level;
}

struct ba_soft ba_soft(double var_x, double var_y, int be)
{
    struct ba_soft s = {.passes = be > 4 ? 0 : be};
    if (be > 4) {
        var_x += be * 0.5;
        var_y += be * 0.5;
    }
    s.on = var_x >= 1e-3 || var_y >= 1e-3 || be;
    s.level_x = pick_level(&var_x);
    s.level_y = pick_level(&var_y);
    s.var_x = var_x;
    s.var_y = var_y;
    return s;
}

KERNEL("avx2", void, scale_by, (float *v, float k, int n), (v, k, n))
{
    for (int i = 0; i < n; i++)
        v[i] *= k;
}

struct ba_rect ba_soft_crop(struct ba_rect crop, const struct ba_soft *soft)
{
    int lx = soft->level_x, ly = soft->level_y;
    return (struct ba_rect) {
        crop.x0 >> lx, crop.y0 >> ly,
        (crop.x1 + (1 << lx) - 1) >> lx, (crop.y1 + (1 << ly) - 1) >> ly,
    };
}

bool ba_raster_soft(struct ba_scratch *s, struct ba_bitmap *b, struct ba_rect crop,
                    const struct ba_soft *soft)
{
    int lx = soft->level_x, ly = soft->level_y;
    if (lx)
        scale_by(s->path.x, 1.0f / (1 << lx), s->path.n);
    if (ly)
        scale_by(s->path.y, 1.0f / (1 << ly), s->path.n);
    return ba_raster(s, b, ba_soft_crop(crop, soft));
}

bool ba_bitmap_blur(struct ba_scratch *s, struct ba_bitmap *b, const struct ba_soft *soft)
{
    if (!b->px || !soft->on)
        return true;
    int lx = soft->level_x, ly = soft->level_y, passes = soft->passes;
    double var_x = soft->var_x, var_y = soft->var_y;
    int pad_x = ceil(3 * sqrt(var_x)) + (lx ? 1 : passes);
    int pad_y = ceil(3 * sqrt(var_y)) + (ly ? 1 : passes);
    struct blur blur = {s, &s->planes[0], &s->planes[1]};
    struct image in = {b, pad_x, pad_y, b->w + 2 * pad_x, b->h + 2 * pad_y};
    struct ba_bitmap out;
    if (in.w > INT32_MAX >> lx || in.h > INT32_MAX >> ly ||
        !ba_bitmap_alloc(&out, (b->x - pad_x) * (1 << lx), (b->y - pad_y) * (1 << ly),
                         in.w << lx, in.h << ly))
        return false;
    bool direct = !lx && !ly && !passes, joint = lx && ly && !passes;
    bool ok = convolve(&blur, &in, var_x, var_y, direct ? &out : NULL);
    for (int i = joint; i < lx; i++)
        ok = ok && grow_across(&blur);
    for (int i = joint; i < ly; i++)
        ok = ok && grow_down(&blur);
    for (int i = 0; i < passes; i++)
        ok = ok && soften(&blur);
    if (joint)
        ok = ok && grow_out(&blur, &out);
    else if (ok && !direct)
        store(&out, blur.p);
    if (!ok) {
        ba_bitmap_free(&out);
        return false;
    }
    ba_bitmap_free(b);
    *b = out;
    return true;
}

void ba_scratch_free(struct ba_scratch *s)
{
    ba_path_free(&s->path);
    ba_aligned_free(s->acc);
    free(s->hit);
    ba_aligned_free(s->planes[0].px);
    ba_aligned_free(s->planes[1].px);
    free(s->blank);
    ba_aligned_free(s->ring);
    free(s->pts);
}
