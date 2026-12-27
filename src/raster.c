#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "raster.h"

#if defined(__x86_64__) && defined(__GLIBC__)
#define SIMD __attribute__((target_clones("avx2", "default")))
#else
#define SIMD
#endif

#define ALIGN 64
#define BAND_CELLS (1 << 16)
#define BLUR_KEEP 3.0

static int align_up(int v, int a)
{
    return (v + a - 1) & ~(a - 1);
}

static void *alloc_aligned(size_t size)
{
    void *p;
    return posix_memalign(&p, ALIGN, (size + ALIGN - 1) & ~(size_t) (ALIGN - 1)) ? NULL : p;
}

bool ba_bitmap_alloc(struct ba_bitmap *b, int x, int y, int w, int h)
{
    *b = (struct ba_bitmap) {.x = x, .y = y};
    if (w <= 0 || h <= 0)
        return true;
    int stride = align_up(w, ALIGN);
    if (h > INT32_MAX / 2 / stride)
        return false;
    b->px = alloc_aligned((size_t) stride * h);
    if (!b->px)
        return false;
    b->w = w;
    b->h = h;
    b->stride = stride;
    return true;
}

void ba_bitmap_free(struct ba_bitmap *b)
{
    free(b->px);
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

static vec4 running_sum(vec4 v, float *sum)
{
    vec4 zero = {0};
    v += __builtin_shuffle(zero, v, (ivec4) {0, 4, 5, 6});
    v += __builtin_shuffle(zero, v, (ivec4) {0, 1, 4, 5});
    v += *sum;
    *sum = v[3];
    return v;
}

static ivec4 coverage(vec4 v)
{
    vec4 one = {1, 1, 1, 1};
    vec4 a = (vec4) ((ivec4) v & 0x7fffffff);
    ivec4 big = a > one;
    a = (vec4) (((ivec4) a & ~big) | ((ivec4) one & big));
    return __builtin_convertvector(a * 255 + 0.5f, ivec4);
}

static void resolve_block(uint8_t *dst, float *acc, float *sum)
{
    typedef uint8_t bytes4 __attribute__((vector_size(4)));
    for (int i = 0; i < 16; i += 4) {
        vec4 v;
        memcpy(&v, acc + i, sizeof(v));
        bytes4 out = __builtin_convertvector(coverage(running_sum(v, sum)), bytes4);
        memcpy(dst + i, &out, 4);
    }
    memset(acc, 0, 16 * sizeof(*acc));
}

static void resolve_row(uint8_t *dst, float *acc, uint8_t *hit, int w)
{
    float sum = 0;
    for (int x = 0; x < w; x += 16) {
        if (hit[x >> 4]) {
            hit[x >> 4] = 0;
            resolve_block(dst + x, acc + x, &sum);
        } else {
            float a = fabsf(sum);
            memset(dst + x, a >= 1 ? 255 : (int) (a * 255 + 0.5f), 16);
        }
    }
}

static bool band_room(struct ba_scratch *s, size_t acc, size_t hit)
{
    if (acc > s->n_acc) {
        free(s->acc);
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

static void add_path(struct band *band, const struct ba_path *p, float dx, float dy)
{
    for (int c = 0, i = 0; c < p->n_ends; c++) {
        int end = p->end[c];
        float x0 = p->x[end - 1] - dx, y0 = p->y[end - 1] - dy;
        for (; i < end; i++) {
            float x1 = p->x[i] - dx, y1 = p->y[i] - dy;
            add_edge(band, x0, y0, x1, y1);
            x0 = x1;
            y0 = y1;
        }
    }
}

static void path_bounds(const struct ba_path *p, float b[4])
{
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < p->n; i++) {
        x0 = lesser(p->x[i], x0);
        x1 = greater(p->x[i], x1);
        y0 = lesser(p->y[i], y0);
        y1 = greater(p->y[i], y1);
    }
    b[0] = x0;
    b[1] = y0;
    b[2] = x1;
    b[3] = y1;
}

bool ba_raster(struct ba_scratch *s, struct ba_bitmap *b, struct ba_rect crop)
{
    float at[4];
    path_bounds(&s->path, at);
    int x0 = floorf(greater(at[0], crop.x0)), y0 = floorf(greater(at[1], crop.y0));
    int x1 = ceilf(lesser(at[2], crop.x1)), y1 = ceilf(lesser(at[3], crop.y1));
    if (x0 >= x1 || y0 >= y1)
        return ba_bitmap_alloc(b, 0, 0, 0, 0);
    if (!ba_bitmap_alloc(b, x0, y0, x1 - x0, y1 - y0))
        return false;

    struct band band = {.w = b->w, .stride = align_up(b->w + 2, 16)};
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
        add_path(&band, &s->path, x0, y0 + y);
        for (int i = 0; i < band.h; i++) {
            float *acc = band.acc + (size_t) i * band.stride;
            uint8_t *hit = band.hit + (size_t) i * band.hit_stride;
            resolve_row(b->px + (size_t) (y + i) * b->stride, acc, hit, b->w);
            for (int x = b->w; x < b->w + 2; x++) {
                acc[x] = 0;
                hit[x >> 4] = 0;
            }
        }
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

SIMD static void max_row(uint8_t *restrict d, const uint8_t *restrict s, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = d[i] > s[i] ? d[i] : s[i];
}

SIMD static void cut_row(uint8_t *restrict d, const uint8_t *restrict s, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = d[i] > s[i] ? d[i] - (s[i] >> 1) : 0;
}

SIMD static void mul_row(uint8_t *restrict d, const uint8_t *restrict a,
                         const uint8_t *restrict b, int n, uint8_t flip)
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (a[i] * (uint8_t) (b[i] ^ flip) + 255) >> 8;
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
        free(p->px);
        p->px = alloc_aligned(need * 2);
        p->size = p->px ? need : 0;
    }
    return p->px;
}

static uint16_t *plane_row(const struct ba_plane *p, int y)
{
    return p->px + (size_t) y * p->stride + 32;
}

SIMD static void widen(uint16_t *restrict d, const uint8_t *restrict s, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = s[i] << 6;
}

SIMD static void narrow(uint8_t *restrict d, const uint16_t *restrict s, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t v = (s[i] + 32) >> 6;
        d[i] = v > 255 ? 255 : v;
    }
}

SIMD static void blend4(uint16_t *restrict d, const uint16_t *a, const uint16_t *b,
                        const uint16_t *c, const uint16_t *e, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t outer = (uint16_t) (a[i] + e[i]) >> 1;
        uint16_t inner = (uint16_t) (b[i] + c[i]) >> 1;
        d[i] = (uint16_t) (outer + 3 * inner + 2) >> 2;
    }
}

SIMD static void lerp3(uint16_t *restrict d, const uint16_t *near, const uint16_t *far, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (3 * near[i] + far[i] + 2) >> 2;
}

SIMD static void tri(uint16_t *restrict d, const uint16_t *a, const uint16_t *b,
                     const uint16_t *c, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = (uint16_t) (a[i] + 2 * b[i] + c[i] + 2) >> 2;
}

SIMD static void shrink_row(uint16_t *restrict d, const uint16_t *restrict s, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t outer = (uint16_t) (s[2 * i - 1] + s[2 * i + 2]) >> 1;
        uint16_t inner = (uint16_t) (s[2 * i] + s[2 * i + 1]) >> 1;
        d[i] = (uint16_t) (outer + 3 * inner + 2) >> 2;
    }
}

SIMD static void grow_row(uint16_t *restrict d, const uint16_t *restrict s, int n)
{
    for (int i = 0; i < n; i++) {
        d[2 * i] = (uint16_t) (3 * s[i] + s[i - 1] + 2) >> 2;
        d[2 * i + 1] = (uint16_t) (3 * s[i] + s[i + 1] + 2) >> 2;
    }
}

SIMD static void weigh4(uint16_t *restrict d, const uint16_t *const *a,
                        const uint16_t *const *b, const uint16_t *w, int n)
{
    const uint16_t *a0 = a[0], *a1 = a[1], *a2 = a[2], *a3 = a[3];
    const uint16_t *b0 = b[0], *b1 = b[1], *b2 = b[2], *b3 = b[3];
    uint16_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int i = 0; i < n; i++) {
        uint16_t s0 = (uint32_t) (uint16_t) (a0[i] + b0[i]) * w0 >> 16;
        uint16_t s1 = (uint32_t) (uint16_t) (a1[i] + b1[i]) * w1 >> 16;
        uint16_t s2 = (uint32_t) (uint16_t) (a2[i] + b2[i]) * w2 >> 16;
        uint16_t s3 = (uint32_t) (uint16_t) (a3[i] + b3[i]) * w3 >> 16;
        d[i] += s0 + s1 + s2 + s3;
    }
}

SIMD static void weigh_first(uint16_t *restrict d, const uint16_t *restrict s,
                             uint16_t w, int bias, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = ((uint32_t) s[i] * w >> 16) + bias;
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

#define BLOCK 64
#define UNEVEN 0xffff

SIMD static void find_flat(uint16_t *restrict out, const uint16_t *restrict s, int w)
{
    for (int x = 0; x < w; x += BLOCK, out++) {
        int n = w - x < BLOCK ? w - x : BLOCK;
        uint16_t odd = 0, v = s[x];
        for (int i = 0; i < n; i++)
            odd |= s[x + i] ^ v;
        *out = odd ? UNEVEN : v;
    }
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

static bool shrink(struct blur *b, bool vertical)
{
    int w = vertical ? b->p->w : b->p->w / 2, h = vertical ? b->p->h / 2 : b->p->h;
    if (!next_plane(b, w, h))
        return false;
    for (int y = 0; y < h; y++) {
        if (vertical)
            blend4(plane_row(b->q, y), row_or_blank(b, 2 * y - 1), row_or_blank(b, 2 * y),
                   row_or_blank(b, 2 * y + 1), row_or_blank(b, 2 * y + 2), w);
        else
            shrink_row(plane_row(b->q, y), plane_row(b->p, y), w);
    }
    swap_planes(b);
    return true;
}

static bool grow(struct blur *b, bool vertical)
{
    int w = b->p->w, h = b->p->h;
    if (!next_plane(b, vertical ? w : w * 2, vertical ? h * 2 : h))
        return false;
    for (int y = 0; y < h; y++) {
        const uint16_t *cur = plane_row(b->p, y);
        if (vertical) {
            lerp3(plane_row(b->q, 2 * y), cur, row_or_blank(b, y - 1), w);
            lerp3(plane_row(b->q, 2 * y + 1), cur, row_or_blank(b, y + 1), w);
        } else {
            grow_row(plane_row(b->q, y), cur, w);
        }
    }
    swap_planes(b);
    return true;
}

struct kernel {
    uint16_t w[36];
    int r;
};

static void convolve_span(const struct blur *b, const struct kernel *k, int y, int x, int n,
                          bool vertical)
{
    uint16_t *d = plane_row(b->q, y) + x;
    const uint16_t *s = plane_row(b->p, y) + x;
    weigh_first(d, s, k->w[0], (k->r + 1) / 2, n);
    for (int t = 1; t <= k->r; t += 4) {
        const uint16_t *lo[4], *hi[4];
        for (int i = 0; i < 4; i++) {
            bool used = t + i <= k->r;
            lo[i] = !used ? b->s->blank + 32 : vertical ? row_or_blank(b, y - t - i) + x :
                    s - t - i;
            hi[i] = !used ? b->s->blank + 32 : vertical ? row_or_blank(b, y + t + i) + x :
                    s + t + i;
        }
        weigh4(d, lo, hi, k->w + t, n);
    }
}

static void fill(uint16_t *d, uint16_t v, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = v;
}

static bool flat_room(struct ba_scratch *s, size_t flat, size_t runs)
{
    if (flat > s->n_flat) {
        free(s->flat);
        s->flat = malloc(flat * sizeof(*s->flat));
        s->n_flat = s->flat ? flat : 0;
    }
    if (runs > s->n_runs) {
        free(s->runs);
        s->runs = malloc(runs * sizeof(*s->runs));
        s->n_runs = s->runs ? runs : 0;
    }
    return s->flat && s->runs;
}

static void convolve_row(const struct blur *b, const struct kernel *k, int y, bool vertical,
                         const uint16_t *flat, const bool *even)
{
    int w = b->p->w, from = 0;
    for (int x = 0, i = 0; x < w; x += BLOCK, i++) {
        if (!even[i])
            continue;
        if (x > from)
            convolve_span(b, k, y, from, x - from, vertical);
        from = x + BLOCK < w ? x + BLOCK : w;
        fill(plane_row(b->q, y) + x, flat[i], from - x);
    }
    if (from < w)
        convolve_span(b, k, y, from, w - from, vertical);
}

static bool convolve(struct blur *b, double var, bool vertical)
{
    struct kernel k = {0};
    k.r = make_kernel(k.w, var);
    int w = b->p->w, h = b->p->h, blocks = (w + BLOCK - 1) / BLOCK;
    if (!next_plane(b, w, h))
        return false;
    if (blocks < 4) {
        for (int y = 0; y < h; y++)
            convolve_span(b, &k, y, 0, w, vertical);
        swap_planes(b);
        return true;
    }
    if (!flat_room(b->s, (size_t) blocks * (h + 1), 2 * blocks))
        return false;
    uint16_t *flat = b->s->flat;
    int *runs = b->s->runs;
    bool *even = (bool *) (runs + blocks);
    memset(runs, 0, blocks * sizeof(*runs));
    for (int y = 0; y < h; y++)
        find_flat(flat + (size_t) y * blocks, plane_row(b->p, y), w);
    for (int y = 0; !vertical && y < h; y++) {
        const uint16_t *f = flat + (size_t) y * blocks;
        for (int i = 0; i < blocks; i++) {
            uint16_t before = i ? f[i - 1] : 0, after = i + 1 < blocks ? f[i + 1] : 0;
            bool narrow_next = i + 2 == blocks && w % BLOCK && w % BLOCK < k.r;
            even[i] = f[i] != UNEVEN && before == f[i] && after == f[i] &&
                      (!narrow_next || !f[i]);
        }
        convolve_row(b, &k, y, false, f, even);
    }
    for (int y = 0, seen = 0; vertical && y < h; y++) {
        for (; seen < h && seen <= y + k.r; seen++) {
            const uint16_t *f = flat + (size_t) seen * blocks;
            for (int i = 0; i < blocks; i++) {
                bool same = seen && f[i] != UNEVEN && f[i] == f[i - blocks];
                runs[i] = f[i] == UNEVEN ? 0 : same ? runs[i] + 1 : 1;
            }
        }
        bool inside = y >= k.r && y + k.r < h;
        for (int i = 0; i < blocks; i++)
            even[i] = inside && runs[i] > 2 * k.r;
        convolve_row(b, &k, y, true, flat + (size_t) y * blocks, even);
    }
    swap_planes(b);
    return true;
}

static bool soften(struct blur *b)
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
    *var = (*var - 0.5 * (scale - 1)) / scale;
    return level;
}

bool ba_bitmap_blur(struct ba_scratch *s, struct ba_bitmap *b, double var_x, double var_y,
                    int be)
{
    if (!b->px || (var_x < 1e-3 && var_y < 1e-3 && !be))
        return true;
    int passes = be;
    if (be > 4) {
        var_x += be * 0.5;
        var_y += be * 0.5;
        passes = 0;
    }
    int pad_x = ceil(3 * sqrt(var_x)) + passes, pad_y = ceil(3 * sqrt(var_y)) + passes;
    int lx = pick_level(&var_x), ly = pick_level(&var_y);
    pad_x += lx ? 1 << lx : 0;
    pad_y += ly ? 1 << ly : 0;

    struct blur blur = {s, &s->planes[0], &s->planes[1]};
    if (!plane_size(blur.p, align_up(b->w + 2 * pad_x, 1 << lx),
                    align_up(b->h + 2 * pad_y, 1 << ly)))
        return false;
    for (int y = 0; y < blur.p->h; y++) {
        uint16_t *d = plane_row(blur.p, y);
        if (y < pad_y || y >= pad_y + b->h) {
            memset(d, 0, blur.p->w * 2);
            continue;
        }
        memset(d, 0, pad_x * 2);
        widen(d + pad_x, b->px + (size_t) (y - pad_y) * b->stride, b->w);
        memset(d + pad_x + b->w, 0, (blur.p->w - pad_x - b->w) * 2);
    }

    bool ok = true;
    for (int i = 0; i < ly; i++)
        ok = ok && shrink(&blur, true);
    for (int i = 0; i < lx; i++)
        ok = ok && shrink(&blur, false);
    if (var_x >= 1e-3)
        ok = ok && convolve(&blur, var_x, false);
    if (var_y >= 1e-3)
        ok = ok && convolve(&blur, var_y, true);
    for (int i = 0; i < lx; i++)
        ok = ok && grow(&blur, false);
    for (int i = 0; i < ly; i++)
        ok = ok && grow(&blur, true);
    for (int i = 0; i < passes; i++)
        ok = ok && soften(&blur);

    struct ba_bitmap out;
    if (!ok || !ba_bitmap_alloc(&out, b->x - pad_x, b->y - pad_y, blur.p->w, blur.p->h))
        return false;
    for (int y = 0; y < out.h; y++)
        narrow(out.px + (size_t) y * out.stride, plane_row(blur.p, y), out.w);
    ba_bitmap_free(b);
    *b = out;
    return true;
}

void ba_scratch_free(struct ba_scratch *s)
{
    ba_path_free(&s->path);
    free(s->acc);
    free(s->hit);
    free(s->planes[0].px);
    free(s->planes[1].px);
    free(s->blank);
    free(s->flat);
    free(s->runs);
    free(s->pts);
}
