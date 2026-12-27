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

struct band {
    float *acc;
    uint8_t *hit;
    int w, h, stride, hit_stride;
};

static void add_cell(struct band *b, int y, int x, float a, float c)
{
    float *row = b->acc + (size_t) y * b->stride;
    row[x] += a;
    row[x + 1] += c;
    uint8_t *hit = b->hit + (size_t) y * b->hit_stride;
    hit[x >> 4] = 1;
    hit[(x + 1) >> 4] = 1;
}

static void add_row(struct band *b, int y, float x0, float x1, float dy)
{
    if (x0 > x1) {
        float t = x0;
        x0 = x1;
        x1 = t;
    }
    if (x0 >= b->w)
        return;
    int i0 = x0, i1 = x1;
    if (i0 == i1) {
        float mid = (x0 + x1) / 2 - i0;
        add_cell(b, y, i0, dy * (1 - mid), dy * mid);
        return;
    }
    float per = dy / (x1 - x0);
    float first = i0 + 1 - x0;
    float area = per * first * first / 2;
    add_cell(b, y, i0, area, per * first - area);
    for (int i = i0 + 1; i < i1; i++)
        add_cell(b, y, i, per / 2, per / 2);
    float last = x1 - i1;
    area = per * last * last / 2;
    if (last > 0)
        add_cell(b, y, i1, per * last - area, area);
}

static void add_clamped(struct band *b, int y, float x0, float x1, float dy)
{
    float w = b->w;
    if (x0 >= 0 && x1 >= 0 && x0 <= w && x1 <= w) {
        add_row(b, y, x0, x1, dy);
        return;
    }
    if (x0 <= 0 && x1 <= 0) {
        add_cell(b, y, 0, dy, 0);
        return;
    }
    if (x0 >= w && x1 >= w)
        return;
    float lo = fminf(x0, x1), hi = fmaxf(x0, x1), span = hi - lo;
    if (lo < 0) {
        add_cell(b, y, 0, dy * -lo / span, 0);
        dy -= dy * -lo / span;
        span = hi;
        lo = 0;
    }
    if (hi > w) {
        dy *= (w - lo) / span;
        hi = w;
    }
    add_row(b, y, lo, hi, dy);
}

static void add_line(struct band *b, struct ba_line l, float top)
{
    float dir = 1, y0 = l.y0 - top, y1 = l.y1 - top, x0 = l.x0, x1 = l.x1;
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
    float slope = (x1 - x0) / (y1 - y0);
    float xmin = fminf(x0, x1), xmax = fmaxf(x0, x1);
    float from = fmaxf(y0, 0), to = fminf(y1, b->h);
    float x = x0 + (from - y0) * slope;
    for (int y = from; y < b->h && from < to; y++) {
        float next = fminf(y + 1, to);
        float nx = fminf(fmaxf(x0 + (next - y0) * slope, xmin), xmax);
        add_clamped(b, y, x, nx, dir * (next - from));
        x = nx;
        from = next;
    }
}

static void resolve_row(uint8_t *dst, float *acc, uint8_t *hit, int w)
{
    float sum = 0;
    for (int x = 0; x < w; x += 16) {
        int n = w - x < 16 ? w - x : 16;
        if (!hit[x >> 4]) {
            float a = fabsf(sum);
            memset(dst + x, a >= 1 ? 255 : (int) (a * 255 + 0.5f), n);
            continue;
        }
        hit[x >> 4] = 0;
        float v[16];
        for (int i = 0; i < 16; i++) {
            sum += acc[x + i];
            v[i] = sum;
        }
        memset(acc + x, 0, 16 * sizeof(*acc));
        for (int i = 0; i < n; i++) {
            float a = fabsf(v[i]);
            dst[x + i] = (int) ((a < 1 ? a : 1) * 255 + 0.5f);
        }
    }
}

bool ba_raster(struct ba_bitmap *b, const struct ba_lines *lines, struct ba_rect crop)
{
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < lines->n; i++) {
        struct ba_line l = lines->v[i];
        x0 = fminf(x0, fminf(l.x0, l.x1));
        y0 = fminf(y0, fminf(l.y0, l.y1));
        x1 = fmaxf(x1, fmaxf(l.x0, l.x1));
        y1 = fmaxf(y1, fmaxf(l.y0, l.y1));
    }
    x0 = floorf(fmaxf(x0, crop.x0));
    y0 = floorf(fmaxf(y0, crop.y0));
    x1 = ceilf(fminf(x1, crop.x1));
    y1 = ceilf(fminf(y1, crop.y1));
    if (!lines->n || x0 >= x1 || y0 >= y1)
        return ba_bitmap_alloc(b, 0, 0, 0, 0);
    if (!ba_bitmap_alloc(b, x0, y0, x1 - x0, y1 - y0))
        return false;

    struct band band = {.w = b->w, .stride = align_up(b->w + 2, 16)};
    band.hit_stride = band.stride / 16;
    int rows = BAND_CELLS / band.stride;
    rows = rows < 16 ? 16 : rows;
    rows = rows > b->h ? b->h : rows;
    band.acc = calloc((size_t) rows * band.stride, sizeof(float));
    band.hit = calloc(rows, band.hit_stride);
    if (!band.acc || !band.hit) {
        free(band.acc);
        free(band.hit);
        ba_bitmap_free(b);
        return false;
    }
    for (int i = 0; i < lines->n; i++) {
        lines->v[i].x0 -= x0;
        lines->v[i].x1 -= x0;
        lines->v[i].y0 -= y0;
        lines->v[i].y1 -= y0;
    }
    for (int y = 0; y < b->h; y += rows) {
        band.h = b->h - y < rows ? b->h - y : rows;
        for (int i = 0; i < lines->n; i++)
            add_line(&band, lines->v[i], y);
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
    free(band.acc);
    free(band.hit);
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

struct plane {
    uint16_t *px;
    int w, h, stride;
};

static bool plane_alloc(struct plane *p, int w, int h)
{
    p->w = w;
    p->h = h;
    p->stride = align_up(w, 32) + 64;
    p->px = alloc_aligned((size_t) p->stride * h * 2);
    return p->px;
}

static uint16_t *plane_row(const struct plane *p, int y)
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

SIMD static void weigh(uint16_t *restrict d, const uint16_t *a, const uint16_t *b,
                       uint16_t w, int n)
{
    for (int i = 0; i < n; i++)
        d[i] += (uint32_t) (uint16_t) (a[i] + b[i]) * w >> 16;
}

SIMD static void weigh_first(uint16_t *restrict d, const uint16_t *restrict s,
                             uint16_t w, int n)
{
    for (int i = 0; i < n; i++)
        d[i] = ((uint32_t) s[i] * w >> 16) + 4;
}

static void clear_edges(const struct plane *p)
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

static bool shrink(struct plane *p, bool vertical)
{
    struct plane q;
    if (!plane_alloc(&q, vertical ? p->w : p->w / 2, vertical ? p->h / 2 : p->h))
        return false;
    clear_edges(p);
    uint16_t *blank = calloc(p->stride, 2);
    for (int y = 0; blank && y < q.h; y++) {
        if (!vertical) {
            shrink_row(plane_row(&q, y), plane_row(p, y), q.w);
            continue;
        }
        const uint16_t *a = y ? plane_row(p, 2 * y - 1) : blank;
        const uint16_t *e = y < q.h - 1 ? plane_row(p, 2 * y + 2) : blank;
        blend4(plane_row(&q, y), a, plane_row(p, 2 * y), plane_row(p, 2 * y + 1), e, q.w);
    }
    free(p->px);
    *p = q;
    free(blank);
    return blank;
}

static bool grow(struct plane *p, bool vertical)
{
    struct plane q;
    if (!plane_alloc(&q, vertical ? p->w : p->w * 2, vertical ? p->h * 2 : p->h))
        return false;
    clear_edges(p);
    uint16_t *blank = calloc(p->stride, 2);
    for (int y = 0; blank && y < p->h; y++) {
        if (!vertical) {
            grow_row(plane_row(&q, y), plane_row(p, y), p->w);
            continue;
        }
        const uint16_t *cur = plane_row(p, y);
        lerp3(plane_row(&q, 2 * y), cur, y ? plane_row(p, y - 1) : blank, q.w);
        lerp3(plane_row(&q, 2 * y + 1), cur, y < p->h - 1 ? plane_row(p, y + 1) : blank, q.w);
    }
    free(p->px);
    *p = q;
    free(blank);
    return blank;
}

static bool convolve(struct plane *p, double var, bool vertical)
{
    uint16_t w[32];
    int r = make_kernel(w, var);
    struct plane q;
    if (!plane_alloc(&q, p->w, p->h))
        return false;
    clear_edges(p);
    uint16_t *blank = calloc(p->stride, 2);
    for (int y = 0; blank && y < p->h; y++) {
        uint16_t *d = plane_row(&q, y);
        const uint16_t *s = plane_row(p, y);
        weigh_first(d, s, w[0], p->w);
        for (int k = 1; k <= r; k++) {
            if (!vertical) {
                weigh(d, s - k, s + k, w[k], p->w);
                continue;
            }
            const uint16_t *a = y >= k ? plane_row(p, y - k) : blank;
            const uint16_t *b = y + k < p->h ? plane_row(p, y + k) : blank;
            weigh(d, a, b, w[k], p->w);
        }
    }
    free(p->px);
    *p = q;
    free(blank);
    return blank;
}

static bool soften(struct plane *p)
{
    struct plane q;
    if (!plane_alloc(&q, p->w, p->h))
        return false;
    clear_edges(p);
    uint16_t *blank = calloc(p->stride, 2);
    for (int y = 0; blank && y < p->h; y++) {
        const uint16_t *a = y ? plane_row(p, y - 1) : blank;
        const uint16_t *b = y < p->h - 1 ? plane_row(p, y + 1) : blank;
        tri(plane_row(&q, y), a, plane_row(p, y), b, p->w);
    }
    clear_edges(&q);
    for (int y = 0; y < p->h; y++) {
        const uint16_t *s = plane_row(&q, y);
        tri(plane_row(p, y), s - 1, s, s + 1, p->w);
    }
    free(q.px);
    free(blank);
    return blank;
}

static int pick_level(double *var)
{
    int level = 0;
    while (level < 10 && *var >= 16.0 * (1 << 2 * level))
        level++;
    double scale = 1 << 2 * level;
    *var = (*var - 0.5 * (scale - 1)) / scale;
    return level;
}

bool ba_bitmap_blur(struct ba_bitmap *b, double var_x, double var_y, int be)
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
    pad_x += lx ? 2 << lx : 0;
    pad_y += ly ? 2 << ly : 0;

    struct plane p;
    if (!plane_alloc(&p, align_up(b->w + 2 * pad_x, 1 << lx),
                     align_up(b->h + 2 * pad_y, 1 << ly)))
        return false;
    memset(p.px, 0, (size_t) p.stride * p.h * 2);
    for (int y = 0; y < b->h; y++)
        widen(plane_row(&p, y + pad_y) + pad_x, b->px + (size_t) y * b->stride, b->w);

    bool ok = true;
    for (int i = 0; i < ly; i++)
        ok = ok && shrink(&p, true);
    for (int i = 0; i < lx; i++)
        ok = ok && shrink(&p, false);
    if (var_x >= 1e-3)
        ok = ok && convolve(&p, var_x, false);
    if (var_y >= 1e-3)
        ok = ok && convolve(&p, var_y, true);
    for (int i = 0; i < lx; i++)
        ok = ok && grow(&p, false);
    for (int i = 0; i < ly; i++)
        ok = ok && grow(&p, true);
    for (int i = 0; i < passes; i++)
        ok = ok && soften(&p);

    struct ba_bitmap out;
    ok = ok && ba_bitmap_alloc(&out, b->x - pad_x, b->y - pad_y, p.w, p.h);
    if (ok) {
        for (int y = 0; y < p.h; y++)
            narrow(out.px + (size_t) y * out.stride, plane_row(&p, y), p.w);
        ba_bitmap_free(b);
        *b = out;
    }
    free(p.px);
    return ok;
}
