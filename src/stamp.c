#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "stamp.h"

#define FINER 1.5
#define SPREAD 0.75
#define PIXEL (1.0 / 12)
#define MARGIN 3
#define POINTS 40
#define POINT_COST 5
#define MOST_TEXELS (1 << 16)
#define MOST_BEND 1

typedef uint16_t shorts __attribute__((vector_size(4 * LANES)));

struct slope {
    double xx, xy, yx, yy, tilt;
};

static bool slope_at(struct slope *d, const double m[3][3], const float box[4])
{
    double lo = 1e9, hi = 0;
    for (int i = 0; i < 4; i++) {
        double z = m[2][0] * box[i & 1 ? 2 : 0] + m[2][1] * box[i & 2 ? 3 : 1] + m[2][2];
        lo = fmin(lo, z);
        hi = fmax(hi, z);
    }
    if (lo < 0.0625 || hi > 1.2 * lo)
        return false;
    d->tilt = hi / lo - 1;
    double x = (box[0] + box[2]) / 2, y = (box[1] + box[3]) / 2;
    double z = m[2][0] * x + m[2][1] * y + m[2][2];
    double at_x = (m[0][0] * x + m[0][1] * y + m[0][2]) / z;
    double at_y = (m[1][0] * x + m[1][1] * y + m[1][2]) / z;
    d->xx = (m[0][0] - at_x * m[2][0]) / z;
    d->xy = (m[0][1] - at_x * m[2][1]) / z;
    d->yx = (m[1][0] - at_y * m[2][0]) / z;
    d->yy = (m[1][1] - at_y * m[2][1]) / z;
    return true;
}

double ba_stamp_scale(const double m[3][3], const float box[4], const struct ba_soft *soft,
                      int points)
{
    struct slope d;
    if (!soft->on || points < POINTS || !slope_at(&d, m, box))
        return 0;
    double w = box[2] - box[0], h = box[3] - box[1];
    double wide = w * fabs(d.xx) + h * fabs(d.xy), tall = w * fabs(d.yx) + h * fabs(d.yy);
    if ((points - POINTS) * POINT_COST < (wide + 3) * (tall + 3) || wide * d.tilt > MOST_BEND)
        return 0;
    double major = fmax(hypot(d.xx, d.yx), hypot(d.xy, d.yy));
    double minor = fabs(d.xx * d.yy - d.xy * d.yx) / fmax(major, 1e-12);
    double k = SPREAD / (FINER * FINER);
    if (minor < 0.7 * major || k > soft->var_x + PIXEL || k > soft->var_y + PIXEL)
        return 0;
    return FINER * major;
}

static inline uint32_t blend(const uint8_t *a, const uint8_t *b, const uint8_t *c, int x)
{
    int sum = a[x - 1] + a[x + 1] + c[x - 1] + c[x + 1];
    return (sum + 2 * (a[x] + b[x - 1] + b[x + 1] + c[x]) + 4 * b[x] + 8) >> 4;
}

bool ba_stamp_make(struct ba_scratch *s, struct ba_stamp *t, const struct ba_path *p,
                   const float box[4], double scale)
{
    double w = (box[2] - box[0]) * scale + 1, h = (box[3] - box[1]) * scale + 1;
    if (!((w + 2 * MARGIN + 2) * (h + 2 * MARGIN + 2) < MOST_TEXELS))
        return false;
    int x0 = floor(box[0] * scale) - MARGIN, y0 = floor(box[1] * scale) - MARGIN;
    double m[3][3] = {{scale, 0, -x0}, {0, scale, -y0}, {0, 0, 1}};
    struct ba_rect all = {0, 0, ceil(w) + 2 * MARGIN + 1, ceil(h) + 2 * MARGIN + 1};
    struct ba_bitmap b;
    s->path.n = s->path.n_ends = 0;
    if (!ba_path_add(&s->path, p, m) || !ba_raster(s, &b, all))
        return false;
    int stride = all.x1;
    uint8_t *flat = calloc(2 * (size_t) stride, all.y1);
    t->px = calloc((size_t) stride * all.y1, 4);
    if (!flat || !t->px) {
        free(flat);
        free(t->px);
        t->px = NULL;
        ba_bitmap_free(&b);
        return false;
    }
    uint8_t *soft = flat + (size_t) stride * all.y1;
    for (int y = 0; y < b.h; y++)
        memcpy(flat + (size_t) (b.y + y) * stride + b.x, b.px + (size_t) y * b.stride, b.w);
    ba_bitmap_free(&b);
    for (int y = 1; y < all.y1 - 1; y++) {
        const uint8_t *row = flat + (size_t) y * stride;
        for (int x = 1; x < stride - 1; x++)
            soft[(size_t) y * stride + x] = blend(row - stride, row, row + stride, x);
    }
    for (int y = 0; y < all.y1 - 1; y++) {
        const uint8_t *a = soft + (size_t) y * stride, *c = a + stride;
        for (int x = 0; x < stride - 1; x++)
            t->px[(size_t) y * stride + x] = a[x] | a[x + 1] << 8 | c[x] << 16 |
                                             (uint32_t) c[x + 1] << 24;
    }
    free(flat);
    t->w = all.x1;
    t->h = all.y1;
    t->x = x0;
    t->y = y0;
    t->scale = scale;
    return true;
}

void ba_stamp_free(struct ba_stamp *t)
{
    free(t->px);
    *t = (struct ba_stamp) {0};
}

static bool invert(double out[3][3], const double m[3][3])
{
    for (int i = 0; i < 3; i++) {
        int a = (i + 1) % 3, b = (i + 2) % 3;
        for (int j = 0; j < 3; j++) {
            int c = (j + 1) % 3, d = (j + 2) % 3;
            out[j][i] = m[a][c] * m[b][d] - m[a][d] * m[b][c];
        }
    }
    double det = m[0][0] * out[0][0] + m[0][1] * out[1][0] + m[0][2] * out[2][0];
    if (!(fabs(det) > 1e-30))
        return false;
    for (int i = 0; i < 9; i++)
        out[i / 3][i % 3] /= det;
    return true;
}

bool ba_stamp_aim(struct ba_cast *c, const struct ba_stamp *t, const double m[3][3],
                  const float box[4], struct ba_soft *soft)
{
    struct slope d;
    double back[3][3], k = SPREAD / (t->scale * t->scale);
    if (!slope_at(&d, m, box) || !invert(back, m))
        return false;
    soft->var_x = fmax(soft->var_x + PIXEL - k * (d.xx * d.xx + d.xy * d.xy), 0);
    soft->var_y = fmax(soft->var_y + PIXEL - k * (d.yx * d.yx + d.yy * d.yy), 0);
    for (int j = 0; j < 3; j++) {
        c->m[0][j] = back[0][j] * t->scale - (t->x + 0.5) * back[2][j];
        c->m[1][j] = back[1][j] * t->scale - (t->y + 0.5) * back[2][j];
        c->m[2][j] = back[2][j];
    }
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (int i = 0; i < 4; i++) {
        double x = (t->x + (i & 1 ? t->w - 1 : 1)) / t->scale;
        double y = (t->y + (i & 2 ? t->h - 1 : 1)) / t->scale;
        double z = m[2][0] * x + m[2][1] * y + m[2][2];
        if (z < 0.03)
            return false;
        double px = (m[0][0] * x + m[0][1] * y + m[0][2]) / z;
        double py = (m[1][0] * x + m[1][1] * y + m[1][2]) / z;
        x0 = fmin(x0, px);
        y0 = fmin(y0, py);
        x1 = fmax(x1, px);
        y1 = fmax(y1, py);
    }
    if (!(x0 > -1e6 && y0 > -1e6 && x1 < 1e6 && y1 < 1e6))
        return false;
    c->stamp = t;
    c->box = (struct ba_rect) {floor(x0), floor(y0), ceil(x1), ceil(y1)};
    return true;
}

struct walk {
    int32_t u, v, du, dv;
};

KERNEL("avx2", void, add_span,
       (uint8_t *restrict d, const uint32_t *restrict px, int w, int h, struct walk k, int n),
       (d, px, w, h, k, n))
{
    ints lane, zero = {0}, right = zero + (w - 1), low = zero + (h - 1);
    for (int i = 0; i < LANES; i++)
        lane[i] = i;
    ints u = k.u + lane * k.du, v = k.v + lane * k.dv;
    for (int x = 0; x < n; x += LANES) {
        ints at_x = u >> 16, at_y = v >> 16, texel;
        at_x = (ints) PICK(at_x > zero, at_x, zero);
        at_x = (ints) PICK(at_x < right, at_x, right);
        at_y = (ints) PICK(at_y > zero, at_y, zero);
        at_y = (ints) PICK(at_y < low, at_y, low);
        ints at = (ints) ((shorts) at_y * (uint16_t) w) + at_x;
        for (int i = 0; i < LANES; i++)
            texel[i] = px[at[i]];
        ints fx = u >> 8 & 255, fy = v >> 8 & 255;
        shorts sx = (shorts) (fx | fx << 16);
        shorts sy = (shorts) ((256 - fy) | fy << 16);
        shorts left = (shorts) (texel & 0xff00ff), next = (shorts) texel >> 8;
        shorts row = (left * (256 - sx) + next * sx) >> 8;
        ints sum = (ints) (row * sy);
        sum = ((sum & 0xffff) + (sum >> 16 & 0xffff) + 128) >> 8;
        for (int i = 0; i < LANES; i++) {
            int all = d[x + i] + sum[i];
            d[x + i] = all < 255 ? all : 255;
        }
        u += k.du * LANES;
        v += k.dv * LANES;
    }
}

static void narrow(double *from, double *to, double at, double step, double most)
{
    double a = -at / step, b = (most - at) / step;
    if (fabs(step) < 1e-9) {
        a = at > 0 && at < most ? -1e9 : 1e9;
        b = -a;
    }
    *from = fmax(*from, fmin(a, b));
    *to = fmin(*to, fmax(a, b));
}

static void cast(struct ba_bitmap *out, const struct ba_cast *c)
{
    const struct ba_stamp *t = c->stamp;
    const double (*m)[3] = c->m;
    int x0 = c->box.x0 > out->x ? c->box.x0 : out->x, x1 = c->box.x1;
    int y0 = c->box.y0 > out->y ? c->box.y0 : out->y, y1 = c->box.y1;
    x1 = x1 < out->x + out->w ? x1 : out->x + out->w;
    y1 = y1 < out->y + out->h ? y1 : out->y + out->h;
    int n = x1 - x0;
    for (int y = y0; y < y1; y++) {
        double px = x0 + 0.5, py = y + 0.5, end = px + n;
        double z = 1 / (m[2][0] * px + m[2][1] * py + m[2][2]);
        double last = 1 / (m[2][0] * end + m[2][1] * py + m[2][2]);
        double u = (m[0][0] * px + m[0][1] * py + m[0][2]) * z;
        double v = (m[1][0] * px + m[1][1] * py + m[1][2]) * z;
        double du = ((m[0][0] * end + m[0][1] * py + m[0][2]) * last - u) / n;
        double dv = ((m[1][0] * end + m[1][1] * py + m[1][2]) * last - v) / n;
        double from = 0, to = n;
        narrow(&from, &to, u, du, t->w);
        narrow(&from, &to, v, dv, t->h);
        int a = floor(from), b = ceil(to);
        if (a >= b)
            continue;
        a -= (x0 - out->x + a) % LANES;
        struct walk k = {(u + a * du) * 65536, (v + a * dv) * 65536, du * 65536, dv * 65536};
        add_span(out->px + (size_t) (y - out->y) * out->stride + x0 - out->x + a,
                 t->px, t->w, t->h, k, b - a);
    }
}

bool ba_stamp_draw(struct ba_bitmap *out, const struct ba_cast *casts, int n,
                   struct ba_rect crop)
{
    struct ba_rect at = casts[0].box;
    for (int i = 1; i < n; i++) {
        const struct ba_rect *b = &casts[i].box;
        at.x0 = b->x0 < at.x0 ? b->x0 : at.x0;
        at.y0 = b->y0 < at.y0 ? b->y0 : at.y0;
        at.x1 = b->x1 > at.x1 ? b->x1 : at.x1;
        at.y1 = b->y1 > at.y1 ? b->y1 : at.y1;
    }
    at.x0 = at.x0 > crop.x0 ? at.x0 : crop.x0;
    at.y0 = at.y0 > crop.y0 ? at.y0 : crop.y0;
    at.x1 = at.x1 < crop.x1 ? at.x1 : crop.x1;
    at.y1 = at.y1 < crop.y1 ? at.y1 : crop.y1;
    if (!ba_bitmap_alloc(out, at.x0, at.y0, at.x1 - at.x0, at.y1 - at.y0))
        return false;
    if (!out->px)
        return true;
    memset(out->px, 0, (size_t) out->stride * out->h);
    for (int i = 0; i < n; i++)
        cast(out, &casts[i]);
    return true;
}
