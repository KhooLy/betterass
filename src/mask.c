#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "render.h"

static void drop_shape(void *v)
{
    ba_outline_free(&((struct ba_shape *) v)->o);
}

static void drop_stroke(void *v)
{
    struct ba_stroke *s = v;
    ba_outline_free(&s->o[0]);
    ba_outline_free(&s->o[1]);
}

static void drop_lod(void *v)
{
    ba_path_free(&((struct ba_lod *) v)->path);
}

static void drop_shaped(void *v)
{
    free(*(void **) v);
}

static void drop_program(void *v)
{
    ba_program_free(*(struct ba_program **) v);
}

static void drop_mask(void *v)
{
    struct ba_mask *m = v;
    ba_bitmap_free(&m->fill);
    ba_bitmap_free(&m->border);
    ba_bitmap_free(&m->shadow);
}

static void drop_clip(void *v)
{
    ba_bitmap_free(&((struct ba_clip_mask *) v)->b);
}

static void drop_clipped(void *v)
{
    ba_bitmap_free(&((struct ba_clipped *) v)->b);
}

static size_t bytes(const struct ba_bitmap *b)
{
    return (size_t) b->stride * b->h;
}

static size_t mask_size(const void *v)
{
    const struct ba_mask *m = v;
    return sizeof(*m) + bytes(&m->fill) + bytes(&m->border) + bytes(&m->shadow);
}

static size_t clip_size(const void *v)
{
    return sizeof(struct ba_clip_mask) + bytes(&((const struct ba_clip_mask *) v)->b);
}

static size_t clipped_size(const void *v)
{
    return sizeof(struct ba_clipped) + bytes(&((const struct ba_clipped *) v)->b);
}

void ba_mask_maps(ASS_Renderer *r)
{
    r->shapes = (struct ba_map) {.value_size = sizeof(struct ba_shape), .drop = drop_shape};
    r->strokes = (struct ba_map) {.value_size = sizeof(struct ba_stroke), .drop = drop_stroke};
    r->lods = (struct ba_map) {.value_size = sizeof(struct ba_lod), .drop = drop_lod};
    r->shaped = (struct ba_map) {.value_size = 16, .drop = drop_shaped};
    r->fonts_by_name = (struct ba_map) {.value_size = 16};
    r->programs = (struct ba_map) {.value_size = 16, .drop = drop_program};
    r->masks = (struct ba_map) {.value_size = (sizeof(struct ba_mask) + 15) & ~15u,
                                .drop = drop_mask, .size = mask_size};
    r->clips = (struct ba_map) {.value_size = (sizeof(struct ba_clip_mask) + 15) & ~15u,
                                .drop = drop_clip, .size = clip_size};
    r->clipped = (struct ba_map) {.value_size = (sizeof(struct ba_clipped) + 15) & ~15u,
                                  .drop = drop_clipped, .size = clipped_size};
}

static void stroke_job(void *ctx, int i, int worker)
{
    (void) worker;
    ASS_Renderer *r = ctx;
    struct ba_stroke *s = r->stroke_jobs.v[i];
    s->ready = ba_stroke(s->o, &s->src->o, s->sx, s->sy, s->bx, s->by, 16);
}

struct ba_lod *ba_find_lod(ASS_Renderer *r, uint32_t id, int side,
                           const struct ba_outline *src, double scale)
{
    struct {
        uint32_t id;
        int side, level;
    } key = {id, side, 0};
    frexp(scale, &key.level);
    bool fresh;
    struct ba_lod *l = ba_map_get(&r->lods, &key, sizeof(key), r->frame, &fresh);
    if (fresh) {
        l->src = src;
        l->scale = ldexp(1, key.level);
        struct ba_lod **job = ba_push(&r->lod_jobs);
        if (job)
            *job = l;
    }
    return l;
}

static void lod_job(void *ctx, int i, int worker)
{
    (void) worker;
    struct ba_lod *l = ((ASS_Renderer *) ctx)->lod_jobs.v[i];
    l->ready = ba_path_simplify(&l->path, l->src, l->scale);
}

static void add_lod(struct ba_path *out, const struct ba_lod *l, double m[3][3], int x, int y)
{
    if (!l || !l->ready)
        return;
    double at[3][3];
    for (int j = 0; j < 3; j++) {
        at[0][j] = m[0][j] - m[2][j] * x;
        at[1][j] = m[1][j] - m[2][j] * y;
        at[2][j] = m[2][j];
    }
    ba_path_add(out, &l->path, at);
}

static struct ba_path *clean_path(struct ba_scratch *s)
{
    s->path.n = s->path.n_ends = 0;
    return &s->path;
}

static void raster_fill(ASS_Renderer *r, struct ba_scratch *s, const struct ba_draw *d,
                        struct ba_bitmap *out)
{
    struct ba_path *path = clean_path(s);
    for (int i = 0; i < d->n; i++) {
        struct ba_item *it = &r->items.v[d->first + i];
        add_lod(path, it->lod, it->fill, d->x, d->y);
    }
    ba_raster(s, out, d->crop);
}

static void raster_box(ASS_Renderer *r, struct ba_scratch *s, const struct ba_draw *d,
                       struct ba_bitmap *out)
{
    float xs[] = {0, 64, 64, 0}, ys[] = {0, 0, 64, 64};
    int end = 4;
    struct ba_lod unit = {
        .path = {.x = xs, .y = ys, .end = &end, .n = 4, .n_ends = 1}, .ready = true,
    };
    struct ba_path *path = clean_path(s);
    for (int i = 0; i < d->n; i++)
        add_lod(path, &unit, r->items.v[d->first + i].edge, d->x, d->y);
    ba_raster(s, out, d->crop);
}

static bool join(struct ba_bitmap *a, struct ba_bitmap *b)
{
    if (!b->px)
        return true;
    if (!a->px) {
        *a = *b;
        *b = (struct ba_bitmap) {0};
        return true;
    }
    int x0 = a->x < b->x ? a->x : b->x, y0 = a->y < b->y ? a->y : b->y;
    int x1 = a->x + a->w > b->x + b->w ? a->x + a->w : b->x + b->w;
    int y1 = a->y + a->h > b->y + b->h ? a->y + a->h : b->y + b->h;
    if (x0 != a->x || y0 != a->y || x1 != a->x + a->w || y1 != a->y + a->h) {
        struct ba_bitmap all;
        if (!ba_bitmap_alloc(&all, x0, y0, x1 - x0, y1 - y0))
            return false;
        memset(all.px, 0, bytes(&all));
        ba_bitmap_max(&all, a);
        ba_bitmap_free(a);
        *a = all;
    }
    ba_bitmap_max(a, b);
    ba_bitmap_free(b);
    return true;
}

static void raster_border(ASS_Renderer *r, struct ba_scratch *s, const struct ba_draw *d,
                          struct ba_bitmap *out)
{
    struct ba_bitmap side[2] = {0};
    for (int k = 0; k < 2; k++) {
        struct ba_path *path = clean_path(s);
        for (int i = 0; i < d->n; i++) {
            struct ba_item *it = &r->items.v[d->first + i];
            if (it->stroke && it->stroke->ready)
                add_lod(path, it->edge_lod[k], it->edge, d->x, d->y);
            else if (!k)
                add_lod(path, it->lod, it->fill, d->x, d->y);
        }
        ba_raster(s, &side[k], d->crop);
    }
    join(&side[0], &side[1]);
    ba_bitmap_free(&side[1]);
    *out = side[0];
}

static bool copy(struct ba_bitmap *dst, const struct ba_bitmap *src)
{
    if (!ba_bitmap_alloc(dst, src->x, src->y, src->w, src->h))
        return false;
    if (src->px)
        memcpy(dst->px, src->px, bytes(src));
    return true;
}

static double variance(int step)
{
    double s = expm1(step / 256.0) * 32;
    return s * s;
}

static void mask_job(void *ctx, int i, int worker)
{
    ASS_Renderer *r = ctx;
    const struct ba_draw *d = &r->draws.v[r->mask_jobs.v[i]];
    struct ba_scratch *s = &r->scratch[worker];
    struct ba_mask *m = d->mask;
    int flags = d->filter.flags;
    bool border = flags & MASK_BORDER, box = flags & MASK_BOX;
    bool edge = border || (box && (flags & MASK_SHADOW));
    bool see_fill = d->effect || (d->c[0] & 0xff) != 0xff;
    bool see_edge = edge && (d->c[2] & 0xff) != 0xff;
    bool see_shadow = (flags & MASK_SHADOW) && (d->c[3] & 0xff) != 0xff;
    bool in_border = flags & MASK_FILL_IN_BORDER, in_shadow = flags & MASK_FILL_IN_SHADOW;
    bool cut_edge = edge && !in_border && (see_edge || (!in_shadow && see_shadow));
    bool cut_shadow = border && in_border && !in_shadow && see_shadow;
    double vx = variance(d->filter.blur_x), vy = variance(d->filter.blur_y);

    if (see_fill || cut_edge || cut_shadow || (see_shadow && !edge)) {
        raster_fill(r, s, d, &m->fill);
        if (!border || box)
            ba_bitmap_blur(s, &m->fill, vx, vy, d->filter.be);
    }
    if (see_edge || (edge && see_shadow)) {
        if (box)
            raster_box(r, s, d, &m->border);
        else
            raster_border(r, s, d, &m->border);
        ba_bitmap_blur(s, &m->border, vx, vy, d->filter.be);
    }

    if (cut_edge && !in_shadow)
        ba_bitmap_cut(&m->border, &m->fill);
    if (see_shadow) {
        double sx = d->filter.shadow_x / 8.0, sy = d->filter.shadow_y / 8.0;
        const struct ba_bitmap *src = edge ? &m->border : &m->fill;
        bool whole = !((d->filter.shadow_x | d->filter.shadow_y) & 7);
        struct ba_bitmap holed = {0};
        if (cut_shadow && copy(&holed, src)) {
            ba_bitmap_cut(&holed, &m->fill);
            src = &holed;
        }
        m->shadow_dx = whole ? d->filter.shadow_x / 8 : 0;
        m->shadow_dy = whole ? d->filter.shadow_y / 8 : 0;
        if (!whole) {
            ba_bitmap_shift(&m->shadow, src, sx, sy);
        } else if (holed.px) {
            m->shadow = holed;
            holed = (struct ba_bitmap) {0};
        } else if (!edge) {
            m->shadow_is_fill = true;
        } else if (cut_edge && in_shadow) {
            copy(&m->shadow, src);
        } else {
            m->shadow_is_border = true;
        }
        ba_bitmap_free(&holed);
    }
    if (cut_edge && in_shadow)
        ba_bitmap_cut(&m->border, &m->fill);
    if (box && !border && !m->shadow_is_border)
        ba_bitmap_free(&m->border);
    m->ready = true;
}

static void clip_job(void *ctx, int i, int worker)
{
    ASS_Renderer *r = ctx;
    struct ba_clip_mask *m = r->clip_jobs.v[i];
    struct ba_scratch *s = &r->scratch[worker];
    add_lod(clean_path(s), m->lod, m->m, 0, 0);
    ba_raster(s, &m->b, m->crop);
    m->ready = true;
}

void ba_run_jobs(ASS_Renderer *r)
{
    ba_pool_run(r->pool, stroke_job, r, r->stroke_jobs.n);
    ba_pool_run(r->pool, lod_job, r, r->lod_jobs.n);
    ba_pool_run(r->pool, mask_job, r, r->mask_jobs.n);
    ba_pool_run(r->pool, clip_job, r, r->clip_jobs.n);
    for (int i = 0; i < r->mask_jobs.n; i++)
        r->mask_bytes += mask_size(r->draws.v[r->mask_jobs.v[i]].mask);
    for (int i = 0; i < r->clip_jobs.n; i++)
        r->mask_bytes += clip_size(r->clip_jobs.v[i]);
    r->stroke_jobs.n = r->lod_jobs.n = r->mask_jobs.n = r->clip_jobs.n = 0;
}

struct ba_clipped *ba_clip_bitmap(ASS_Renderer *r, const struct ba_bitmap *src, uint64_t id,
                                  const struct ba_clip_mask *clip, int dx, int dy,
                                  bool inverse)
{
    struct {
        uint64_t id;
        uint32_t clip;
        int dx, dy, inverse;
    } key = {id, clip->id, dx, dy, inverse};
    bool fresh;
    struct ba_clipped *c = ba_map_get(&r->clipped, &key, sizeof(key), r->frame, &fresh);
    if (fresh) {
        c->src = src;
        c->clip = clip;
        c->dx = dx;
        c->dy = dy;
        c->inverse = inverse;
        struct ba_clipped **job = ba_push(&r->cut_jobs);
        if (job)
            *job = c;
    }
    return c;
}

static void cut_job(void *ctx, int i, int worker)
{
    (void) worker;
    ASS_Renderer *r = ctx;
    struct ba_clipped *c = r->cut_jobs.v[i];
    c->ready = ba_bitmap_mul(&c->b, c->src, &c->clip->b, -c->dx, -c->dy, c->inverse);
}

void ba_run_clips(ASS_Renderer *r)
{
    ba_pool_run(r->pool, cut_job, r, r->cut_jobs.n);
    for (int i = 0; i < r->cut_jobs.n; i++)
        r->mask_bytes += clipped_size(r->cut_jobs.v[i]);
    r->cut_jobs.n = 0;
}
