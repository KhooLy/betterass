#include <math.h>
#include <string.h>

#include "render.h"

#define FINER 1.0
#define SOFT_TEXELS 1.0
#define MOST_TEXELS 60000
#define MOST_BEND 4
#define SIZES 4
#define BLURS 8
#define NO_BLUR -1000

struct key {
    uint32_t shape, stroke;
    int size, blur_x, blur_y;
};

static double sigma(int step, int be)
{
    double s = expm1(step / 256.0) * 32;
    return sqrt(s * s + be * 0.5);
}

static int blur_level(double s)
{
    return s < 0.05 ? NO_BLUR : (int) lrint(log2(s) * BLURS);
}

static double blur_of(int level)
{
    return level == NO_BLUR ? 0 : exp2(level / (double) BLURS);
}

static void shape_box(const struct ba_shape *s, float box[4])
{
    box[0] = s->box.x0;
    box[1] = s->box.y0;
    box[2] = s->box.x1;
    box[3] = s->box.y1;
}

static bool make_key(struct key *k, const struct ba_item *it, const struct ba_filter *f, bool border)
{
    float box[4];
    double sx, sy;
    shape_box(it->shape, box);
    if (!ba_stamp_fits(it->fill, box, MOST_BEND, &sx, &sy))
        return false;
    bool soft = border || !(f->flags & MASK_BORDER);
    double bx = soft ? sigma(f->blur_x, f->be) : 0, by = soft ? sigma(f->blur_y, f->be) : 0;
    double fine = fmin(1, SOFT_TEXELS / fmax(fmin(bx, by), 1e-3));
    *k = (struct key) {
        .shape = it->shape->id,
        .stroke = border && it->stroke ? it->stroke->id : 0,
        .size = ceil(log2(FINER * fmax(sx, sy) * fine) * SIZES),
        .blur_x = blur_level(bx / sx),
        .blur_y = blur_level(by / sy),
    };
    double scale = exp2(k->size / (double) SIZES), grow_x = 3 * bx / sx, grow_y = 3 * by / sy;
    if (k->stroke) {
        grow_x += it->stroke->bx / it->stroke->sx;
        grow_y += it->stroke->by / it->stroke->sy;
    }
    return ((box[2] - box[0] + 2 * grow_x) * scale + 6) *
           ((box[3] - box[1] + 2 * grow_y) * scale + 6) < MOST_TEXELS;
}

static struct ba_letter *find_letter(struct ba_desk *desk, const struct ba_item *it,
                                     const struct ba_filter *f, bool border)
{
    ASS_Renderer *r = desk->r;
    struct key k;
    if (!make_key(&k, it, f, border))
        return NULL;
    bool fresh;
    struct ba_letter *l = ba_map_get(&r->letters, &k, sizeof(k), r->frame, &fresh);
    if (!fresh)
        return l;
    l->scale = exp2(k.size / (double) SIZES);
    double x = blur_of(k.blur_x) * l->scale, y = blur_of(k.blur_y) * l->scale;
    l->soft = ba_soft(x * x, y * y, 0);
    l->stroke = k.stroke ? it->stroke : NULL;
    double detail = l->scale / (1 + 0.5 * fmin(x, y));
    if (l->stroke) {
        for (int i = 0; i < 2; i++) {
            if (!l->stroke->ready || l->stroke->o[i].n_pts)
                l->lod[i] = ba_find_lod(desk, l->stroke->id, i, &l->stroke->o[i],
                                        detail / fmin(l->stroke->sx, l->stroke->sy));
        }
    } else {
        l->lod[0] = ba_find_lod(desk, it->shape->id, 0, &it->shape->o, detail);
    }
    ba_map_publish(&r->letters, l);
    struct ba_letter **job = ba_push(&desk->letter_jobs);
    if (job)
        *job = l;
    return l;
}

bool ba_letters_fit(const struct ba_item *items, const struct ba_draw *w)
{
    struct key k;
    if (w->n > BA_MOST_CASTS || (w->filter.flags & MASK_BOX))
        return false;
    for (int i = 0; i < w->n; i++) {
        if (!make_key(&k, &items[i], &w->filter, false) ||
            ((w->filter.flags & MASK_BORDER) && !make_key(&k, &items[i], &w->filter, true)))
            return false;
    }
    return true;
}

void ba_find_letters(struct ba_desk *desk, struct ba_item *items, const struct ba_draw *w)
{
    for (int i = 0; i < w->n; i++) {
        items[i].letter[0] = find_letter(desk, &items[i], &w->filter, false);
        if (w->filter.flags & MASK_BORDER)
            items[i].letter[1] = find_letter(desk, &items[i], &w->filter, true);
    }
}

void ba_letter_job(void *ctx, int i, int worker)
{
    ASS_Renderer *r = ctx;
    struct ba_letter *l = r->letter_jobs.v[i];
    struct ba_scratch *s = &r->scratch[worker];
    const struct ba_rect all = {-(1 << 20), -(1 << 20), 1 << 20, 1 << 20};
    double sx = l->scale, sy = l->scale;
    if (l->stroke) {
        sx /= l->stroke->sx;
        sy /= l->stroke->sy;
    }
    struct ba_bitmap side[2] = {0};
    for (int k = 0; k < 2; k++) {
        double m[3][3] = {{sx, 0, 0}, {0, sy, 0}, {0, 0, 1}};
        s->path.n = s->path.n_ends = 0;
        if (l->lod[k] && l->lod[k]->ready && ba_path_add(&s->path, &l->lod[k]->path, m))
            ba_raster_soft(s, &side[k], all, &l->soft);
    }
    ba_bitmap_join(&side[0], &side[1]);
    ba_bitmap_free(&side[1]);
    ba_bitmap_blur(s, &side[0], &l->soft);
    ba_stamp_pack(&l->stamp, &side[0], l->scale);
    ba_bitmap_free(&side[0]);
}

bool ba_cast_letters(struct ba_bitmap *out, const struct ba_draw *d, bool border)
{
    struct ba_cast casts[BA_MOST_CASTS];
    int n = 0;
    for (int i = 0; i < d->n; i++) {
        const struct ba_item *it = &d->items[i];
        const struct ba_letter *l = it->letter[border];
        if (!l || !l->stamp.px)
            continue;
        double at[3][3];
        for (int j = 0; j < 3; j++) {
            at[0][j] = it->fill[0][j] - it->fill[2][j] * d->x;
            at[1][j] = it->fill[1][j] - it->fill[2][j] * d->y;
            at[2][j] = it->fill[2][j];
        }
        n += ba_stamp_place(&casts[n], &l->stamp, at);
    }
    return !n || ba_stamp_draw(out, casts, n, d->crop);
}

void ba_letter_drop(void *v)
{
    ba_stamp_free(&((struct ba_letter *) v)->stamp);
}

size_t ba_letter_size(const void *v)
{
    const struct ba_letter *l = v;
    return sizeof(*l) + 2 * (size_t) l->stamp.w * l->stamp.h;
}
