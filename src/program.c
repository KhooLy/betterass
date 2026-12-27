#include <stdlib.h>
#include <string.h>

#include "num.h"
#include "program.h"

#define MAX_ARGS 7

struct arg {
    const char *start, *end;
};

struct compiler {
    struct ba_program *prog;
    uint32_t cap_ops, cap_anims, cap_spans, cap_cps;
    bool oom;
};

enum argkind {
    ARG_NUM, ARG_SIZE, ARG_INT, ARG_COLOR, ARG_ALPHA, ARG_STR,
    ARG_POINT, ARG_MOVE, ARG_FADE, ARG_CLIP, ARG_ANIM,
};

static const struct tag {
    char name[6];
    uint8_t code, kind, sel;
} tags[] = {
    {"xbord", OP_XBORD, ARG_NUM},
    {"ybord", OP_YBORD, ARG_NUM},
    {"xshad", OP_XSHAD, ARG_NUM},
    {"yshad", OP_YSHAD, ARG_NUM},
    {"fax", OP_FAX, ARG_NUM},
    {"fay", OP_FAY, ARG_NUM},
    {"iclip", OP_CLIP, ARG_CLIP, 1},
    {"blur", OP_BLUR, ARG_NUM},
    {"fscx", OP_FSCX, ARG_NUM},
    {"fscy", OP_FSCY, ARG_NUM},
    {"fsc", OP_FSC, ARG_NUM},
    {"fsp", OP_FSP, ARG_NUM},
    {"fs", OP_FS, ARG_SIZE},
    {"bord", OP_BORD, ARG_NUM},
    {"move", OP_MOVE, ARG_MOVE},
    {"frx", OP_FRX, ARG_NUM},
    {"fry", OP_FRY, ARG_NUM},
    {"frz", OP_FRZ, ARG_NUM},
    {"fr", OP_FRZ, ARG_NUM},
    {"fn", OP_FN, ARG_STR},
    {"alpha", OP_ALPHA_ALL, ARG_ALPHA},
    {"an", OP_ALIGN, ARG_INT, 1},
    {"a", OP_ALIGN, ARG_INT, 0},
    {"pos", OP_POS, ARG_POINT},
    {"fade", OP_FADE, ARG_FADE},
    {"fad", OP_FADE, ARG_FADE},
    {"org", OP_ORG, ARG_POINT},
    {"t", OP_ANIM, ARG_ANIM},
    {"clip", OP_CLIP, ARG_CLIP, 0},
    {"c", OP_COLOR, ARG_COLOR, 0},
    {"1c", OP_COLOR, ARG_COLOR, 0},
    {"2c", OP_COLOR, ARG_COLOR, 1},
    {"3c", OP_COLOR, ARG_COLOR, 2},
    {"4c", OP_COLOR, ARG_COLOR, 3},
    {"1a", OP_ALPHA, ARG_ALPHA, 0},
    {"2a", OP_ALPHA, ARG_ALPHA, 1},
    {"3a", OP_ALPHA, ARG_ALPHA, 2},
    {"4a", OP_ALPHA, ARG_ALPHA, 3},
    {"r", OP_RESET, ARG_STR},
    {"be", OP_BE, ARG_NUM},
    {"b", OP_B, ARG_INT},
    {"i", OP_I, ARG_INT},
    {"kt", OP_KT, ARG_NUM},
    {"kf", OP_KF, ARG_NUM},
    {"K", OP_KF, ARG_NUM},
    {"ko", OP_KO, ARG_NUM},
    {"k", OP_K, ARG_NUM},
    {"shad", OP_SHAD, ARG_NUM},
    {"s", OP_S, ARG_INT},
    {"u", OP_U, ARG_INT},
    {"pbo", OP_PBO, ARG_NUM},
    {"p", OP_P, ARG_INT},
    {"q", OP_Q, ARG_INT},
    {"fe", OP_FE, ARG_INT},
};

static bool grow(struct compiler *c, void *arr, uint32_t *cap, uint32_t need,
                 size_t size)
{
    if (need <= *cap)
        return true;
    uint32_t want = *cap ? *cap * 2 : 16;
    if (want < need)
        want = need;
    void **slot = arr;
    void *grown = realloc(*slot, want * size);
    if (!grown) {
        c->oom = true;
        return false;
    }
    *slot = grown;
    *cap = want;
    return true;
}

static struct ba_op *emit(struct compiler *c, int code, int32_t anim)
{
    struct ba_program *prog = c->prog;
    if (!grow(c, &prog->ops, &c->cap_ops, prog->n_ops + 1, sizeof(*prog->ops)))
        return NULL;
    struct ba_op *op = &prog->ops[prog->n_ops++];
    *op = (struct ba_op) {.code = code, .anim = anim};
    return op;
}

static int32_t add_anim(struct compiler *c, struct ba_anim anim)
{
    struct ba_program *prog = c->prog;
    if (!grow(c, &prog->anims, &c->cap_anims, prog->n_anims + 1,
              sizeof(*prog->anims)))
        return -1;
    prog->anims[prog->n_anims] = anim;
    return prog->n_anims++;
}

static void push_arg(struct arg *args, int *n, const char *start, const char *end)
{
    if (*n > MAX_ARGS)
        return;
    while (end > start && (end[-1] == ' ' || end[-1] == '\t'))
        end--;
    if (end > start)
        args[(*n)++] = (struct arg) {start, end};
}

static double arg_num(struct arg a)
{
    return ba_strtod(a.start, NULL);
}

static int32_t arg_int(struct arg a)
{
    return ba_strtoi32(a.start, 10);
}

static int32_t arg_hex(struct arg a)
{
    const char *s = a.start;
    while (*s == '&' || *s == 'H')
        s++;
    return ba_strtoi32(s, 16);
}

static uint32_t bswap(uint32_t v)
{
    return v >> 24 | (v >> 8 & 0xff00) | (v & 0xff00) << 8 | v << 24;
}

static struct ba_str slice(struct compiler *c, const char *start, const char *end)
{
    return (struct ba_str) {start - c->prog->text, end - start};
}

static const struct tag *match_tag(const char **p)
{
    for (size_t i = 0; i < sizeof(tags) / sizeof(tags[0]); i++) {
        const char *s = *p, *t = tags[i].name;
        while (*t && *s == *t)
            s++, t++;
        if (!*t) {
            *p = s;
            return &tags[i];
        }
    }
    return NULL;
}

static const char *split_args(const char *q, const char *end, struct arg *args,
                              int *n, bool *has_tags)
{
    for (;;) {
        if (q != end)
            q = ba_skip_ws(q);
        const char *r = q;
        while (r != end && *r != ',' && *r != '\\' && *r != ')')
            r++;
        if (r != end && *r == ',') {
            push_arg(args, n, q, r);
            q = r + 1;
            continue;
        }
        if (r != end && *r == '\\') {
            *has_tags = true;
            const char *paren = memchr(r, ')', end - r);
            r = paren ? paren : end;
        }
        push_arg(args, n, q, r);
        return r != end ? r + 1 : r;
    }
}

static void compile_simple(struct compiler *c, const struct tag *tag,
                           const struct arg *args, int n, int32_t anim)
{
    bool ok = true;
    switch (tag->kind) {
    case ARG_POINT: ok = n == 2; break;
    case ARG_MOVE:  ok = n == 4 || n == 6; break;
    case ARG_FADE:  ok = n == 2 || n == 7; break;
    case ARG_CLIP:  ok = n == 1 || n == 2 || n == 4; break;
    }
    if (!ok)
        return;

    struct ba_op *op = emit(c, tag->code, anim);
    if (!op)
        return;
    op->sel = tag->sel;
    op->has_arg = n > 0;

    switch (tag->kind) {
    case ARG_SIZE:
        op->sel = *args->start == '+' || *args->start == '-';
        op->d = arg_num(args[0]);
        break;
    case ARG_NUM:
        op->d = arg_num(args[0]);
        break;
    case ARG_INT:
        op->i = arg_int(args[0]);
        break;
    case ARG_COLOR:
        op->color = bswap(arg_hex(args[0]));
        break;
    case ARG_ALPHA:
        op->i = arg_hex(args[0]);
        break;
    case ARG_STR: {
        const char *s = args->start;
        if (tag->code == OP_FN && n) {
            op->has_arg = strncmp(s, "0", args->end - s) != 0;
            s = ba_skip_ws(s);
        }
        if (op->has_arg)
            op->str = slice(c, s, args->end);
        break;
    }
    case ARG_POINT:
        op->pt[0] = arg_num(args[0]);
        op->pt[1] = arg_num(args[1]);
        break;
    case ARG_MOVE:
        op->move.x1 = arg_num(args[0]);
        op->move.y1 = arg_num(args[1]);
        op->move.x2 = arg_num(args[2]);
        op->move.y2 = arg_num(args[3]);
        if (n == 6) {
            int32_t t1 = arg_int(args[4]), t2 = arg_int(args[5]);
            op->t1 = t1 < t2 ? t1 : t2;
            op->t2 = t1 < t2 ? t2 : t1;
        }
        c->prog->time_varying = true;
        break;
    case ARG_FADE:
        op->fade.simple = n == 2;
        if (n == 2) {
            op->fade.a[0] = op->fade.a[2] = 0xff;
            op->fade.t[0] = op->fade.t[3] = -1;
            op->fade.t[1] = arg_int(args[0]);
            op->fade.t[2] = arg_int(args[1]);
        } else {
            for (int i = 0; i < 3; i++)
                op->fade.a[i] = arg_int(args[i]);
            for (int i = 0; i < 4; i++)
                op->fade.t[i] = arg_int(args[3 + i]);
            op->fade.simple = op->fade.t[0] == -1 && op->fade.t[3] == -1;
        }
        c->prog->time_varying = true;
        break;
    case ARG_CLIP:
        if (n == 4) {
            for (int i = 0; i < 4; i++)
                op->rect[i] = arg_int(args[i]);
            break;
        }
        op->code = OP_VCLIP;
        op->vclip.scale = n == 2 ? arg_int(args[0]) : 1;
        if (op->vclip.scale < 1)
            op->vclip.scale = 1;
        op->vclip.text = slice(c, args[n - 1].start, args[n - 1].end);
        break;
    }
}

static int32_t compile_anim(struct compiler *c, const struct arg *args, int n)
{
    struct ba_anim anim = {.accel = 1};
    if (n == 4) {
        anim.t1 = arg_int(args[0]);
        anim.t2 = arg_int(args[1]);
        anim.accel = arg_num(args[2]);
    } else if (n == 3) {
        anim.t1 = ba_dtoi32(arg_num(args[0]));
        anim.t2 = ba_dtoi32(arg_num(args[1]));
    } else if (n == 2) {
        anim.accel = arg_num(args[0]);
    }
    c->prog->time_varying = true;
    emit(c, OP_ANIM, -1);
    return add_anim(c, anim);
}

static void compile_tags(struct compiler *c, const char *p, const char *end,
                         int32_t anim, bool nested)
{
    for (const char *q; p < end && !c->oom; p = q) {
        p = memchr(p, '\\', end - p);
        if (!p)
            return;
        p++;
        if (p != end)
            p = ba_skip_ws(p);

        q = p;
        while (q != end && *q != '(' && *q != '\\')
            q++;
        if (q == p)
            continue;

        const char *name_end = q;
        struct arg args[MAX_ARGS + 1];
        for (int i = 0; i <= MAX_ARGS; i++)
            args[i].start = args[i].end = "";
        int n = 0;
        bool has_tags = false;
        if (q != end && *q == '(')
            q = split_args(q + 1, end, args, &n, &has_tags);

        const struct tag *tag = match_tag(&p);
        if (!tag)
            continue;
        if (tag->kind < ARG_POINT)
            push_arg(args, &n, p, name_end);
        if (tag->kind != ARG_ANIM) {
            compile_simple(c, tag, args, n, anim);
            continue;
        }

        int32_t inner = compile_anim(c, args, n);
        if (nested)
            anim = inner;
        if (n < 1 || n > 4 || !has_tags)
            continue;
        if (args[n - 1].end < end) {
            compile_tags(c, args[n - 1].start, args[n - 1].end, inner, true);
        } else {
            anim = inner;
            nested = true;
            q = args[n - 1].start;
        }
    }
}

static uint32_t next_utf8(const char **str)
{
    const uint8_t *s = (const uint8_t *) *str;
    uint32_t c = *s++;
    int len = c < 0x80 ? 0 : c < 0xc0 ? -1 : c < 0xe0 ? 1 : c < 0xf0 ? 2 :
              c < 0xf8 ? 3 : c < 0xfc ? 4 : -1;
    if (len <= 0) {
        *str += 1;
        return c;
    }
    uint32_t v = c & (0x3f >> len);
    for (int i = 0; i < len; i++, s++) {
        if ((*s & 0xc0) != 0x80) {
            *str += 1;
            return c;
        }
        v = v << 6 | (*s & 0x3f);
    }
    if ((*s & 0xc0) == 0x80) {
        *str += 1;
        return c;
    }
    *str = (const char *) s;
    return v;
}

static uint32_t next_char(const char **str)
{
    const char *p = *str;
    if (*p == '\t') {
        *str += 1;
        return ' ';
    }
    if (*p == '\\') {
        uint32_t esc = 0;
        switch (p[1]) {
        case 'N': esc = '\n'; break;
        case 'n': esc = BA_SOFT_BREAK; break;
        case 'h': esc = 0xa0; break;
        case '{': esc = '{'; break;
        case '}': esc = '}'; break;
        }
        if (esc) {
            *str += 2;
            return esc;
        }
    }
    return next_utf8(str);
}

static bool starts_hard_tag(const char *p)
{
    static const char *const names[] = {"pos", "move", "clip", "iclip", "org", "p"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (!strncmp(p, names[i], strlen(names[i])))
            return true;
    }
    return false;
}

static bool has_hard_overrides(const char *s)
{
    while (*s) {
        if (s[0] == '\\' && s[1]) {
            s += 2;
        } else if (*s++ == '{') {
            for (; *s && *s != '}'; s++) {
                if (*s == '\\' && starts_hard_tag(s + 1))
                    return true;
            }
        }
    }
    return false;
}

static int drawing_mode(const struct ba_program *prog, uint32_t from, int mode)
{
    for (uint32_t i = from; i < prog->n_ops; i++) {
        if (prog->ops[i].code == OP_P)
            mode = prog->ops[i].i > 0;
    }
    return mode;
}

static bool compile_text(struct compiler *c)
{
    struct ba_program *prog = c->prog;
    const char *p = prog->text;
    const char *last_brace = strrchr(p, '}');
    int drawing = 0;

    while (*p && !c->oom) {
        struct ba_span span = {.op = prog->n_ops, .cp = prog->n_cps};
        while (*p == '{' && last_brace && p < last_brace) {
            uint32_t from = prog->n_ops;
            const char *close = strchr(p, '}');
            compile_tags(c, p, close, -1, false);
            drawing = drawing_mode(prog, from, drawing);
            p = close + 1;
        }
        span.n_ops = prog->n_ops - span.op;

        bool ended = false;
        if (*p && drawing) {
            const char *q = p + 1;
            while (*q && *q != '{')
                q++;
            span.drawing = slice(c, p, q);
            p = q;
        } else {
            while (*p && !(*p == '{' && last_brace && p < last_brace)) {
                uint32_t cp = next_char(&p);
                if (!cp) {
                    ended = true;
                    break;
                }
                if (!grow(c, &prog->cps, &c->cap_cps, prog->n_cps + 1,
                          sizeof(*prog->cps)))
                    return false;
                prog->cps[prog->n_cps++] = cp;
            }
            span.n_cps = prog->n_cps - span.cp;
        }

        if (!grow(c, &prog->spans, &c->cap_spans, prog->n_spans + 1,
                  sizeof(*prog->spans)))
            return false;
        prog->spans[prog->n_spans++] = span;
        if (ended)
            break;
    }
    return !c->oom;
}

static void fit(void *arr, uint32_t n, size_t size)
{
    void **slot = arr, *less = n ? realloc(*slot, n * size) : NULL;
    if (less)
        *slot = less;
}

struct ba_program *ba_compile(const char *text)
{
    struct ba_program *prog = calloc(1, sizeof(*prog));
    if (!prog)
        return NULL;
    struct compiler c = {.prog = prog};
    prog->text = text;
    if (!compile_text(&c)) {
        ba_program_free(prog);
        return NULL;
    }
    prog->hard_overrides = has_hard_overrides(prog->text);
    fit(&prog->ops, prog->n_ops, sizeof(*prog->ops));
    fit(&prog->anims, prog->n_anims, sizeof(*prog->anims));
    fit(&prog->spans, prog->n_spans, sizeof(*prog->spans));
    fit(&prog->cps, prog->n_cps, sizeof(*prog->cps));
    return prog;
}

void ba_program_free(struct ba_program *prog)
{
    if (!prog)
        return;
    free(prog->ops);
    free(prog->anims);
    free(prog->spans);
    free(prog->cps);
    free(prog);
}
