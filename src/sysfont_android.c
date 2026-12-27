#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>

#include "sysfont.h"

typedef struct AFontMatcher AFontMatcher;
typedef struct AFont AFont;

struct ba_sysfont {
    AFontMatcher *(*create)(void);
    void (*destroy)(AFontMatcher *);
    void (*set_style)(AFontMatcher *, uint16_t, bool);
    AFont *(*match)(const AFontMatcher *, const char *, const uint16_t *, uint32_t, uint32_t *);
    const char *(*path)(const AFont *);
    size_t (*index)(const AFont *);
    void (*close)(AFont *);
};

struct ba_sysfont *ba_sysfont_open(int provider)
{
    if (provider != ASS_FONTPROVIDER_AUTODETECT && provider != ASS_FONTPROVIDER_ANDROID)
        return NULL;
    struct ba_sysfont *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->create = dlsym(RTLD_DEFAULT, "AFontMatcher_create");
    s->destroy = dlsym(RTLD_DEFAULT, "AFontMatcher_destroy");
    s->set_style = dlsym(RTLD_DEFAULT, "AFontMatcher_setStyle");
    s->match = dlsym(RTLD_DEFAULT, "AFontMatcher_match");
    s->path = dlsym(RTLD_DEFAULT, "AFont_getFontFilePath");
    s->index = dlsym(RTLD_DEFAULT, "AFont_getCollectionIndex");
    s->close = dlsym(RTLD_DEFAULT, "AFont_close");
    if (s->create && s->destroy && s->set_style && s->match && s->path && s->index && s->close)
        return s;
    free(s);
    return NULL;
}

void ba_sysfont_close(struct ba_sysfont *s)
{
    free(s);
}

const char *ba_sysfont_alias(const char *family)
{
    (void) family;
    return NULL;
}

void ba_sysfont_fallback(struct ba_sysfont *s, const char *family, uint32_t cp,
                         unsigned bold, bool italic, ba_found found, void *ctx)
{
    uint16_t text[2] = {cp};
    if (cp >= 0x10000) {
        text[0] = 0xd800 + ((cp - 0x10000) >> 10);
        text[1] = 0xdc00 + (cp & 0x3ff);
    }
    AFontMatcher *m = s->create();
    if (!m)
        return;
    s->set_style(m, bold < 1 ? 1 : bold > 1000 ? 1000 : bold, italic);
    AFont *font = s->match(m, family, text, cp >= 0x10000 ? 2 : 1, NULL);
    s->destroy(m);
    if (!font)
        return;
    if (s->path(font))
        found(ctx, s->path(font), s->index(font), NULL);
    s->close(font);
}

void ba_sysfont_find(struct ba_sysfont *s, const char *name, ba_found found, void *ctx)
{
    for (int i = 0; i < 4; i++)
        ba_sysfont_fallback(s, name, 'a', i & 1 ? 700 : 400, i & 2, found, ctx);
}
