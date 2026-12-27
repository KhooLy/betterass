#include <stddef.h>

#include "sysfont.h"

struct ba_sysfont *ba_sysfont_open(int provider)
{
    (void) provider;
    return NULL;
}

void ba_sysfont_close(struct ba_sysfont *s)
{
    (void) s;
}

const char *ba_sysfont_alias(const char *family)
{
    (void) family;
    return NULL;
}

void ba_sysfont_find(struct ba_sysfont *s, const char *name, ba_found found, void *ctx)
{
    (void) s, (void) name, (void) found, (void) ctx;
}

void ba_sysfont_fallback(struct ba_sysfont *s, const char *family, uint32_t cp,
                         unsigned bold, bool italic, ba_found found, void *ctx)
{
    (void) s, (void) family, (void) cp, (void) bold, (void) italic, (void) found, (void) ctx;
}
