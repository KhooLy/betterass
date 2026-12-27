#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "ass/ass.h"

struct ba_sysfont;

typedef void (*ba_found)(void *ctx, const char *path, int index, const char *psname);

struct ba_sysfont *ba_sysfont_open(int provider);
void ba_sysfont_close(struct ba_sysfont *s);
const char *ba_sysfont_alias(const char *family);
void ba_sysfont_find(struct ba_sysfont *s, const char *name, ba_found found, void *ctx);
void ba_sysfont_fallback(struct ba_sysfont *s, const char *family, uint32_t cp,
                         unsigned bold, bool italic, ba_found found, void *ctx);
