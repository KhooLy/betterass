#pragma once

#include <stdbool.h>
#include <stdint.h>

double ba_strtod(const char *s, const char **end);
int32_t ba_strtoi32(const char *s, int base);
int32_t ba_dtoi32(double v);

static inline const char *ba_skip_ws(const char *s)
{
    while (*s == ' ' || *s == '\t')
        s++;
    return s;
}
