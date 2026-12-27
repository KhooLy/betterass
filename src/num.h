#pragma once

#include <stdbool.h>
#include <stdint.h>

double hy_strtod(const char *s, const char **end);
int32_t hy_strtoi32(const char *s, int base);
int32_t hy_dtoi32(double v);

static inline const char *hy_skip_ws(const char *s)
{
    while (*s == ' ' || *s == '\t')
        s++;
    return s;
}
