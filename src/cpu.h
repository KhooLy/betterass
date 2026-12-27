#pragma once

#include <stdint.h>

#define INLINE static inline __attribute__((always_inline))

#if (defined(__x86_64__) || defined(__i386__)) && !defined(BA_NO_AVX2)
#define LANES 8
#define KERNEL(isa, type, name, params, args)                                       \
    INLINE type name##_body params;                                                 \
    __attribute__((target(isa))) static type name##_avx2 params                     \
    {                                                                               \
        return name##_body args;                                                    \
    }                                                                               \
    static __attribute__((noinline)) type name##_base params                        \
    {                                                                               \
        return name##_body args;                                                    \
    }                                                                               \
    static type name params                                                         \
    {                                                                               \
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ?    \
               name##_avx2 args : name##_base args;                                 \
    }                                                                               \
    INLINE type name##_body params
#else
#define LANES 4
#define KERNEL(isa, type, name, params, args) static type name params
#endif

#define PICK(mask, a, b) \
    ((floats) (((ints) (a) & (ints) (mask)) | ((ints) (b) & ~(ints) (mask))))

typedef float floats __attribute__((vector_size(4 * LANES)));
typedef int32_t ints __attribute__((vector_size(4 * LANES)));
