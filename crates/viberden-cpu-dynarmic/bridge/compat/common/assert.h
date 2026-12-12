// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdio>
#include <cstdlib>

namespace ViberdenCompat {
[[noreturn]] inline void AssertFail(const char* expr, const char* file, int line) noexcept {
    std::fprintf(stderr, "viberden_dynarmic_base ASSERT failed: %s (%s:%d)\n", expr, file, line);
    std::abort();
}
}  // namespace ViberdenCompat

#ifdef MCL_IGNORE_ASSERTS
#define ASSERT(...) ((void)0)
#define ASSERT_MSG(cond, ...) ((void)0)
#define DEBUG_ASSERT(...) ((void)0)
#define DEBUG_ASSERT_MSG(cond, ...) ((void)0)
#else
#define ASSERT(cond)                                                     \
    do {                                                                 \
        if (!(cond)) [[unlikely]] {                                      \
            ::ViberdenCompat::AssertFail(#cond, __FILE__, __LINE__);     \
        }                                                                \
    } while (false)

#define ASSERT_MSG(cond, ...)                                            \
    do {                                                                 \
        if (!(cond)) [[unlikely]] {                                      \
            ::ViberdenCompat::AssertFail(#cond, __FILE__, __LINE__);     \
        }                                                                \
    } while (false)

#ifndef NDEBUG
#define DEBUG_ASSERT(cond) ASSERT(cond)
#define DEBUG_ASSERT_MSG(cond, ...) ASSERT_MSG(cond, __VA_ARGS__)
#else
#define DEBUG_ASSERT(...) ((void)0)
#define DEBUG_ASSERT_MSG(cond, ...) ((void)0)
#endif
#endif

#define UNREACHABLE() ::ViberdenCompat::AssertFail("UNREACHABLE", __FILE__, __LINE__)
#define UNREACHABLE_MSG(...) ::ViberdenCompat::AssertFail("UNREACHABLE", __FILE__, __LINE__)
