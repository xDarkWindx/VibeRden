// SPDX-License-Identifier: GPL-3.0-or-later

// EDEN_JIT_CHEAP_BARRIERS / FRITCHII_JIT_CHEAP_BARRIERS (boot, default 1): cheaper ordered loads
// and memory barriers on x86-64 hosts, ported from zortos293/Lichii #1327 / Frizti/Fritchii.
//   0 = exact: ordered loads are a locked xadd, every DMB is an mfence (original behavior).
//   1 = default: plain loads for LDAR/LDAPR/LDAXR (and A32 LDA/LDAEX) up to 64 bits, and
//       DMB *LD / DMB *ST emit nothing.
//   2 = only the plain ordered loads.
//   3 = only the DMB *LD / DMB *ST change.
// x86-64 keeps loads in order with later loads and stores, and stores in order with later stores
// (TSO), so an acquire load is a plain load and a load-only or store-only barrier has nothing to
// add. Ordered stores stay xchg (a full barrier), so STLR then LDAR stays ordered; a full DMB and
// every DSB keep their mfence; 128-bit ordered loads keep lock cmpxchg16b.

#pragma once

#include <cstdlib>

#include "common/logging.h"

namespace Dynarmic::Fritchii {

/// Plain x86-64 TSO ordered loads and load/store DMB elision (no hidden env vars).
inline int CheapBarriersMode() {
    return 1;
}

/// Ordered and exclusive loads of up to 64 bits are a plain mov (modes 1 and 2).
inline bool PlainOrderedLoads() {
    const int mode = CheapBarriersMode();
    return mode == 1 || mode == 2;
}

/// DMB with CRm<1:0> = 01 (loads) or 10 (stores) emits nothing (modes 1 and 3).
inline bool SkipLoadStoreDmb() {
    const int mode = CheapBarriersMode();
    return mode == 1 || mode == 3;
}

}  // namespace Dynarmic::Fritchii
