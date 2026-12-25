// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/interface/exclusive_monitor.h"

#include <algorithm>

#include "common/assert.h"

namespace Dynarmic {

ExclusiveMonitor::ExclusiveMonitor(std::size_t processor_count)
        : reservations(processor_count) {}

size_t ExclusiveMonitor::GetProcessorCount() const {
    return reservations.size();
}

void ExclusiveMonitor::Lock(VAddr address) {
    locks[LockOf(address)].lock.Lock();
}

void ExclusiveMonitor::Unlock(VAddr address) {
    locks[LockOf(address)].lock.Unlock();
}

bool ExclusiveMonitor::CheckAndClear(std::size_t processor_id, VAddr address) {
    const VAddr masked_address = address & RESERVATION_GRANULE_MASK;
    Lock(masked_address);
    if (ReservedAddress(processor_id).load(std::memory_order_relaxed) != masked_address) {
        Unlock(masked_address);
        return false;
    }
    for (size_t other = 0; other < reservations.size(); other++) {
        const std::atomic_ref<VAddr> reserved = ReservedAddress(other);
        if (reserved.load(std::memory_order_relaxed) == masked_address)
            reserved.store(INVALID_EXCLUSIVE_ADDRESS, std::memory_order_relaxed);
    }
    return true;
}

void ExclusiveMonitor::Clear() {
    WithoutAccesses([this] {
        for (size_t processor_id = 0; processor_id < reservations.size(); processor_id++) {
            ReservedAddress(processor_id).store(INVALID_EXCLUSIVE_ADDRESS, std::memory_order_relaxed);
        }
    });
}

void ExclusiveMonitor::ClearProcessor(size_t processor_id) {
    WithoutAccesses([this, processor_id] {
        ReservedAddress(processor_id).store(INVALID_EXCLUSIVE_ADDRESS, std::memory_order_relaxed);
    });
}

}  // namespace Dynarmic
