// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <boost/container/static_vector.hpp>

#include <dynarmic/common/spin_lock.h>

namespace Dynarmic {

using VAddr = std::uint64_t;
using Vector = std::array<std::uint64_t, 2>;

class ExclusiveMonitor {
public:
    /// @param processor_count Maximum number of processors using this global
    ///                        exclusive monitor. Each processor must have a
    ///                        unique id.
    explicit ExclusiveMonitor(size_t processor_count);

    size_t GetProcessorCount() const;

    /// Marks a region containing [address, address+size) to be exclusive to
    /// processor processor_id.
    template<typename T, typename Function>
    T ReadAndMark(size_t processor_id, VAddr address, Function op) {
        static_assert(std::is_trivially_copyable_v<T>);
        const VAddr masked_address = address & RESERVATION_GRANULE_MASK;

#ifdef ARCHITECTURE_arm64
        ReservedAddress(processor_id).store(masked_address, std::memory_order_release);
        const T value = op();
        std::memcpy(reservations[processor_id].value.data(), &value, sizeof(T));
#else
        Lock(masked_address);
        ReservedAddress(processor_id).store(masked_address, std::memory_order_relaxed);
        const T value = op();
        std::memcpy(reservations[processor_id].value.data(), &value, sizeof(T));
        Unlock(masked_address);
#endif
        return value;
    }

    /// Checks to see if processor processor_id has exclusive access to the
    /// specified region. If it does, executes the operation then clears
    /// the exclusive state for processors if their exclusive region(s)
    /// contain [address, address+size).
    template<typename T, typename Function>
        requires std::is_trivially_copyable_v<T>
    bool DoExclusiveOperation(size_t processor_id, VAddr address, Function op) {
        if (!CheckAndClear(processor_id, address)) {
            return false;
        }

        T saved_value;
        std::memcpy(&saved_value, reservations[processor_id].value.data(), sizeof(T));
        const bool result = op(saved_value);

#ifndef ARCHITECTURE_arm64
        Unlock(address & RESERVATION_GRANULE_MASK);
#endif
        return result;
    }

    /// Unmark everything. Waits for the exclusive accesses that run, as one that has read memory
    /// may have its mark still on the way there, and would be marked again.
    void Clear();
    /// Unmark processor id. Waits like Clear.
    void ClearProcessor(size_t processor_id);

private:
    bool CheckAndClear(size_t processor_id, VAddr address);

    void Lock(VAddr address);
    void Unlock(VAddr address);

    /// The address that a processor has marked. Others look at it, and clear it, under other locks.
    std::atomic_ref<VAddr> ReservedAddress(size_t processor_id) {
        return std::atomic_ref<VAddr>{reservations[processor_id].address};
    }

    /// Runs op while no exclusive access does.
    template<typename Function>
    void WithoutAccesses(Function op) {
        // Whoever holds one lock never asks for another, so any order will do.
        for (AddressLock& taken : locks) {
            taken.lock.Lock();
        }
        op();
        for (AddressLock& taken : locks) {
            taken.lock.Unlock();
        }
    }

    friend volatile int* GetExclusiveMonitorLockPointer(ExclusiveMonitor*);
    friend size_t GetExclusiveMonitorProcessorCount(ExclusiveMonitor*);
    friend VAddr* GetExclusiveMonitorAddressPointer(ExclusiveMonitor*, size_t index);
    friend Vector* GetExclusiveMonitorValuePointer(ExclusiveMonitor*, size_t index);

    static constexpr VAddr RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFFFull;
    static constexpr VAddr INVALID_EXCLUSIVE_ADDRESS = 0xDEAD'DEAD'DEAD'DEADull;
    static constexpr size_t MAX_NUM_CPU_CORES = 256; // Sync with VibeRden C ABI v1 MAX_PROCESSOR_COUNT
    /// A processor's reservation. Every exclusive load and store on that processor writes it, so
    /// each has its own cache line: packed together, cores shared cache lines, which guest atomics
    /// on any two cores bounced between them.
    struct alignas(64) Reservation {
        VAddr address = INVALID_EXCLUSIVE_ADDRESS;
        Vector value{};
    };
    boost::container::static_vector<Reservation, MAX_NUM_CPU_CORES> reservations;

public:
    /// Exclusives on one address take turns; those on others need not wait for them. An access may
    /// fault with the lock taken, and then holds it for as long as the owner of the page needs.
    ///
    /// A store clears the reservations of the others on its address, and reads all of them for
    /// that. One that another core changes meanwhile, under another lock, is not on that address. It
    /// may be cleared all the same, which the architecture allows at any time.
    struct alignas(64) AddressLock {
        SpinLock lock;
    };
    static constexpr size_t ADDRESS_LOCKS = 64;
    /// Neighbours of 16 bytes, the largest exclusive access, have different locks.
    static constexpr size_t LockOf(VAddr address) {
        return static_cast<size_t>(address >> 4) % ADDRESS_LOCKS;
    }

private:
    std::array<AddressLock, ADDRESS_LOCKS> locks;
};

}  // namespace Dynarmic
