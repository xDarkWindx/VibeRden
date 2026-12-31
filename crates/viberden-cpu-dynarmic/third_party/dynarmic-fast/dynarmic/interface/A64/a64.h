// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic {
namespace A64 {

class Jit final {
public:
    explicit Jit(UserConfig conf);
    ~Jit();

    /**
     * Runs the emulated CPU.
     * Cannot be recursively called.
     */
    HaltReason Run();

    /**
     * Step the emulated CPU for one instruction.
     * Cannot be recursively called.
     */
    HaltReason Step();

    /**
     * Clears the code cache of all compiled code.
     * Can be called at any time. Halts execution if called within a callback.
     */
    void ClearCache();

    /**
     * Invalidate the code cache at a range of addresses.
     * @param start_address The starting address of the range to invalidate.
     * @param length The length (in bytes) of the range to invalidate.
     */
    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length);

    /**
     * Fritchii: compiles the block `location` (an IR::LocationDescriptor value another JIT ran)
     * without running it, so this JIT has it before the game needs it here. Only between runs,
     * from the thread that runs this JIT. Returns whether it compiled one (false: already there,
     * running, or under 256 MiB of code space left, where a full cache would be thrown away).
     */
    bool PrecompileBlock(std::uint64_t location);

    /// Whether PrecompileBlock still has room.
    bool WarmSpaceLeft();

    /// For the owner of a core with UserConfig::cold_block_runs, at the start of a block that it is
    /// about to run without a translation: whether Run would go on there, because the block is
    /// translated or has run often enough by now. If not, this run of it is counted.
    /// With `translate` Run goes on there whatever the count. Not while Run runs.
    bool EnterColdBlock(std::uint64_t pc, std::uint32_t fpcr, bool translate);

    /// An exclusive load that the owner does for this core, in two steps: the reservation comes
    /// before the load, the value after it. Generated code may do the store. Without
    /// UserConfig::fastmem_exclusive_access the callbacks hold address and value, and the owner uses
    /// MarkExclusive alone.
    void MarkExclusive(VAddr vaddr);
    void KeepExclusiveValue(Vector value);
    /// An exclusive store that the owner does for this core: ends its reservation, and if it was on
    /// `vaddr` and still held, those of all cores there. Then `store` gets the value to compare with
    /// and says whether it made the store. The monitor stays locked meanwhile, as for generated code.
    bool StoreExclusive(VAddr vaddr, const std::function<bool(Vector expected)>& store);

    /// What the core did instead of running generated code.
    struct CodeStats {
        std::uint64_t cold_stops = 0;    ///< Returns from Run at a block not worth a translation.
        std::uint64_t cold_runs = 0;     ///< Runs of blocks by the owner.
        std::uint64_t translations = 0;  ///< Blocks translated, those behind another one not counted.
        std::uint64_t translation_ns = 0;
        std::uint64_t longest_translation_ns = 0;
    };
    CodeStats GetCodeStats() const;

    /// Compiled host code block descriptor for offline ETL/WPR hotspot attribution.
    struct JitBlockMapEntry {
        std::uint64_t host_addr = 0;
        std::uint64_t guest_pc = 0;
        std::uint32_t host_size = 0;
        std::uint32_t fastmem_sites = 0;
        std::uint32_t page_table_sites = 0;
    };
    std::vector<JitBlockMapEntry> GetBlockMap() const;

    /// The blocks that this core has a translation of, as PrecompileBlock takes them.
    std::vector<std::uint64_t> TranslatedBlocks() const;

    /// With `on`, notes from now on which blocks the guest runs. It finds each once through the
    /// dispatcher, so the next moments are slower. Without, stops and forgets them.
    void WatchRuns(bool on);
    /// The blocks that ran since the watch began, in the order of their first run. One whose code
    /// changed meanwhile may come twice.
    std::vector<std::uint64_t> RunBlocks() const;

    /**
     * Reset CPU state to state at startup. Does not clear code cache.
     * Cannot be called from a callback.
     */
    void Reset();

    /**
     * Stops execution in Jit::Run.
     */
    void HaltExecution(HaltReason hr = HaltReason::UserDefined1);

    /**
     * Clears a halt reason from flags.
     * Warning: Only use this if you're sure this won't introduce races.
     */
    void ClearHalt(HaltReason hr = HaltReason::UserDefined1);

    /// Read Stack Pointer
    std::uint64_t GetSP() const;
    /// Modify Stack Pointer
    void SetSP(std::uint64_t value);

    /// Read Program Counter
    std::uint64_t GetPC() const;
    /// Modify Program Counter
    void SetPC(std::uint64_t value);

    /// Read general-purpose register.
    std::uint64_t GetRegister(std::size_t index) const;
    /// Modify general-purpose register.
    void SetRegister(size_t index, std::uint64_t value);

    /// Read all general-purpose registers.
    std::array<std::uint64_t, 31> GetRegisters() const;
    /// Modify all general-purpose registers.
    void SetRegisters(const std::array<std::uint64_t, 31>& value);

    /// Read floating point and SIMD register.
    Vector GetVector(std::size_t index) const;
    /// Modify floating point and SIMD register.
    void SetVector(std::size_t index, Vector value);

    /// Read all floating point and SIMD registers.
    std::array<Vector, 32> GetVectors() const;
    /// Modify all floating point and SIMD registers.
    void SetVectors(const std::array<Vector, 32>& value);

    /// View FPCR.
    std::uint32_t GetFpcr() const;
    /// Modify FPCR.
    void SetFpcr(std::uint32_t value);

    /// View FPSR.
    std::uint32_t GetFpsr() const;
    /// Modify FPSR.
    void SetFpsr(std::uint32_t value);

    /// View PSTATE
    std::uint32_t GetPstate() const;
    /// Modify PSTATE
    void SetPstate(std::uint32_t value);

    /// Clears exclusive state for this core.
    void ClearExclusiveState();

    /**
     * Returns true if Jit::Run was called but hasn't returned yet.
     * i.e.: We're in a callback.
     */
    bool IsExecuting() const;

    /// @brief Disassemble the instructions following the current pc and return
    /// the resulting instructions as a vector of their string representations.
    std::string Disassemble() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace A64
}  // namespace Dynarmic
