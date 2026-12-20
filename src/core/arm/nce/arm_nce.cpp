// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <mutex>
#include "common/title_key.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <utility>
#include <chrono>
#include <cinttypes>
#include <memory>
#include <optional>

#include "common/logging.h"
#include "common/settings.h"
#include "common/signal_chain.h"
#include "core/arm/nce/arm_nce.h"
#include "core/arm/nce/guest_pc_sampler.h"
#include "core/arm/nce/interpreter_visitor.h"
#include "core/arm/nce/patcher.h"
#include "core/core.h"
#include "core/memory.h"
#include "core/nx2_protect_stats.h"

#include "core/hle/kernel/k_process.h"

#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace Core {

namespace {

struct sigaction g_orig_bus_action;
struct sigaction g_orig_segv_action;

// Verify assembly offsets.
using NativeExecutionParameters = Kernel::KThread::NativeExecutionParameters;
static_assert(offsetof(NativeExecutionParameters, native_context) == TpidrEl0NativeContext);
static_assert(offsetof(NativeExecutionParameters, lock) == TpidrEl0Lock);
static_assert(offsetof(NativeExecutionParameters, magic) == TpidrEl0TlsMagic);

fpsimd_context* GetFloatingPointState(mcontext_t& host_ctx) {
    _aarch64_ctx* header = reinterpret_cast<_aarch64_ctx*>(&host_ctx.__reserved);
    while (header->magic != FPSIMD_MAGIC) {
        header = reinterpret_cast<_aarch64_ctx*>(reinterpret_cast<char*>(header) + header->size);
    }
    return reinterpret_cast<fpsimd_context*>(header);
}

#ifndef ESR_MAGIC
#define ESR_MAGIC 0x45535201
struct esr_context {
    struct _aarch64_ctx head;
    __u64 esr;
};
#endif

// The ESR of the data abort that raised this signal, or nullopt when the kernel gave none or the
// signal was not a data abort.
std::optional<u64> DataAbortEsr(mcontext_t& host_ctx) {
    auto* header = reinterpret_cast<_aarch64_ctx*>(&host_ctx.__reserved);
    while (header->magic != 0 && header->size != 0) {
        if (header->magic == ESR_MAGIC) {
            const u64 esr = reinterpret_cast<esr_context*>(header)->esr;
            const u64 exception_class = (esr >> 26) & 0x3f;
            constexpr u64 DataAbortLowerEl = 0x24;
            constexpr u64 DataAbortSameEl = 0x25;
            if (exception_class == DataAbortLowerEl || exception_class == DataAbortSameEl) {
                return esr;
            }
            return std::nullopt;
        }
        header = reinterpret_cast<_aarch64_ctx*>(reinterpret_cast<char*>(header) + header->size);
    }
    return std::nullopt;
}

// Whether the data abort that raised this signal was a write (ESR_EL1.WnR).
bool IsWriteFault(mcontext_t& host_ctx) {
    const auto esr = DataAbortEsr(host_ctx);
    return esr && (*esr & (u64{1} << 6)) != 0;
}

// Whether it was known to be a read: a load, not a store and not a cache maintenance operation
// (ESR_EL1.CM), which reports itself as a write anyway.
bool IsReadFault(mcontext_t& host_ctx) {
    const auto esr = DataAbortEsr(host_ctx);
    return esr && (*esr & (u64{1} << 6)) == 0 && (*esr & (u64{1} << 8)) == 0;
}

// Whether this thread's load keeps faulting on the same page from the same instruction within a
// few milliseconds: handling it as a read did not let it through, so it takes the write path
// instead of looping. A page read again each frame after being protected again faults far apart.
bool ReadFaultRepeats(u64 page, u64 pc) {
    struct Last {
        u64 page = ~u64{0};
        u64 pc = 0;
        u32 count = 0;
        std::chrono::steady_clock::time_point time;
    };
    thread_local Last last;
    const auto now = std::chrono::steady_clock::now();
    if (last.page != page || last.pc != pc || now - last.time > std::chrono::milliseconds{5}) {
        last = {page, pc, 1, now};
        return false;
    }
    last.time = now;
    if (++last.count <= 64) {
        return false;
    }
    if (static std::atomic_flag logged; !logged.test_and_set(std::memory_order_relaxed)) {
        LOG_WARNING(Core_ARM,
                    "NCE: a load at {:#x} keeps faulting on page {:#x} handled as a read, taking "
                    "it as a write",
                    pc, page);
    }
    last = {};
    return true;
}

// A store to a page that holds GPU-written buffer data. Handing the page back to the CPU
// downloads that data and waits for the host GPU, ~1 ms each time: a game writes small
// structures next to GPU data a few hundred times a second, which kept the GPU thread waiting
// ~70% of the time. Running the store here sends it to the buffer cache as a write of a desktop
// build does (collected for the GPU thread) and leaves the page with the GPU. A run of stores to
// one page, such as a copy loop, still hands the page back.
// a game only: another game stores to such pages ~20,000 times a second, and each
// store trapping (and taking the buffer cache lock the GPU thread holds) dropped it from ~40 to
// ~5 FPS for seconds at a time, where the old path hands a page over once.
/// DUFOLIUM_TEST_BURN_FAULT_NS (a test): busy time added to every guest write fault the handler
/// resolves by invalidating its page, to measure how frame time moves with guest fault cost.
/// Read once in ArmNce::Initialize (not in the handler).
std::atomic<u64> g_burn_fault_ns{};

bool RunStoreToGpuPage(Core::Memory::Memory& memory, mcontext_t& host_ctx, u64 page) {
    static constexpr Common::TitleKey TargetTitleId{0x17ab3805a57ee2e5ULL};
    // DUFOLIUM_NCE_GPU_STORES=1 or 0 turns this on or off for any game.
    static const int forced = [] {
        const char* value = std::getenv("DUFOLIUM_NCE_GPU_STORES");
        return value == nullptr ? -1 : (value[0] == '0' ? 0 : 1);
    }();
    // Off for a game too: it stores command words next to the tile counts a compute
    // shader writes, and with this its lighting dispatches read garbage counts (71 million
    // groups), each running for seconds on a phone.
    (void)TargetTitleId;
    const bool enabled = forced == 1;
    if (!enabled || !IsWriteFault(host_ctx)) {
        return false;
    }
    struct Run {
        u64 page = ~u64{0};
        u32 stores = 0;
        std::chrono::steady_clock::time_point last;
    };
    thread_local Run run;
    const auto now = std::chrono::steady_clock::now();
    if (run.page != page || now - run.last > std::chrono::microseconds{200}) {
        run.page = page;
        run.stores = 0;
    }
    run.last = now;
    static std::atomic<u64> runs_handed_back{};
    if (++run.stores > 32) {
        run.page = ~u64{0};
        runs_handed_back.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!memory.HasGpuWrittenDataNCE(page, Memory::DUFOLIUM_PAGESIZE)) {
        return false;
    }
    // Usually the GPU finished with the page long ago: copy its data back here and let the store
    // (and the rest of the frame's stores to the page) run natively, instead of a fault per
    // store or a round trip through the GPU thread.
    if (memory.TryInvalidateNowNCE(page, Memory::DUFOLIUM_PAGESIZE)) {
        static std::atomic<u64> released{};
        if (const u64 count = released.fetch_add(1, std::memory_order_relaxed) + 1;
            (count & 0xffff) == 0) {
            LOG_INFO(Core_ARM, "NCE: {} GPU-written pages handed back without the GPU thread",
                     count);
        }
        return true;
    }
    const auto next_pc = MatchAndExecuteOneInstruction(memory, &host_ctx,
                                                       GetFloatingPointState(host_ctx));
    static std::atomic<u64> stores_run{};
    static std::atomic<u64> stores_unhandled{};
    if (!next_pc) {
        // Which stores the interpreter can't run (each hands the page back to the CPU: a
        // download and a wait for the GPU thread). First 48 distinct encodings.
        static std::mutex seen_mutex;
        static std::array<u32, 48> seen{};
        static size_t seen_count{};
        const u32 word = memory.Read32(host_ctx.pc);
        if (seen_count < seen.size()) {
            std::scoped_lock lock{seen_mutex};
            if (seen_count < seen.size() &&
                std::find(seen.begin(), seen.begin() + seen_count, word) ==
                    seen.begin() + seen_count) {
                seen[seen_count++] = word;
                LOG_INFO(Core_ARM, "NCE: store to a GPU-written page not decodable: {:08x} at {:#x}",
                         word, host_ctx.pc);
            }
        }
        stores_unhandled.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (const u64 count = stores_run.fetch_add(1, std::memory_order_relaxed) + 1;
        (count & 0x3fff) == 0) {
        LOG_INFO(Core_ARM, "NCE: {} stores to GPU-written pages run in place, {} not decodable, "
                 "{} runs of 32 handed back",
                 count, stores_unhandled.load(std::memory_order_relaxed),
                 runs_handed_back.load(std::memory_order_relaxed));
    }
    host_ctx.pc = *next_pc;
    return true;
}

using namespace Common::Literals;
constexpr u32 StackSize = 128_KiB;

} // namespace

void* ArmNce::RestoreGuestContext(void* raw_context) {
    // Retrieve the host context.
    auto& host_ctx = static_cast<ucontext_t*>(raw_context)->uc_mcontext;

    // Thread-local parameters will be located in x9.
    auto* tpidr = reinterpret_cast<NativeExecutionParameters*>(host_ctx.regs[9]);
    auto* guest_ctx = static_cast<GuestContext*>(tpidr->native_context);

    // Retrieve the host floating point state.
    auto* fpctx = GetFloatingPointState(host_ctx);

    // Save host callee-saved registers.
    std::memcpy(guest_ctx->host_ctx.host_saved_vregs.data(), &fpctx->vregs[8],
                sizeof(guest_ctx->host_ctx.host_saved_vregs));
    std::memcpy(guest_ctx->host_ctx.host_saved_regs.data(), &host_ctx.regs[19],
                sizeof(guest_ctx->host_ctx.host_saved_regs));

    // Save stack pointer.
    guest_ctx->host_ctx.host_sp = host_ctx.sp;

    // Restore all guest state except tpidr_el0.
    host_ctx.sp = guest_ctx->sp;
    host_ctx.pc = guest_ctx->pc;
    host_ctx.pstate = guest_ctx->pstate;
    fpctx->fpcr = guest_ctx->fpcr;
    fpctx->fpsr = guest_ctx->fpsr;
    std::memcpy(host_ctx.regs, guest_ctx->cpu_registers.data(), sizeof(host_ctx.regs));
    std::memcpy(fpctx->vregs, guest_ctx->vector_registers.data(), sizeof(fpctx->vregs));

    // Return the new thread-local storage pointer.
    return tpidr;
}

void ArmNce::SaveGuestContext(GuestContext* guest_ctx, void* raw_context) {
    // Retrieve the host context.
    auto& host_ctx = static_cast<ucontext_t*>(raw_context)->uc_mcontext;

    // Retrieve the host floating point state.
    auto* fpctx = GetFloatingPointState(host_ctx);

    // Save all guest registers except tpidr_el0.
    std::memcpy(guest_ctx->cpu_registers.data(), host_ctx.regs, sizeof(host_ctx.regs));
    std::memcpy(guest_ctx->vector_registers.data(), fpctx->vregs, sizeof(fpctx->vregs));
    guest_ctx->fpsr = fpctx->fpsr;
    guest_ctx->fpcr = fpctx->fpcr;
    guest_ctx->pstate = static_cast<u32>(host_ctx.pstate);
    guest_ctx->pc = host_ctx.pc;
    guest_ctx->sp = host_ctx.sp;

    // Restore stack pointer.
    host_ctx.sp = guest_ctx->host_ctx.host_sp;

    // Restore host callee-saved registers.
    std::memcpy(&host_ctx.regs[19], guest_ctx->host_ctx.host_saved_regs.data(),
                sizeof(guest_ctx->host_ctx.host_saved_regs));
    std::memcpy(&fpctx->vregs[8], guest_ctx->host_ctx.host_saved_vregs.data(),
                sizeof(guest_ctx->host_ctx.host_saved_vregs));

    // Return from the call on exit by setting pc to x30.
    host_ctx.pc = guest_ctx->host_ctx.host_saved_regs[11];

    // Clear esr_el1 and return it.
    host_ctx.regs[0] = guest_ctx->esr_el1.exchange(0);
}

namespace {
// DUFOLIUM_NCE_STOP_ON_DATA_ABORT (restart, cpu, debug only; default off): the first data abort NCE
// cannot handle is not skipped. 1 stops only on an access below 64 KiB (a null pointer), 2 on any.
// The faulting thread halts like a prefetch abort: the log gets its backtrace and the thread is
// suspended, so the guest never runs on with the skipped load's garbage. Later aborts are skipped
// as usual. Read in Initialize, never in the signal handler.
std::atomic<int> g_stop_on_data_abort{-1};
std::atomic<bool> g_stopped_on_data_abort{false};

void ReadStopOnDataAbort() {
    if (g_stop_on_data_abort.load(std::memory_order_relaxed) != -1) {
        return;
    }
    const char* const value = std::getenv("DUFOLIUM_NCE_STOP_ON_DATA_ABORT");
    const int mode = value == nullptr ? 0 : (value[0] == '2' ? 2 : (value[0] == '1' ? 1 : 0));
    if (mode != 0) {
        LOG_WARNING(Core_ARM, "DUFOLIUM_NCE_STOP_ON_DATA_ABORT={}: the first unhandled data abort "
                              "{}stops its thread instead of being skipped",
                    mode, mode == 1 ? "below 64 KiB " : "");
    }
    g_stop_on_data_abort.store(mode, std::memory_order_relaxed);
}

bool StopOnDataAbort(u64 fault_address) {
    const int mode = g_stop_on_data_abort.load(std::memory_order_relaxed);
    if (mode <= 0 || (mode == 1 && fault_address >= 0x10000)) {
        return false;
    }
    return !g_stopped_on_data_abort.exchange(true, std::memory_order_relaxed);
}
} // namespace

bool ArmNce::HandleFailedGuestFault(GuestContext* guest_ctx, void* raw_info, void* raw_context) {
    auto& host_ctx = static_cast<ucontext_t*>(raw_context)->uc_mcontext;
    auto* info = static_cast<siginfo_t*>(raw_info);

    // We can't handle the access, so determine why we crashed.
    const bool is_prefetch_abort = host_ctx.pc == reinterpret_cast<u64>(info->si_addr);

    // For data aborts, skip the instruction and return to guest code.
    // This will allow games to continue in many scenarios where they would otherwise crash.
    const bool stop_here =
        !is_prefetch_abort && StopOnDataAbort(reinterpret_cast<u64>(info->si_addr));
    if (!is_prefetch_abort && !stop_here) {
#if defined(__aarch64__)
        GuestPcSampler::NoteSkippedFault(host_ctx.pc, host_ctx.regs[30],
                                         reinterpret_cast<u64>(info->si_addr),
                                         reinterpret_cast<const u64*>(host_ctx.regs));
#endif
        host_ctx.pc += 4;
        return true;
    }

    // This is a prefetch abort (or a data abort DUFOLIUM_NCE_STOP_ON_DATA_ABORT stops on): the
    // thread halts at the faulting instruction.
    guest_ctx->esr_el1.fetch_or(static_cast<u64>(HaltReason::PrefetchAbort));

    // Forcibly mark the context as locked. We are still running.
    // We may race with SignalInterrupt here:
    // - If we lose the race, then SignalInterrupt will send us a signal we are masking,
    //   and it will do nothing when it is unmasked, as we have already left guest code.
    // - If we win the race, then SignalInterrupt will wait for us to unlock first.
    auto& thread_params = guest_ctx->parent->m_running_thread->GetNativeExecutionParameters();
    thread_params.lock.store(SpinLockLocked);

    // Return to host.
    SaveGuestContext(guest_ctx, raw_context);
    return false;
}

bool ArmNce::HandleGuestAlignmentFault(GuestContext* guest_ctx, void* raw_info, void* raw_context) {
    auto& host_ctx = static_cast<ucontext_t*>(raw_context)->uc_mcontext;
    auto* fpctx = GetFloatingPointState(host_ctx);
    auto& memory = guest_ctx->parent->m_running_thread->GetOwnerProcess()->GetMemory();

    // Match and execute an instruction.
    auto next_pc = MatchAndExecuteOneInstruction(memory, &host_ctx, fpctx);
#if defined(__aarch64__)
    // Log only, for the hang report.
    GuestPcSampler::NoteAlignmentFault(guest_ctx->parent->m_core_index, host_ctx.pc, !next_pc);
#endif
    if (next_pc) {
        host_ctx.pc = *next_pc;
        return true;
    }

    // We couldn't handle the access.
    return HandleFailedGuestFault(guest_ctx, raw_info, raw_context);
}

bool ArmNce::HandleGuestAccessFault(GuestContext* guest_ctx, void* raw_info, void* raw_context) {
    auto* info = static_cast<siginfo_t*>(raw_info);
    const bool protect_stats = Core::Nx2ProtectStats::Enabled();
    const u64 burn_ns = g_burn_fault_ns.load(std::memory_order_relaxed);
    const u64 fault_begin =
        protect_stats || burn_ns != 0 ? Core::Nx2ProtectStats::NowNs() : 0;

    // Try to handle an invalid access.
    // TODO: handle accesses which split a page?
    const Common::ProcessAddress addr =
        (reinterpret_cast<u64>(info->si_addr) & ~Memory::DUFOLIUM_PAGEMASK);
    auto& memory = guest_ctx->parent->m_running_thread->GetOwnerProcess()->GetMemory();
#if defined(__aarch64__)
    // Log only, for the hang report: the pc before anything moves it, and what is decided below.
    const u64 fault_pc = static_cast<ucontext_t*>(raw_context)->uc_mcontext.pc;
    const size_t fault_core = guest_ctx->parent->m_core_index;
    const u64 fault_thread = guest_ctx->parent->m_running_thread->GetThreadId();
#endif
    auto& host_ctx = static_cast<ucontext_t*>(raw_context)->uc_mcontext;
    // DUFOLIUM_TEST_TEXEL_READ_CENSUS: armed only where NCE reads are off (no shared fault).
    if (memory.TexelReadCensusArmed() && IsReadFault(host_ctx) &&
        !ReadFaultRepeats(GetInteger(addr), host_ctx.pc) &&
        memory.HandleTexelCensusRead(addr, host_ctx.pc)) {
        return true;
    }
    if (memory.NceReadsActive() && IsReadFault(host_ctx) &&
        !ReadFaultRepeats(GetInteger(addr), host_ctx.pc) && memory.HandleNceRead(addr)) {
        return true;
    }
    if (Memory::Memory::NceLoadCountEnabled() && IsReadFault(host_ctx)) [[unlikely]] {
        // A load about to take the write path (counted before the page changes hands).
        memory.NoteNceLoadAsWrite(addr, host_ctx.pc);
    }
    if (RunStoreToGpuPage(memory, host_ctx, GetInteger(addr))) {
#if defined(__aarch64__)
        GuestPcSampler::NoteAccessFault(fault_core, fault_pc, GetInteger(addr),
                                        GuestPcSampler::AccessStoreDone, fault_thread,
                                        IsReadFault(host_ctx));
#endif
        return true;
    }
    const u64 invalidate_begin = protect_stats ? Core::Nx2ProtectStats::NowNs() : 0;
#if defined(__aarch64__)
    const bool fault_read = IsReadFault(host_ctx); // Before the page changes hands
#endif
    const bool invalidated = memory.InvalidateNCE(addr, Memory::DUFOLIUM_PAGESIZE);
#if defined(__aarch64__)
    GuestPcSampler::NoteAccessFault(fault_core, fault_pc, GetInteger(addr),
                                    invalidated ? GuestPcSampler::AccessRetried
                                                : GuestPcSampler::AccessHandedOn,
                                    fault_thread, fault_read);
#endif
    if (invalidated) {
        const u64 invalidate_end = protect_stats ? Core::Nx2ProtectStats::NowNs() : 0;
        // Guest code that streams writes through GPU-tracked memory takes one fault, one
        // invalidation and one mprotect per 4 KiB page. When a core faults on the page right
        // after the range it last handled, release buffer tracking of a doubling window ahead of
        // it as well (up to 256 KiB). A forward jump of at most 1 MiB in an active stream keeps
        // the window, halved. Speculation only touches the buffer cache and skips GPU-modified
        // ranges; texture and shader tracking keep their pages protected.
        constexpr std::size_t MaxFaultWindow = 256_KiB;
        constexpr u64 MaxForwardJump = 1_MiB;
        auto* const nce = guest_ctx->parent;
        // Deferred writes make a fault cheap; the window only pays off on the synchronous path.
        if (Settings::values.nce_fault_window.GetValue() &&
            !Settings::values.nce_deferred_writes.GetValue()) {
            const u64 fault = GetInteger(addr);
            const u64 next = fault + Memory::DUFOLIUM_PAGESIZE;
            if (fault == nce->m_next_fault_addr) {
                nce->m_fault_window = std::clamp<std::size_t>(
                    nce->m_fault_window * 2, Memory::DUFOLIUM_PAGESIZE, MaxFaultWindow);
            } else if (nce->m_fault_window != 0 && fault > nce->m_next_fault_addr &&
                       fault - nce->m_next_fault_addr <= MaxForwardJump) {
                nce->m_fault_window =
                    (std::max)(nce->m_fault_window / 2, std::size_t{Memory::DUFOLIUM_PAGESIZE});
            } else {
                nce->m_fault_window = 0;
            }
            nce->m_next_fault_addr =
                next + (nce->m_fault_window != 0
                            ? memory.InvalidateNCEAhead(next, nce->m_fault_window)
                            : 0);
        }
        if (burn_ns != 0) [[unlikely]] {
            while (Core::Nx2ProtectStats::NowNs() - fault_begin < burn_ns) {
            }
        }
        if (protect_stats) [[unlikely]] {
            Core::Nx2ProtectStats::NoteFault(fault_begin, invalidate_begin, invalidate_end);
            if (const auto* const thread = guest_ctx->parent->m_running_thread) {
                Common::ProtectTime::NoteFaultThread(thread->GetThreadId(), thread->GetPriority(),
                                                     thread->GetActiveCore());
            }
        }
        // We handled the access successfully and are returning to guest code.
        return true;
    }

    // We couldn't handle the access.
    return HandleFailedGuestFault(guest_ctx, raw_info, raw_context);
}

void ArmNce::HandleHostAlignmentFault(int sig, void* raw_info, void* raw_context) {
    return g_orig_bus_action.sa_sigaction(sig, static_cast<siginfo_t*>(raw_info), raw_context);
}

void ArmNce::HandleHostAccessFault(int sig, void* raw_info, void* raw_context) {
    return g_orig_segv_action.sa_sigaction(sig, static_cast<siginfo_t*>(raw_info), raw_context);
}

void ArmNce::LockThread(Kernel::KThread* thread) {
    auto* thread_params = &thread->GetNativeExecutionParameters();
    LockThreadParameters(thread_params);
}

void ArmNce::UnlockThread(Kernel::KThread* thread) {
    auto* thread_params = &thread->GetNativeExecutionParameters();
    m_guest_ctx.tpidr_el0 = thread_params->tpidr_el0;
    m_guest_ctx.tpidrro_el0 = thread_params->tpidrro_el0;
    thread_params->native_context = nullptr;
    UnlockThreadParameters(thread_params);
}

HaltReason ArmNce::RunThread(Kernel::KThread* thread) {
    // Check if we're already interrupted.
    // If we are, we can just return immediately.
    HaltReason hr = static_cast<HaltReason>(m_guest_ctx.esr_el1.exchange(0));
    auto* thread_params = &thread->GetNativeExecutionParameters();
    if (True(hr)) {
        // UnlockThread copies the thread's TLS registers back to this core, so they must hold
        // the values LoadContext gave it. A thread that has never run has zeros there and would
        // then run with a TLS address of 0 (every TLS access faults near address 0).
        thread_params->tpidr_el0 = m_guest_ctx.tpidr_el0;
        thread_params->tpidrro_el0 = m_guest_ctx.tpidrro_el0;
        return hr;
    }

    // Pre-fetch thread context data to improve cache locality
    auto* process = thread->GetOwnerProcess();

    // Move non-critical operations outside the locked section
    const u64 tpidr_el0_cache = m_guest_ctx.tpidr_el0;
    const u64 tpidrro_el0_cache = m_guest_ctx.tpidrro_el0;

    // Critical section begins - minimize operations here
    m_running_thread = thread;
    m_guest_ctx.parent = this;
    thread_params->native_context = &m_guest_ctx;
    thread_params->tpidr_el0 = tpidr_el0_cache;
    thread_params->tpidrro_el0 = tpidrro_el0_cache;

    // Memory barrier to ensure visibility of changes
    std::atomic_thread_fence(std::memory_order_release);
    thread_params->is_running = true;

    // TODO: finding and creating the post handler needs to be locked
    // to deal with dynamic loading of NROs.
    const auto& post_handlers = process->GetPostHandlers();
    GuestPcSampler::SetInGuest(m_core_index, true);
    bool entered_by_signal = false;
    if (auto it = post_handlers.find(m_guest_ctx.pc); it != post_handlers.end()) {
        hr = ReturnToRunCodeByTrampoline(thread_params, &m_guest_ctx, it->second);
    } else {
        entered_by_signal = true;
        hr = ReturnToRunCodeByExceptionLevelChange(m_thread_id, thread_params);  // Android: Use "process handle SIGUSR2 -n true -p true -s false" (and SIGURG) in LLDB when debugging
    }

    GuestPcSampler::SetInGuest(m_core_index, false);
    // Log only, kept with DUFOLIUM_HANG_REPORT set: how this stretch began and ended.
    GuestPcSampler::NoteGuestRun(m_core_index, entered_by_signal, static_cast<u64>(hr));

    // Critical section for thread cleanup
    std::atomic_thread_fence(std::memory_order_acquire);

    // Cache values before releasing thread
    const u64 final_tpidr_el0 = thread_params->tpidr_el0;

    // Minimize critical section
    thread_params->is_running = false;
    thread_params->native_context = nullptr;
    m_running_thread = nullptr;

    // Non-critical updates can happen after releasing the thread
    m_guest_ctx.tpidr_el0 = final_tpidr_el0;

    // Return the halt reason.
    return hr;
}

HaltReason ArmNce::StepThread(Kernel::KThread* thread) {
    return HaltReason::StepThread;
}

u32 ArmNce::GetSvcNumber() const {
    return m_guest_ctx.svc;
}

void ArmNce::GetSvcArguments(std::span<uint64_t, 8> args) const {
    for (size_t i = 0; i < 8; i++) {
        args[i] = m_guest_ctx.cpu_registers[i];
    }
}

void ArmNce::SetSvcArguments(std::span<const uint64_t, 8> args) {
    for (size_t i = 0; i < 8; i++) {
        m_guest_ctx.cpu_registers[i] = args[i];
    }
}

ArmNce::ArmNce(System& system, bool uses_wall_clock, std::size_t core_index)
    : ArmInterface{uses_wall_clock}, m_system{system}, m_core_index{core_index} {
    m_guest_ctx.system = &m_system;
}

ArmNce::~ArmNce() = default;

void ArmNce::Initialize() {
    ReadStopOnDataAbort();
    if (static bool read_burn{}; !std::exchange(read_burn, true)) {
        const char* const value = std::getenv("DUFOLIUM_TEST_BURN_FAULT_NS");
        const u64 ns = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        g_burn_fault_ns.store(ns, std::memory_order_relaxed);
        if (ns != 0) {
            LOG_INFO(Core_ARM, "DUFOLIUM_TEST_BURN_FAULT_NS={}: busy time added to every guest "
                               "write fault resolved by invalidating its page (a test)",
                     ns);
        }
    }
    if (m_thread_id == -1) {
        m_thread_id = gettid();
    }

    // Configure signal stack.
    if (!m_stack) {
        m_stack = std::make_unique<u8[]>(StackSize);

        stack_t ss{};
        ss.ss_sp = m_stack.get();
        ss.ss_size = StackSize;
        sigaltstack(&ss, nullptr);
    }
    GuestPcSampler::RegisterCore(m_system, m_core_index, m_thread_id);

    // Set up signals.
    static std::once_flag flag;
    std::call_once(flag, [] {
        using HandlerType = decltype(sigaction::sa_sigaction);

        sigset_t signal_mask;
        sigemptyset(&signal_mask);
        sigaddset(&signal_mask, ReturnToRunCodeByExceptionLevelChangeSignal);
        sigaddset(&signal_mask, BreakFromRunCodeSignal);
        sigaddset(&signal_mask, GuestAlignmentFaultSignal);
        sigaddset(&signal_mask, GuestAccessFaultSignal);
        if (const int sample_signal = GuestPcSampler::Signal(); sample_signal > 0) {
            sigaddset(&signal_mask, sample_signal);
        }

        struct sigaction return_to_run_code_action {};
        return_to_run_code_action.sa_flags = SA_SIGINFO | SA_ONSTACK;
        return_to_run_code_action.sa_sigaction = reinterpret_cast<HandlerType>(
            &ArmNce::ReturnToRunCodeByExceptionLevelChangeSignalHandler);
        return_to_run_code_action.sa_mask = signal_mask;
        Common::SigAction(ReturnToRunCodeByExceptionLevelChangeSignal, &return_to_run_code_action,
                          nullptr);

        struct sigaction break_from_run_code_action {};
        break_from_run_code_action.sa_flags = SA_SIGINFO | SA_ONSTACK;
        break_from_run_code_action.sa_sigaction =
            reinterpret_cast<HandlerType>(&ArmNce::BreakFromRunCodeSignalHandler);
        break_from_run_code_action.sa_mask = signal_mask;
        Common::SigAction(BreakFromRunCodeSignal, &break_from_run_code_action, nullptr);

        struct sigaction alignment_fault_action {};
        alignment_fault_action.sa_flags = SA_SIGINFO | SA_ONSTACK;
        alignment_fault_action.sa_sigaction =
            reinterpret_cast<HandlerType>(&ArmNce::GuestAlignmentFaultSignalHandler);
        alignment_fault_action.sa_mask = signal_mask;
        Common::SigAction(GuestAlignmentFaultSignal, &alignment_fault_action, nullptr);

        struct sigaction access_fault_action {};
        access_fault_action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
        access_fault_action.sa_sigaction =
            reinterpret_cast<HandlerType>(&ArmNce::GuestAccessFaultSignalHandler);
        access_fault_action.sa_mask = signal_mask;
        Common::SigAction(GuestAccessFaultSignal, &access_fault_action, &g_orig_segv_action);
    });
}

void ArmNce::SetTpidrroEl0(u64 value) {
    m_guest_ctx.tpidrro_el0 = value;
}

void ArmNce::GetContext(Kernel::Svc::ThreadContext& ctx) const {
    for (size_t i = 0; i < 29; i++) {
        ctx.r[i] = m_guest_ctx.cpu_registers[i];
    }
    ctx.fp = m_guest_ctx.cpu_registers[29];
    ctx.lr = m_guest_ctx.cpu_registers[30];
    ctx.sp = m_guest_ctx.sp;
    ctx.pc = m_guest_ctx.pc;
    ctx.pstate = m_guest_ctx.pstate;
    ctx.v = m_guest_ctx.vector_registers;
    ctx.fpcr = m_guest_ctx.fpcr;
    ctx.fpsr = m_guest_ctx.fpsr;
    ctx.tpidr = m_guest_ctx.tpidr_el0;
}

void ArmNce::SetContext(const Kernel::Svc::ThreadContext& ctx) {
    for (size_t i = 0; i < 29; i++) {
        m_guest_ctx.cpu_registers[i] = ctx.r[i];
    }
    m_guest_ctx.cpu_registers[29] = ctx.fp;
    m_guest_ctx.cpu_registers[30] = ctx.lr;
    m_guest_ctx.sp = ctx.sp;
    m_guest_ctx.pc = ctx.pc;
    m_guest_ctx.pstate = ctx.pstate;
    m_guest_ctx.vector_registers = ctx.v;
    m_guest_ctx.fpcr = ctx.fpcr;
    m_guest_ctx.fpsr = ctx.fpsr;
    m_guest_ctx.tpidr_el0 = ctx.tpidr;
}

void ArmNce::SignalInterrupt(Kernel::KThread* thread) {
    constexpr u64 break_loop = static_cast<u64>(HaltReason::BreakLoop);
    if ((m_guest_ctx.esr_el1.fetch_or(break_loop) & break_loop) != 0) return;

    auto* params = &thread->GetNativeExecutionParameters();
    LockThreadParameters(params);

    // Ensure visibility of is_running after lock acquire
    std::atomic_thread_fence(std::memory_order_acquire);

    if (params->is_running) {
        // We should signal to the running thread.
        // The running thread will unlock the thread context.
        syscall(SYS_tkill, m_thread_id, BreakFromRunCodeSignal);
    } else {
        // If the thread is no longer running, we have nothing to do.
        UnlockThreadParameters(params);
    }
}

[[maybe_unused]] const std::size_t CACHE_PAGE_SIZE = 4096;

void ArmNce::ClearInstructionCache() {
    // Ensure all previous memory operations complete
    asm volatile("dsb ish\n"
                 "dsb ish\n"
                 "isb" ::: "memory");
}

void ArmNce::InvalidateCacheRange(u64 addr, std::size_t size) {
    this->ClearInstructionCache();
}

} // namespace Core
