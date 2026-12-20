// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/switch_use.h"

namespace Tegra {
class MemoryManager;
}

/// A draw that follows a draw of the same pipeline with only light state changes in between takes
/// the delta path. It keeps the previous draw's pipeline, image views, samplers and texture buffer
/// bindings, and resolves and binds every buffer (index, vertex, uniform, storage, texture) again
/// as a full resolve does, so guest memory written without a notification is streamed as in a
/// full resolve.
/// Light changes are draw parameters, index buffer and vertex stream registers, constant buffer
/// binds and inline constant buffer data (collected in g_delta: the rasterizer resolves in full
/// when they reach the pipeline's texture handles at their GPU addresses or through another
/// mapping of their device memory). Anything else that could change what a resolve produces bumps
/// a serial: a 3D register that changes, any 3D method with side effects (uploads, reports,
/// clears, barriers, ...), constant buffer data reaching the texture or sampler headers (the same
/// way), any other engine, deferred calls on the split's back (except the ones marked
/// GpuSplit::FastDrawNeutral), GPU::TickWork requests, texture cache writes, unmaps and
/// deletions, shader removals, fence releases, HLE macros and frames. The rasterizer takes the
/// delta path only while the serial, the GPU memory map, the command buffer, the render pass and
/// the bound pipeline are the ones the previous draw left.
/// DUFOLIUM_FAST_DRAW_VERIFY=1 resolves those draws in full and counts where the pipeline, views,
/// samplers or kept buffer bindings differ.
namespace VideoCommon::Nx2FastDraw {

enum class Reason : u8 {
    Register,
    Method,
    ConstantData,
    InlineData,
    OtherEngine,
    Call,
    TickWork,
    Invalidation,
    Fence,
    IndirectReset,
    Frame,
    TextureHeaders,
    DeltaOverflow,
    Map,
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Reason::Count)> reason_names{
    "register",      "method",    "constant buffer data", "inline data",
    "other engine",  "deferred call", "tick work",        "invalidation",
    "fence release", "indirect reset", "frame",           "texture header data",
    "delta overflow", "memory map",
};

/// Read by every thread: on its own cache line, away from the serial the breaks bump (PERF-8,
/// layout only).
/// DUFOLIUM_FAST_DRAW_OFF=1 (a test) starts them off: every draw resolves in full.
alignas(64) inline std::atomic<bool> g_enabled{[] {
    const char* const value = std::getenv("DUFOLIUM_FAST_DRAW_OFF");
    return value == nullptr || value[0] != '1';
}()};

/// Any thread: whether fast draws run (always, unless a test turned them off). The rasterizer
/// latches it per draw (on the thread that draws) and starts with a full resolve when it turns on.
[[nodiscard]] inline bool Enabled() {
    return g_enabled.load(std::memory_order_relaxed);
}

/// Tests only.
inline void SetEnabledForTest(bool on) {
    g_enabled.store(on, std::memory_order_relaxed);
}

/// DUFOLIUM_FAST_DRAW_VERIFY=1, read once.
[[nodiscard]] inline bool VerifyEnabled() {
    static const bool verify = [] {
        const char* const value = std::getenv("DUFOLIUM_FAST_DRAW_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return verify;
}

alignas(64) inline std::atomic<u64> g_serial{1};
/// The last break's reason and, for Register and Method, its 3D method (diagnostics).
inline std::atomic<u32> g_last_break{};

/// DUFOLIUM_PERF_BACK_CUTS=1 (PERF-8): set once before the split's back starts (GpuSplit::MaybeStart).
/// The thread that reads the serial (the rasterizer's) skips the locked add once it bumped the
/// serial since its last read: every method of an engine other than 3D breaks with OtherEngine,
/// and the reader only compares for a change, so it sees the same breaks. Other threads always add.
inline bool g_perf_back_cuts{};
inline thread_local bool t_reads_serial{};
inline thread_local bool t_serial_bumped{};
/// PERF-2b: moved when the thread that reads the serial changes (the split starts or stops). A
/// thread that read it before only skips adds while its read is of the current epoch: else the
/// front, the reader while unsplit, would keep skipping after the back took the reads over.
inline std::atomic<u32> g_reader_epoch{};
inline thread_local u32 t_reader_epoch{};

/// DUFOLIUM_PERF_SERIAL_NO_TLS=1 (with BACK_CUTS; set before the back starts): the reader and
/// "bumped since its last read" are kept by thread pointer in two globals instead of thread_locals,
/// which this dlopen'd library reaches through a TLS descriptor call on every Break.
inline bool g_perf_serial_no_tls{};
inline std::atomic<uintptr_t> g_reader_tp{};  ///< The thread pointer of the thread that reads
inline std::atomic<uintptr_t> g_bumped_by{};  ///< The reader that bumped since its last read
[[nodiscard]] inline uintptr_t ThreadPointer() noexcept {
    return reinterpret_cast<uintptr_t>(__builtin_thread_pointer());
}

/// DUFOLIUM_FAST_DRAW_COVERAGE=1 (log only; set by the rasterizer at its start): every break
/// since the last draw ORs a category bit into g_change_mask: bits 0-7 a 3D register's category
/// (g_method_category, from the rasterizer), bit 8 + reason any other break.
inline bool g_coverage{};
inline const u8* g_method_category{};
inline u32 g_method_category_size{};
alignas(64) inline std::atomic<u32> g_change_mask{};

inline void NoteChange(Reason reason, u32 method) {
    u32 bit = 8 + static_cast<u32>(reason);
    if (reason == Reason::Register && method < g_method_category_size) {
        bit = g_method_category[method];
    }
    g_change_mask.fetch_or(1U << bit, std::memory_order_relaxed);
}

inline void Break(Reason reason, u32 method = 0) {
    if (g_coverage) [[unlikely]] {
        NoteChange(reason, method);
    }
    if (Enabled()) {
        if (!g_perf_back_cuts) {
            g_serial.fetch_add(1, std::memory_order_relaxed);
        } else if (g_perf_serial_no_tls) {
            // A thread that is not the reader always adds; the reader adds once per read. The
            // bump is recorded by the reader's own thread pointer, so a thread that stopped
            // reading can never make the new reader skip an add.
            const uintptr_t self = ThreadPointer();
            if (self != g_reader_tp.load(std::memory_order_relaxed) ||
                g_bumped_by.load(std::memory_order_relaxed) != self) {
                g_serial.fetch_add(1, std::memory_order_relaxed);
                if (self == g_reader_tp.load(std::memory_order_relaxed)) {
                    g_bumped_by.store(self, std::memory_order_relaxed);
                }
            } else {
                // Only the reader skips: one thread counts.
                Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::BackCuts);
            }
        } else if (!(t_reads_serial && t_serial_bumped &&
                     t_reader_epoch == g_reader_epoch.load(std::memory_order_relaxed))) {
            g_serial.fetch_add(1, std::memory_order_relaxed);
            t_serial_bumped = t_reads_serial;
        } else {
            Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::BackCuts);
        }
        g_last_break.store(static_cast<u32>(reason) | (method << 8), std::memory_order_relaxed);
    }
}

/// Unsplit counterparts of commands whose split entries already end draw reuse.
inline void BreakUnsplit(Reason reason) {
    Break(reason);
}

inline u64 Serial() {
    if (g_perf_back_cuts && g_perf_serial_no_tls) {
        g_reader_tp.store(ThreadPointer(), std::memory_order_relaxed);
        g_bumped_by.store(0, std::memory_order_relaxed);
    } else if (g_perf_back_cuts) {
        t_reads_serial = true;
        t_serial_bumped = false;
        t_reader_epoch = g_reader_epoch.load(std::memory_order_relaxed);
    }
    return g_serial.load(std::memory_order_relaxed);
}

/// The device memory a GPU range maps to. A write through another GPU address that maps the
/// same device memory changes the range too.
class DeviceSpans {
public:
    /// Translates [address, address + size) again unless that range of memory was translated last
    /// and memory's mappings haven't changed since.
    void Update(const Tegra::MemoryManager& memory, GPUVAddr address, u64 size);

    /// Whether [begin, end) of device memory overlaps the range's.
    [[nodiscard]] bool Intersects(DAddr begin, DAddr end) const;

    /// Moves each time Update translates the range again (PERF-70 publishes on a move).
    [[nodiscard]] u64 Generation() const noexcept {
        return generation;
    }
    [[nodiscard]] const std::vector<std::pair<DAddr, DAddr>>& Spans() const noexcept {
        return spans;
    }

private:
    u64 generation{};
    const Tegra::MemoryManager* memory{};
    GPUVAddr address{};
    u64 size{};
    u64 map_serial{};
    std::vector<std::pair<DAddr, DAddr>> spans; ///< Sorted, disjoint [begin, end) pairs
};

/// PERF-28b, DUFOLIUM_PERF_FAST_DRAW_MME_ADDR=1, read once: the macro DMA read's source and data
/// RAM addresses (0x154-0x156) no longer end draw reuse. Only MME_DMA_READ(_FIFOED) reads them,
/// when the macro runs it; no draw does. Logs once at first use when on.
[[nodiscard]] inline bool PerfMmeAddress() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_MME_ADDR");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(HW_GPU, "DUFOLIUM_PERF_FAST_DRAW_MME_ADDR: macro DMA read addresses keep "
                             "draw reuse");
        }
        return enabled;
    }();
    return on;
}

/// PERF-70, DUFOLIUM_PERF_FAST_DRAW_CPU_HEADERS=1, read once: a guest CPU write to the texture
/// or sampler header tables ends draw reuse. A delta draw keeps the image views and samplers its
/// chain resolved, and the tables are plain guest memory with no image in them, so the texture
/// cache's per-image CPU write check never sees such a write. The thread that draws publishes the
/// tables' device memory here (HeaderWatch::Publish) before each draw reads the serial; whichever applies
/// a CPU write tests it (NoteCpuWrite) and bumps the serial, which any thread may do (Break).
[[nodiscard]] inline bool PerfCpuHeaders() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_CPU_HEADERS");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// The header tables' device ranges, written by one thread and read by any (a sequence lock).
/// More ranges than it holds collapse into one that covers them all (a break too many, never one
/// too few).
class HeaderWatch {
public:
    static constexpr size_t MaxSpans = 16;

    /// The drawing thread only.
    void Publish(const std::vector<std::pair<DAddr, DAddr>>& a,
                 const std::vector<std::pair<DAddr, DAddr>>& b) {
        std::array<std::pair<DAddr, DAddr>, MaxSpans> next{};
        size_t count = 0;
        DAddr low = ~DAddr{0};
        DAddr high = 0;
        for (const auto* list : {&a, &b}) {
            for (const auto& span : *list) {
                low = (std::min)(low, span.first);
                high = (std::max)(high, span.second);
                if (count < MaxSpans) {
                    next[count] = span;
                }
                ++count;
            }
        }
        if (count > MaxSpans) {
            next[0] = {low, high};
            count = 1;
        }
        const u32 start = sequence.load(std::memory_order_relaxed);
        sequence.store(start + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        for (size_t i = 0; i < count; ++i) {
            begins[i].store(next[i].first, std::memory_order_relaxed);
            ends[i].store(next[i].second, std::memory_order_relaxed);
        }
        num_spans.store(static_cast<u32>(count), std::memory_order_relaxed);
        sequence.store(start + 2, std::memory_order_release);
    }

    /// Any thread.
    [[nodiscard]] bool Intersects(DAddr begin, DAddr end) const {
        for (;;) {
            const u32 before = sequence.load(std::memory_order_acquire);
            if ((before & 1) != 0) {
                continue;
            }
            bool hit = false;
            const u32 count = (std::min)(num_spans.load(std::memory_order_relaxed),
                                         static_cast<u32>(MaxSpans));
            for (u32 i = 0; i < count; ++i) {
                hit |= begins[i].load(std::memory_order_relaxed) < end &&
                       begin < ends[i].load(std::memory_order_relaxed);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (sequence.load(std::memory_order_relaxed) == before) {
                return hit;
            }
        }
    }

private:
    std::atomic<u32> sequence{};
    std::atomic<u32> num_spans{};
    std::array<std::atomic<u64>, MaxSpans> begins{};
    std::array<std::atomic<u64>, MaxSpans> ends{};
};

inline HeaderWatch g_header_watch;
inline std::atomic<u64> g_cpu_header_breaks{}; ///< PERF-70 breaks, for the per-second line

/// Any thread applying a guest CPU write to [begin, begin + size) of device memory.
inline void NoteCpuWrite(DAddr begin, u64 size) {
    if (PerfCpuHeaders() && Enabled() && g_header_watch.Intersects(begin, begin + size)) {
        g_cpu_header_breaks.fetch_add(1, std::memory_order_relaxed);
        Break(Reason::TextureHeaders);
    }
}

/// PERF-28, DUFOLIUM_PERF_FAST_DRAW_VERTEX_BASE=1, read once: vertex_id_base (0x446) no longer ends
/// draw reuse (Dufolium reads it nowhere: draws take their base vertex from
/// global_base_vertex_index, already a draw parameter), and a delta holds up to 64 constant buffer
/// data ranges instead of 16 before it overflows.
[[nodiscard]] inline bool PerfVertexBase() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_VERTEX_BASE");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// PERF-49, DUFOLIUM_PERF_FAST_DRAW_REGCOUNT (default on, =0 off), read once:
/// writes to a shader stage's register
/// count (pipelines[i].register_count, e.g. 0x853 for stage 5) keep draw reuse. Nothing reads the
/// guest register count: host shaders are compiled from the program, which a change of offset
/// still breaks on.
[[nodiscard]] inline bool PerfRegCount() {
    static const bool on = [] {
        // Default on (old speed list SPJ-1, frames over 100 ms 18 vs 31); =0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_REGCOUNT");
        const bool result = value == nullptr || value[0] != '0';
        if (result) {
            // Use count (60 s switch use line): register count writes that kept reuse.
            Common::SwitchUse::Arm(Common::SwitchUse::Id::FastDrawRegCount);
        }
        return result;
    }();
    return on;
}
inline u64 g_regcount_kept{};

/// PERF-31, DUFOLIUM_PERF_FAST_DRAW_MORE (default on, =0 off), read once:
/// two more writes keep draw reuse.
/// - clear_report_value (0x54c, a counter reset): it changes only the query cache's counters,
///   and every draw, delta or full, enables the samples counter again (CounterEnable after both
///   paths in RasterizerVulkan::PrepareDraw).
/// - A vertex stream's stride (bits 0-11 of its first word, 0x700 + 4n) when the stride is dynamic
///   state (extended dynamic state: not in the pipeline key) and nothing else in the word changes:
///   the write raises the stream's VertexBuffer dirty flag, and the delta path binds vertex buffers
///   again from the registers with their strides.
[[nodiscard]] inline bool PerfMore() {
    static const bool on = [] {
        // Default on (old speed list SPJ-1, frames over 100 ms 18 vs 31); =0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_MORE");
        const bool result = value == nullptr || value[0] != '0';
        if (result) {
            // Use count (60 s switch use line): counter resets and stride writes that kept reuse.
            Common::SwitchUse::Arm(Common::SwitchUse::Id::FastDrawMore);
        }
        return result;
    }();
    return on;
}
/// Set by the Vulkan pipeline cache: vertex strides are dynamic state, not pipeline state.
inline bool g_dynamic_vertex_strides{};
/// DUFOLIUM_PERF_FAST_DRAW_TOPOLOGY (default on; it never fired on the tested route;
/// =0 turns it off; read once): a write to topology_override (0x65c)
/// no longer ends draw reuse. The draw reads it at draw time (DrawManager::UpdateTopology), and
/// TakeReusableDraw already resolves in full when the topology differs from the kept draw's.
[[nodiscard]] inline bool PerfTopology() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_TOPOLOGY");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}
inline u64 g_topology_kept{}; ///< topology_override writes that kept reuse (3D engine's thread)
inline u64 g_report_resets_kept{}; ///< PERF-31 counters (the 3D engine's thread)
inline u64 g_strides_kept{};

/// PERF-28 counters for the "Fast draw per second" line (the thread that runs the 3D engine).
inline u64 g_mme_address_kept{};   ///< PERF-28b: macro DMA read address writes that kept reuse
inline u64 g_vertex_base_kept{};   ///< vertex_id_base changes that kept draw reuse
inline u64 g_delta_ranges_extra{}; ///< Ranges past the old 16 a delta held

/// PERF-50, DUFOLIUM_PERF_FAST_DRAW_QUERIES (default on, =0 off), read once:
/// two methods keep draw reuse.
/// - report_semaphore.query (0x6c3) for a counter or timestamp report (not a payload release,
///   which writes guest memory a delta draw's texture handles could read): the query cache
///   records it, and every draw, delta or full, enables the counters again after its dynamic
///   state. A report that ends the render pass still ends reuse (the render pass check).
/// - render_enable.mode (0x556): ShouldExecute runs for every draw, and host conditional rendering
///   is command buffer state (a render pass it ends is caught the same way).
[[nodiscard]] inline bool PerfQueries() {
    static const bool on = [] {
        // Default on (old speed list SPJ-1, frames over 100 ms 18 vs 31); =0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_QUERIES");
        const bool result = value == nullptr || value[0] != '0';
        if (result) {
            // Use count (60 s switch use line): counter reports, their address/payload writes
            // and render enables that kept reuse.
            Common::SwitchUse::Arm(Common::SwitchUse::Id::FastDrawQueries);
        }
        return result;
    }();
    return on;
}
inline u64 g_queries_kept{};
inline u64 g_render_enables_kept{};

/// PERF-51, DUFOLIUM_PERF_FAST_DRAW_ATTRIBS=1, read once: vertex attribute format writes that
/// keep the pipeline key keep draw reuse. Under dynamic vertex input the key holds only each
/// attribute's type class and whether it is constant; buffer, offset, size and order go to
/// vkCmdSetVertexInputEXT, which UpdateDynamicStates runs for delta draws too. A delta draw
/// whose pipeline has no dynamic vertex input resolves in full instead (Delta::vertex_input).
[[nodiscard]] inline bool PerfAttribs() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_FAST_DRAW_ATTRIBS");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
/// Set by the Vulkan pipeline cache: attribute formats are dynamic state.
inline bool g_dynamic_vertex_input{};
inline u64 g_attribs_kept{};

/// Light changes since the last draw that can reach texture handles. Written and read on the
/// thread that runs the 3D engine and the rasterizer (the back, or sole GPU thread).
struct Delta {
    static constexpr size_t MaxWrites = 64;
    /// The bound in use: 16 as before, or 64 with PERF-28. Reaches() walks every range held.
    [[nodiscard]] static u32 Limit() {
        return PerfVertexBase() ? 64U : 16U;
    }

    std::array<u32, 5> binds{}; ///< Constant buffer slots bound per stage
    /// Constant buffer data written, by GPU address (unmapped addresses included)...
    std::array<GPUVAddr, MaxWrites> write_begin{};
    std::array<GPUVAddr, MaxWrites> write_end{};
    u32 num_writes{};
    /// ...and by the device address it landed on.
    std::array<DAddr, MaxWrites> device_begin{};
    std::array<DAddr, MaxWrites> device_end{};
    u32 num_device_writes{};
    /// PERF-51: an attribute format changed (offset, buffer, size): needs dynamic vertex input.
    bool vertex_input{};

    [[nodiscard]] bool Empty() const {
        return num_writes == 0 && (binds[0] | binds[1] | binds[2] | binds[3] | binds[4]) == 0;
    }

    /// Whether data written reaches [address, address + size), whose device memory is spans: at
    /// one of its GPU addresses, or through any GPU address that maps its device memory.
    [[nodiscard]] bool Reaches(GPUVAddr address, u64 size, const DeviceSpans& spans) const {
        for (u32 write = 0; write < num_writes; ++write) {
            if (write_begin[write] < address + size && address < write_end[write]) {
                return true;
            }
        }
        for (u32 write = 0; write < num_device_writes; ++write) {
            if (spans.Intersects(device_begin[write], device_end[write])) {
                return true;
            }
        }
        return false;
    }
};

inline Delta g_delta;

/// Appends [begin, end) to a delta's range list, or extends its last range when that ends at
/// begin. False when the list is full.
inline bool AppendRange(std::array<u64, Delta::MaxWrites>& begins,
                        std::array<u64, Delta::MaxWrites>& ends, u32& count, u64 begin, u64 end) {
    if (count != 0 && ends[count - 1] == begin) {
        ends[count - 1] = end;
        return true;
    }
    if (count == Delta::Limit()) {
        return false;
    }
    if (count >= 16) {
        ++g_delta_ranges_extra; // PERF-28
    }
    begins[count] = begin;
    ends[count] = end;
    ++count;
    return true;
}

inline void NoteBind(size_t stage, u32 slot) {
    if (Enabled()) {
        g_delta.binds[stage] |= 1U << slot;
    }
}

/// Inline constant buffer data written to GPU addresses [begin, end).
inline void NoteConstantData(GPUVAddr begin, GPUVAddr end) {
    if (!Enabled()) {
        return;
    }
    Delta& delta = g_delta;
    if (!AppendRange(delta.write_begin, delta.write_end, delta.num_writes, begin, end)) {
        Break(Reason::DeltaOverflow);
    }
}

/// The device addresses [begin, end) that inline constant buffer data landed on.
inline void NoteDeviceData(DAddr begin, DAddr end) {
    if (!Enabled()) {
        return;
    }
    Delta& delta = g_delta;
    if (!AppendRange(delta.device_begin, delta.device_end, delta.num_device_writes, begin, end)) {
        Break(Reason::DeltaOverflow);
    }
}

/// DUFOLIUM_CBUF_EQUAL_SKIP=1 (off by default, read once; restart, render): inline constant
/// buffer data that device memory already holds stays out of g_delta, so a game that writes its
/// texture handles again unchanged no longer sends the next draw down the full path ("handle
/// data written"). Equal bytes prove nothing once memory changed under the last full resolve
/// without a delta record (a guest CPU write A -> B, then an upload repeating B), so they count
/// only while no guest CPU write to watched memory, watch change or deferred NCE write happened
/// or is landing since that resolve, and only on watched, not GPU-written pages.
/// Read once at load into a plain global, so the checks below cost one load and a predicted
/// branch while it is off (no guarded static).
inline const bool g_cbuf_equal_skip = [] {
    const char* const value = std::getenv("DUFOLIUM_CBUF_EQUAL_SKIP");
    return value != nullptr && value[0] == '1';
}();

[[nodiscard]] inline bool CbufEqualSkip() {
    return g_cbuf_equal_skip;
}

/// Raised when memory may have changed without a delta record since a full resolve read the
/// texture handles (NoteHandlesRead clears it).
alignas(64) inline std::atomic<bool> g_memory_changed{true};
/// Changes begun and not yet flagged: a write stores its bytes after BeginMemoryChange, and a
/// clear between the two must not lose it.
inline std::atomic<u32> g_changes_landing{};

/// Any thread, before a change that EndMemoryChange flags (guest CPU writes to watched memory,
/// watch changes, deferred NCE writes).
[[gnu::always_inline]] inline void BeginMemoryChange() {
    if (!g_cbuf_equal_skip) [[likely]] {
        return;
    }
    g_changes_landing.fetch_add(1, std::memory_order_relaxed);
    // Visible before the bytes: a comparison that finds them finds the change landing too.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

/// Once the change landed. `changed` false ends a BeginMemoryChange that changed nothing.
[[gnu::always_inline]] inline void EndMemoryChange(bool changed = true) {
    if (!g_cbuf_equal_skip) [[likely]] {
        return;
    }
    if (changed) {
        // Between the bytes and the flag's load, as NoteHandlesRead fences between its clear and
        // the resolve's reads: either this load sees the clear and sets the flag again, or the
        // resolve's reads see the bytes.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!g_memory_changed.load(std::memory_order_relaxed)) {
            g_memory_changed.store(true, std::memory_order_relaxed);
        }
    }
    g_changes_landing.fetch_sub(1, std::memory_order_release);
}

/// The thread that draws, before a full resolve reads the pipeline's texture handles.
[[gnu::always_inline]] inline void NoteHandlesRead() {
    if (!g_cbuf_equal_skip) [[likely]] {
        return;
    }
    g_memory_changed.store(false, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

/// The thread that draws, after comparing data with memory: whether memory still holds what the
/// last full resolve read, apart from writes the delta recorded, wherever writes notify (the
/// caller checks that the pages are watched and no deferred NCE write is queued, after this).
[[nodiscard]] inline bool HandleMemoryUnchanged() {
    std::atomic_thread_fence(std::memory_order_acquire);
    return g_changes_landing.load(std::memory_order_acquire) == 0 &&
           !g_memory_changed.load(std::memory_order_relaxed);
}

/// Use count: equal rewrites kept out of the delta and rewrites compared, logged every 10 s.
inline void CountCbufEqual(bool skipped) {
    static u64 compared{};
    static u64 kept_out{};
    static u64 last_ms{};
    ++compared;
    kept_out += skipped ? 1 : 0;
    const u64 now_ms = static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch())
                                            .count());
    if (last_ms == 0) {
        last_ms = now_ms;
        LOG_INFO(HW_GPU, "DUFOLIUM_CBUF_EQUAL_SKIP=1: equal constant buffer rewrites stay out of "
                         "the fast draw delta");
    }
    if (now_ms - last_ms < 10'000) {
        return;
    }
    LOG_INFO(HW_GPU,
             "DUFOLIUM_CBUF_EQUAL_SKIP in the last 10 s: {} equal constant buffer rewrites kept "
             "out of the delta, of {} compared",
             kept_out, compared);
    compared = 0;
    kept_out = 0;
    last_ms = now_ms;
}

} // namespace VideoCommon::Nx2FastDraw
