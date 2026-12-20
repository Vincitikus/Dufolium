// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <list>
#include <memory>
#include <string>
#include <utility>
#include <fmt/format.h>

#include "common/assert.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/service/nvdrv/nvdata.h"
#include "core/perf_stats.h"
#include "video_core/cdma_pusher.h"
#include "video_core/control/channel_state.h"
#include "video_core/control/scheduler.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/pending_maps.h"
#include "video_core/gpu_split.h"
#include "video_core/gpu_thread.h"
#include "video_core/gpu_timestamp.h"
#include "video_core/switch_use_counter.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_profile.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_notify.h"

namespace Tegra {

struct GPU::Impl {
    explicit Impl(Core::System& system_, bool is_async_, bool use_nvdec_)
        : system{system_}
        , gpu_thread{system_}
        , use_nvdec{use_nvdec_}
        , shader_notify()
        , is_async{is_async_}
    {}

    ~Impl() {
        ReleaseRenderer();
    }

    void ReleaseRenderer() {
        if (CpuReadEarly()) {
            VideoCommon::GpuSplit::Get().SetCpuReadHook(nullptr, nullptr);
        }
        NotifyShutdown();
        // Rasterizer teardown flushes commands and invalidates the bound engine's dirty flags.
        // Keep channels, their scheduler references, and the graphics context alive until then.
        renderer.reset();
    }

    std::shared_ptr<Control::ChannelState> CreateChannel(s32 channel_id) {
        auto channel_state = std::make_shared<Tegra::Control::ChannelState>(channel_id);
        channels.emplace(channel_id, channel_state);
        scheduler.DeclareChannel(channel_state);
        return channel_state;
    }

    void BindChannel(s32 channel_id) {
        if (bound_channel != channel_id) {
            auto it = channels.find(channel_id);
            ASSERT(it != channels.end());
            bound_channel = channel_id;
            current_channel = it->second.get();
            renderer->ReadRasterizer()->BindChannel(*current_channel);
        }
    }

    std::shared_ptr<Control::ChannelState> AllocateChannel() {
        return CreateChannel(new_channel_id++);
    }

    void InitChannel(Control::ChannelState& to_init, u64 program_id) {
        to_init.Init(system, program_id);
        to_init.BindRasterizer(renderer->ReadRasterizer());
        renderer->ReadRasterizer()->InitializeChannel(to_init);
    }

    void InitAddressSpace(Tegra::MemoryManager& memory_manager) {
        memory_manager.BindRasterizer(renderer->ReadRasterizer());
    }

    void ReleaseChannel(Control::ChannelState& to_release) {
        UNIMPLEMENTED();
    }

    /// Binds a renderer to the GPU.
    void BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer_) {
        renderer = std::move(renderer_);
        if (CpuReadEarly()) {
            VideoCommon::GpuSplit::Get().SetCpuReadHook(
                [](void* argument) { static_cast<Impl*>(argument)->TickCpuReads(); }, this);
        }
        system.Host1x().memory_manager.BindInterface(renderer->ReadRasterizer());
        system.Host1x().gmmu_manager.BindRasterizer(renderer->ReadRasterizer());
    }

    /// Flush all current written commands into the host GPU for execution.
    void FlushCommands() {
        renderer->ReadRasterizer()->FlushCommands();
    }

    /// Synchronizes CPU writes with Host GPU memory.
    void InvalidateGPUCache() {
        // DUFOLIUM_GATHER_EMPTY_SKIP (default on; it never fired on the tested route; =0 turns
        // it off): most fences find no
        // CPU write collected. Return before the gather's locks and buffers then.
        static const bool skip_empty = [] {
            const char* const value = std::getenv("DUFOLIUM_GATHER_EMPTY_SKIP");
            const bool on = value == nullptr || value[0] != '0';
            LOG_INFO(HW_GPU, "Empty CPU write gathers skipped: {} (DUFOLIUM_GATHER_EMPTY_SKIP)",
                     on ? "on (default)" : "off (=0)");
            return on;
        }();
        if (skip_empty) {
            static VideoCommon::SwitchUseCounter uses{"Empty gathers (DUFOLIUM_GATHER_EMPTY_SKIP)",
                                                      "gathers skipped"};
            const bool empty = system.NoGPUDirtyMemory();
            uses.Note(empty);
            if (empty) {
                return;
            }
        }
        // DUFOLIUM_PERF_NCE_REPROTECT_LATE=1: pages the guest wrote through NCE are protected
        // again after the caches took the writes, not before. A page only the buffer cache
        // tracks was protected at the gather and unprotected microseconds later when the cache
        // marked it CPU-modified (B167 back: ~3.1% + ~2.7% of samples in mprotect); late, the
        // cache's mark leaves it untracked and the reprotect finds nothing to do.
        static const bool reprotect_late = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_NCE_REPROTECT_LATE");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "NCE written pages protected again after the cache invalidation: {} "
                             "(DUFOLIUM_PERF_NCE_REPROTECT_LATE)",
                     on ? "on" : "off");
            return on;
        }();
        std::vector<std::pair<DAddr, size_t>> deferred_protect;
        std::vector<std::pair<DAddr, u64>> writes;
        {
            // Gathered writes stay pending (ForEachPendingCpuWrite) until they are applied: a
            // download written to guest memory meanwhile on another thread (FinishRead) would
            // otherwise write the GPU's older bytes over them.
            std::scoped_lock lock{applying_writes_mutex};
            std::function<void(PAddr, size_t)> callback_writes(
                [&writes](PAddr address, size_t size) { writes.emplace_back(address, size); });
            system.GatherGPUDirtyMemory(callback_writes,
                                        reprotect_late ? &deferred_protect : nullptr);
            if (!deferred_protect.empty()) {
                // A page with GPU-written buffer data is protected now, as without the switch:
                // the buffer cache may read it at the invalidation, and a
                // download landing on it must not miss a store made before the late protect.
                // Counted: the NCE fast path should not defer writes for such pages (about 0).
                static u64 early_pages{};
                static u64 deferred_pages{};
                static auto log_time = std::chrono::steady_clock::now();
                std::erase_if(deferred_protect, [&](const std::pair<DAddr, size_t>& range) {
                    deferred_pages += range.second >> 12;
                    if (!HasGpuWrittenBuffers(range.first, range.second)) {
                        return false;
                    }
                    early_pages += range.second >> 12;
                    system.ReprotectGatheredPages(std::span(&range, 1));
                    return true;
                });
                if (const auto now = std::chrono::steady_clock::now();
                    now - log_time >= std::chrono::seconds{10}) {
                    log_time = now;
                    LOG_INFO(HW_GPU,
                             "NCE late reprotect: {} of {} written pages held GPU-written buffer "
                             "data and were protected early (about 0)",
                             early_pages, deferred_pages);
                    early_pages = deferred_pages = 0;
                }
            }
            // DUFOLIUM_NCE_REPEAT_LOG=1 (log only): gathers and written pages by where the gather
            // ran, before a submitted command list or inside one (after a semaphore acquire, a
            // cache invalidate method). A change that reports pages written without a fault could
            // only do so before lists; this says how many writes are first seen inside one.
            static const bool gather_log = [] {
                const char* const value = std::getenv("DUFOLIUM_NCE_REPEAT_LOG");
                return value != nullptr && value[0] == '1';
            }();
            if (gather_log) [[unlikely]] {
                static std::array<u64, 2> gathers{}, with_writes{}, pages{};
                static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
                const size_t where = nx2_gather_before_list ? 0 : 1;
                ++gathers[where];
                with_writes[where] += writes.empty() ? 0 : 1;
                for (const auto& [address, size] : writes) {
                    pages[where] += (size + 0xFFF) >> 12;
                }
                if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                    LOG_INFO(HW_GPU,
                             "CPU write gathers in 10 s: before a command list {} ({} with "
                             "writes, {} pages); inside a list {} ({} with writes, {} pages)",
                             gathers[0], with_writes[0], pages[0], gathers[1], with_writes[1],
                             pages[1]);
                    gathers = with_writes = pages = {};
                    next_log = now + std::chrono::seconds{10};
                }
            }
            if (writes.empty()) {
                system.ReprotectGatheredPages(deferred_protect);
                return;
            }
            applying_writes.push_back(&writes);
        }
        // Also if OnCacheInvalidations throws: ForEachPendingCpuWrite must not reach `writes`
        // once it is gone.
        SCOPE_EXIT {
            std::scoped_lock lock{applying_writes_mutex};
            std::erase(applying_writes, &writes);
        };
        // Also if OnCacheInvalidations throws: pages still tracked must fault again.
        SCOPE_EXIT {
            system.ReprotectGatheredPages(deferred_protect);
        };
        renderer->ReadRasterizer()->OnCacheInvalidations(writes);
    }

    void ForEachPendingCpuWrite(const std::function<void(DAddr, size_t)>& callback) {
        std::scoped_lock lock{applying_writes_mutex};
        for (auto& manager : system.GetGPUDirtyMemoryManager()) {
            manager.ForEachPending(callback);
        }
        for (const auto* writes : applying_writes) {
            for (const auto& [address, size] : *writes) {
                callback(address, size);
            }
        }
    }

    /// Signal the ending of command list.
    void OnCommandListEnd() {
        renderer->ReadRasterizer()->ReleaseFences(false);
        Settings::UpdateGPUAccuracy();
    }

    /// Request a host GPU memory flush from the CPU.
    template <typename Func>
    [[nodiscard]] u64 RequestSyncOperation(Func&& action, bool cpu_read = false) {
        std::unique_lock lck{sync_request_mutex};
        const u64 fence = ++last_sync_fence;
        sync_requests.push_back(SyncRequest{std::function<void()>(std::forward<Func>(action)),
                                            cpu_read});
        cpu_read_first.store(sync_requests.front().cpu_read, std::memory_order_seq_cst);
        return fence;
    }

    /// DUFOLIUM_PERF_CPU_READ_EARLY=1: a guest CPU read of
    /// GPU-written memory has its flush run by the split's back at its next entry boundary, not
    /// after every command list the front still has and everything it handed the back. The guest
    /// synchronized with the work it reads before reading, and every signal it can see runs on the
    /// back after the work before it, so the back may run it there, as it runs TickWork after
    /// draws. Only CPU reads at the head of the requests run early: the first other request (a
    /// WaitForIdle, a composite) stops them, so nothing returns before the work queued ahead of it.
    static bool CpuReadEarly() {
        static const bool on = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_CPU_READ_EARLY");
            const bool enabled = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Perf CPU read flushes early on the back: {} "
                             "(DUFOLIUM_PERF_CPU_READ_EARLY)",
                     enabled ? "on" : "off");
            return enabled;
        }();
        return on;
    }

    /// The split's back (MaybeCpuReadTick): runs the CPU reads' flushes at the head of the
    /// requests.
    void TickCpuReads() {
        if (cpu_read_first.load(std::memory_order_seq_cst)) {
            TickWork(true);
        }
    }

    /// Obtains current flush request fence id.
    [[nodiscard]] u64 CurrentSyncRequestFence() const {
        return current_sync_fence.load(std::memory_order_relaxed);
    }

    void WaitForSyncOperation(const u64 fence) {
        std::unique_lock lck{sync_request_mutex};
        sync_request_cv.wait(lck, [this, fence] { return CurrentSyncRequestFence() >= fence; });
    }

    void WaitForIdle() {
        const u64 fence = RequestSyncOperation([] {});
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(fence);
    }

    /// Tick pending requests within the GPU.
    void TickWork(bool cpu_reads_only = false) {
        // DUFOLIUM_PERF_TICK_EARLY_OUT=1 (PERF-46): this runs every
        // draw; with every requested operation done there is nothing to take the lock for. A
        // request made right after this check is ticked by the next call, as when it came right
        // after the loop below.
        static const bool early_out = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_TICK_EARLY_OUT");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Perf GPU tick work early out: {} (DUFOLIUM_PERF_TICK_EARLY_OUT)",
                     on ? "on" : "off");
            return on;
        }();
        if (early_out && last_sync_fence.load(std::memory_order_acquire) ==
                             current_sync_fence.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock lck{sync_request_mutex};
        while (!sync_requests.empty() && (!cpu_reads_only || sync_requests.front().cpu_read)) {
            auto request = std::move(sync_requests.front().action);
            sync_requests.pop_front();
            cpu_read_first.store(!sync_requests.empty() && sync_requests.front().cpu_read,
                                 std::memory_order_seq_cst);
            sync_request_mutex.unlock();
            VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::TickWork);
            request();
            current_sync_fence.fetch_add(1, std::memory_order_release);
            sync_request_mutex.lock();
            sync_request_cv.notify_all();
        }
    }

    [[nodiscard]] u64 GetTicks() const {
        return ReadGpuTimestamp(system.CoreTiming(), g_nx2_ampere.load(std::memory_order_relaxed),
                                Settings::values.gpu_clock.GetValue(),
                                ampere_anchor.load(std::memory_order_relaxed));
    }

    void RendererFrameEndNotify() {
        ampere_anchor.store(
            AmpereAnchor::At(static_cast<u64>(system.CoreTiming().GetGlobalTimeNs().count()),
                             Settings::values.gpu_clock.GetValue()),
            std::memory_order_relaxed);
        system.GetPerfStats().EndGameFrame();
    }

    /// Performs any additional setup necessary in order to begin GPU emulation.
    /// This can be used to launch any necessary threads and register any necessary
    /// core timing events.
    void Start() {
        Settings::UpdateGPUAccuracy();
        gpu_thread.StartThread(*renderer, renderer->Context(), scheduler);
        std::scoped_lock lock{VideoCore::g_cpu_side_stall_mutex};
        VideoCore::g_cpu_side_stall_handler = [this](u64 seconds) { OnCpuSideStall(seconds); };
    }

    /// The host GPU finished everything and nothing new came while the guest waits (T-134 froze
    /// at a loading screen with two guest cores spinning). Logs what the guest waits on, then
    /// commits any fence work held for a next fence that never came.
    void OnCpuSideStall(u64 seconds) {
        const auto& syncpoints = system.Host1x().GetSyncpointManager();
        std::string behind;
        for (u32 id = 0; id < Tegra::Host1x::SyncpointManager::NUM_MAX_SYNCPOINTS; ++id) {
            const u32 guest = syncpoints.GetGuestSyncpointValue(id);
            const u32 host = syncpoints.GetHostSyncpointValue(id);
            if (guest != host) {
                behind += fmt::format(" {}:{}/{}", id, host, guest);
            }
        }
        const auto fences = gpu_thread.CommandFences();
        const bool front_idle = fences && fences->first == fences->second;
        std::string idle_cores;
        for (std::size_t core = 0; core < Core::Hardware::NUM_CPU_CORES; ++core) {
            if (!system.Kernel().PhysicalCore(core).RequestStallSample()) {
                idle_cores += fmt::format(" {}", core);
            }
        }
        LOG_WARNING(HW_GPU,
                    "CPU-side stall for {} s: syncpoints behind (id:host/guest):{}; GPU thread "
                    "commands {} pushed, {} done; pending channels {}; idle guest cores:{}; {}",
                    seconds, behind.empty() ? " none" : behind, fences ? fences->first : 0,
                    fences ? fences->second : 0, scheduler.HasPendingChannelsAnyThread(),
                    idle_cores.empty() ? " none" : idle_cores,
                    front_idle ? "kicked an empty fence" : "GPU thread busy, no kick");
        if (front_idle) {
            VideoCommon::Nx2Profile::CountSiteHere(0, std::source_location::current(), "fence from"); // PERF-29
            gpu_thread.Run([this] { renderer->ReadRasterizer()->SignalFence([] {}); }, is_async);
            gpu_thread.TickGPU(is_async);
        }
    }

    void NotifyShutdown() {
        {
            std::scoped_lock lock{VideoCore::g_cpu_side_stall_mutex};
            VideoCore::g_cpu_side_stall_handler = nullptr;
        }
        gpu_thread.NotifyShutdown();
        std::unique_lock lk{sync_mutex};
        shutting_down.store(true, std::memory_order::relaxed);
        sync_cv.notify_all();
    }

    /// Obtain the CPU Context
    void ObtainContext() {
        if (!cpu_context) {
            cpu_context = renderer->GetRenderWindow().CreateSharedContext();
        }
        cpu_context->MakeCurrent();
    }

    /// Release the CPU Context
    void ReleaseContext() {
        cpu_context->DoneCurrent();
    }

    /// Push GPU command entries to be processed
    void PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
        gpu_thread.SubmitList(channel, std::move(entries), is_async);
    }

    void RunInOrder(std::function<void()>&& func) {
        gpu_thread.Run(std::move(func), is_async);
    }

    void MapInOrder(GPUVAddr gpu_addr, u64 size, std::function<void()>&& func) {
        const u64 id = pending_maps.Add(gpu_addr, size);
        gpu_thread.Run(
            [this, id, func = std::move(func)] {
                func();
                pending_maps.Remove(id);
            },
            is_async, true);
    }

    bool IsMapPending(GPUVAddr gpu_addr, u64 size) const {
        return pending_maps.Overlaps(gpu_addr, size);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    void FlushRegion(DAddr addr, u64 size) {
        gpu_thread.FlushRegion(addr, size, is_async);
    }

    VideoCore::RasterizerDownloadArea OnCPURead(DAddr addr, u64 size) {
        auto raster_area = renderer->ReadRasterizer()->GetFlushArea(addr, size);
        if (raster_area.preemtive) {
            return raster_area;
        }
        raster_area.preemtive = true;
        // A guest CPU read of GPU-written memory (reactive flushing): count them, they decide
        // whether buffer data must be copied back at every fence (DUFOLIUM_BUFFER_DOWNLOADS).
        if (static std::atomic<u64> reads{}; (reads.fetch_add(1, std::memory_order_relaxed) & 63) == 0) {
            LOG_INFO(HW_GPU, "CPU read of GPU-written memory [{:#x}, {:#x}) ({} so far)",
                     raster_area.start_address, raster_area.end_address,
                     reads.load(std::memory_order_relaxed));
        }
        namespace AsyncReadback = VideoCore::AsyncReadback;
        const u64 request = AsyncReadback::Now();
        const u64 area_size = raster_area.end_address - raster_area.start_address;
        // In flight: an earlier read's downloads cover the area, only FinishRead is left.
        if (!raster_area.in_flight) {
            const bool early = CpuReadEarly() && VideoCommon::GpuSplit::Get().Active();
            const u64 fence = RequestSyncOperation(
                [this, raster_area, area_size]() {
                    const u64 start = AsyncReadback::Now();
                    // Apply collected guest writes before downloading GPU data over guest memory.
                    InvalidateGPUCache();
                    renderer->ReadRasterizer()->FlushRegionForRead(raster_area.start_address,
                                                                   area_size);
                    AsyncReadback::Add(AsyncReadback::g_counters.flush_ns,
                                       AsyncReadback::Now() - start);
                },
                early);
            if (early) {
                VideoCommon::GpuSplit::Get().RequestCpuReadTick();
            }
            // The tick through the GPU thread's queue stays: it serves the request when the split
            // is off, stopping or restarting.
            gpu_thread.TickGPU(is_async);
            WaitForSyncOperation(fence);
        }
        // The GPU thread submitted the downloads without waiting for the host GPU: this thread
        // waits for them and writes them to guest memory, while the GPU thread goes on.
        AsyncReadback::t_reading = true;
        renderer->ReadRasterizer()->FinishRead(raster_area.start_address, area_size);
        AsyncReadback::t_reading = false;
        AsyncReadback::CountRead(raster_area.in_flight ? AsyncReadback::Read::InFlight
                                                       : AsyncReadback::Read::Async,
                                 AsyncReadback::Now() - request);
        if (VideoCommon::Nx2Profile::Enabled()) {
            AsyncReadback::MaybeReport();
        }
        return raster_area;
    }

    /// Notify rasterizer that any caches of the specified region should be invalidated
    void InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
        if (preserve_gpu_writes) {
            VideoCore::RasterizerInterface* rasterizer = renderer->ReadRasterizer();
            if (!rasterizer->TryCacheInvalidation(addr, size)) {
                const auto start = std::chrono::steady_clock::now();
                const u64 fence = RequestSyncOperation([rasterizer, addr, size] {
                    // As a read's flush does: marks the pages Preflushable where the buffer cache
                    // copies them back at fences, so the next fault here need not wait.
                    (void)rasterizer->GetFlushArea(addr, size);
                    rasterizer->FlushRegion(addr, size, VideoCommon::CacheType::BufferCache);
                    rasterizer->OnCacheInvalidation(addr, size);
                });
                gpu_thread.TickGPU(is_async);
                WaitForSyncOperation(fence);
                // How often a CPU write to GPU-written memory waits for the GPU thread, and for
                // how long: logged every 2 s.
                static std::atomic<u64> waits{};
                static std::atomic<u64> wait_us{};
                static std::atomic<s64> last_log{};
                waits.fetch_add(1, std::memory_order_relaxed);
                const auto end = std::chrono::steady_clock::now();
                wait_us.fetch_add(static_cast<u64>(
                                      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
                                          .count()),
                                  std::memory_order_relaxed);
                const s64 now_s = std::chrono::duration_cast<std::chrono::seconds>(
                                      end.time_since_epoch()).count();
                s64 last = last_log.load(std::memory_order_relaxed);
                if (now_s - last >= 2 &&
                    last_log.compare_exchange_strong(last, now_s, std::memory_order_relaxed)) {
                    LOG_INFO(HW_GPU, "CPU writes to GPU-written memory: {} waited for the GPU "
                             "thread, {} us total",
                             waits.exchange(0, std::memory_order_relaxed),
                             wait_us.exchange(0, std::memory_order_relaxed));
                }
            }
            return;
        }
        gpu_thread.InvalidateRegion(addr, size);
    }

    bool OnCPUWrite(DAddr addr, u64 size) {
        return renderer->ReadRasterizer()->OnCPUWrite(addr, size);
    }

    bool OnCPUWriteSpeculative(DAddr addr, u64 size) {
        return renderer->ReadRasterizer()->OnCPUWriteSpeculative(addr, size);
    }

    bool HasGpuWrittenBuffers(DAddr addr, u64 size) {
        return renderer->ReadRasterizer()->MayHoldGpuWrittenBuffers(addr, size);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed and invalidated
    void FlushAndInvalidateRegion(DAddr addr, u64 size) {
        gpu_thread.FlushAndInvalidateRegion(addr, size, is_async);
    }

    void RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers, std::vector<Service::Nvidia::NvFence>&& fences) {
        const size_t num_fences{fences.size()};
        size_t current_request_counter{};
        if (num_fences != 0) {
            std::unique_lock<std::mutex> lk(request_swap_mutex);
            if (free_swap_counters.empty()) {
                current_request_counter = request_swap_counters.size();
                request_swap_counters.emplace_back(num_fences);
            } else {
                current_request_counter = free_swap_counters.front();
                request_swap_counters[current_request_counter] = num_fences;
                free_swap_counters.pop_front();
            }
        }
        pending_composite_fence = RequestSyncOperation(
            [this, current_request_counter, num_fences, composite_layers = std::move(layers),
             composite_fences = std::move(fences)] {
                if (num_fences == 0) {
                    renderer->Composite(composite_layers);
                    return;
                }
                auto& syncpoint_manager = system.Host1x().GetSyncpointManager();
                const auto executer = [this, current_request_counter, composite_layers]() {
                    {
                        std::unique_lock<std::mutex> lk(request_swap_mutex);
                        if (--request_swap_counters[current_request_counter] != 0) {
                            return;
                        }
                        free_swap_counters.push_back(current_request_counter);
                    }
                    renderer->Composite(composite_layers);
                };
                for (size_t i = 0; i < num_fences; i++) {
                    syncpoint_manager.RegisterGuestAction(composite_fences[i].id,
                                                          composite_fences[i].value, executer);
                }
            });
        gpu_thread.TickGPU(is_async);
    }

    void WaitForComposite() {
        const u64 fence = pending_composite_fence;
        if (fence == 0) {
            return;
        }
        pending_composite_fence = 0;
        if (shutting_down.load(std::memory_order_relaxed)) {
            return;
        }
        WaitForSyncOperation(fence);
    }

    std::vector<u8> GetAppletCaptureBuffer() {
        std::vector<u8> out;

        const auto wait_fence =
            RequestSyncOperation([&] { out = renderer->GetAppletCaptureBuffer(); });
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(wait_fence);

        return out;
    }

    Core::System& system;

    // Destruction of thread must be done before all (non trivial)
    // previous members has been destroyed
    VideoCommon::GPUThread::ThreadManager gpu_thread;

    std::unique_ptr<VideoCore::RendererBase> renderer;
    const bool use_nvdec;

    s32 new_channel_id{1};
    /// Shader build notifier
    VideoCore::ShaderNotify shader_notify;
    /// When true, we are about to shut down emulation session, so terminate outstanding tasks
    std::atomic_bool shutting_down{};

    std::array<std::atomic<u32>, Service::Nvidia::MaxSyncPoints> syncpoints{};

    std::array<std::list<u32>, Service::Nvidia::MaxSyncPoints> syncpt_interrupts;

    std::mutex sync_mutex;
    std::mutex device_mutex;

    std::condition_variable sync_cv;

    struct SyncRequest {
        std::function<void()> action;
        bool cpu_read; ///< A guest CPU read's flush (DUFOLIUM_PERF_CPU_READ_EARLY)
    };
    std::list<SyncRequest> sync_requests;
    std::atomic<bool> cpu_read_first{};
    std::atomic<u64> current_sync_fence{};
    std::atomic<AmpereAnchor> ampere_anchor{};
    std::atomic<u64> last_sync_fence{};

    VideoCommon::PendingMaps pending_maps;
    std::mutex sync_request_mutex;
    std::condition_variable sync_request_cv;

    /// InvalidateGPUCache: the writes it gathered and is applying, on each thread doing so.
    std::vector<const std::vector<std::pair<DAddr, u64>>*> applying_writes;
    std::mutex applying_writes_mutex;

    const bool is_async;

    std::unique_ptr<Core::Frontend::GraphicsContext> cpu_context;

    Tegra::Control::Scheduler scheduler;
    ::Common::unordered_map<s32, std::shared_ptr<Tegra::Control::ChannelState>> channels;
    Tegra::Control::ChannelState* current_channel;
    s32 bound_channel{-1};

    std::deque<size_t> free_swap_counters;
    std::deque<size_t> request_swap_counters;
    std::mutex request_swap_mutex;
    u64 pending_composite_fence{};
};

GPU::GPU(Core::System& system, bool is_async, bool use_nvdec)
    : impl{std::make_unique<Impl>(system, is_async, use_nvdec)}
{}

GPU::~GPU() {
    // The fence thread joined by the renderer's teardown can still call GetTicks through impl,
    // and unique_ptr clears impl before ~Impl runs.
    impl->ReleaseRenderer();
}

std::shared_ptr<Control::ChannelState> GPU::AllocateChannel() {
    return impl->AllocateChannel();
}

void GPU::InitChannel(Control::ChannelState& to_init, u64 program_id) {
    impl->InitChannel(to_init, program_id);
}

void GPU::BindChannel(s32 channel_id) {
    impl->BindChannel(channel_id);
}

void GPU::ReleaseChannel(Control::ChannelState& to_release) {
    impl->ReleaseChannel(to_release);
}

void GPU::InitAddressSpace(Tegra::MemoryManager& memory_manager) {
    impl->InitAddressSpace(memory_manager);
}

void GPU::BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer) {
    impl->BindRenderer(std::move(renderer));
}

void GPU::FlushCommands() {
    impl->FlushCommands();
}

void GPU::InvalidateGPUCache() {
    impl->InvalidateGPUCache();
}

bool GPU::HasPendingCPUWrites(DAddr addr, u64 size) {
    for (auto& manager : impl->system.GetGPUDirtyMemoryManager()) {
        if (manager.Overlaps(addr, size)) {
            return true;
        }
    }
    return false;
}

void GPU::ForEachPendingCpuWrite(const std::function<void(DAddr, size_t)>& callback) {
    impl->ForEachPendingCpuWrite(callback);
}

void GPU::OnCommandListEnd() {
    impl->OnCommandListEnd();
}

u64 GPU::RequestFlush(DAddr addr, std::size_t size) {
    return impl->RequestSyncOperation([this, addr, size]() {
        impl->renderer->ReadRasterizer()->FlushRegion(addr, size);
    });
}

u64 GPU::RunOnGpuThread(std::function<void()>&& action) {
    return impl->RequestSyncOperation(std::move(action));
}

u64 GPU::CurrentSyncRequestFence() const {
    return impl->CurrentSyncRequestFence();
}

void GPU::WaitForSyncOperation(u64 fence) {
    return impl->WaitForSyncOperation(fence);
}

void GPU::TickWork() {
    impl->TickWork();
}

/// Gets a mutable reference to the Host1x interface
Host1x::Host1x& GPU::Host1x() {
    return impl->system.Host1x();
}

/// Gets an immutable reference to the Host1x interface.
const Host1x::Host1x& GPU::Host1x() const {
    return impl->system.Host1x();
}

Engines::Maxwell3D& GPU::Maxwell3D() {
    return impl->current_channel->payload->maxwell_3d;
}

const Engines::Maxwell3D& GPU::Maxwell3D() const {
    return impl->current_channel->payload->maxwell_3d;
}

Engines::KeplerCompute& GPU::KeplerCompute() {
    return impl->current_channel->payload->kepler_compute;
}

const Engines::KeplerCompute& GPU::KeplerCompute() const {
    return impl->current_channel->payload->kepler_compute;
}

Tegra::DmaPusher& GPU::DmaPusher() {
    return impl->current_channel->payload->dma_pusher;
}

const Tegra::DmaPusher& GPU::DmaPusher() const {
    return impl->current_channel->payload->dma_pusher;
}

VideoCore::RendererBase& GPU::Renderer() {
    return *impl->renderer;
}

const VideoCore::RendererBase& GPU::Renderer() const {
    return *impl->renderer;
}

VideoCore::ShaderNotify& GPU::ShaderNotify() {
    return impl->shader_notify;
}

const VideoCore::ShaderNotify& GPU::ShaderNotify() const {
    return impl->shader_notify;
}

void GPU::RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers,
                           std::vector<Service::Nvidia::NvFence>&& fences) {
    impl->RequestComposite(std::move(layers), std::move(fences));
}

void GPU::WaitForComposite() {
    impl->WaitForComposite();
}

std::vector<u8> GPU::GetAppletCaptureBuffer() {
    return impl->GetAppletCaptureBuffer();
}

u64 GPU::GetTicks() const {
    return impl->GetTicks();
}

bool GPU::IsAsync() const {
    return impl->is_async;
}

bool GPU::HasSuspendedChannels() const {
    return impl->scheduler.HasPendingChannelsAnyThread();
}

bool GPU::UseNvdec() const {
    return impl->use_nvdec;
}

void GPU::RendererFrameEndNotify() {
    impl->RendererFrameEndNotify();
}

void GPU::Start() {
    impl->Start();
}

void GPU::NotifyShutdown() {
    impl->NotifyShutdown();
}

void GPU::WaitForIdle() {
    impl->WaitForIdle();
}

void GPU::ObtainContext() {
    impl->ObtainContext();
}

void GPU::ReleaseContext() {
    impl->ReleaseContext();
}

void GPU::PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
    impl->PushGPUEntries(channel, std::move(entries));
}

VideoCore::RasterizerDownloadArea GPU::OnCPURead(PAddr addr, u64 size) {
    return impl->OnCPURead(addr, size);
}

void GPU::FlushRegion(DAddr addr, u64 size) {
    impl->FlushRegion(addr, size);
}

void GPU::RunInOrder(std::function<void()>&& func) {
    impl->RunInOrder(std::move(func));
}

void GPU::MapInOrder(GPUVAddr gpu_addr, u64 size, std::function<void()>&& func) {
    impl->MapInOrder(gpu_addr, size, std::move(func));
}

bool GPU::IsMapPending(GPUVAddr gpu_addr, u64 size) const {
    return impl->IsMapPending(gpu_addr, size);
}

void GPU::InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
    impl->InvalidateRegion(addr, size, preserve_gpu_writes);
}

bool GPU::OnCPUWrite(DAddr addr, u64 size) {
    return impl->OnCPUWrite(addr, size);
}

bool GPU::OnCPUWriteSpeculative(DAddr addr, u64 size) {
    return impl->OnCPUWriteSpeculative(addr, size);
}

bool GPU::TryInvalidateRegionNow(DAddr addr, u64 size) {
    return impl->renderer->ReadRasterizer()->TryCacheInvalidation(addr, size);
}

bool GPU::HasGpuWrittenBuffers(DAddr addr, u64 size) {
    return impl->HasGpuWrittenBuffers(addr, size);
}

void GPU::FlushAndInvalidateRegion(DAddr addr, u64 size) {
    impl->FlushAndInvalidateRegion(addr, size);
}

} // namespace Tegra

namespace VideoCore {

bool MayHoldGpuWrites(DAddr addr, u64 size) {
    return !Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
           Tegra::Nx2MayBeGpuWritten(addr, size);
}

} // namespace VideoCore
