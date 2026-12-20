// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <span>
#include <type_traits>

#include "common/common_types.h"
#include "common/hot_switch.h"
#include "core/device_memory_manager.h"
#include "video_core/nx2_profile.h"

namespace VideoCommon {

/// What a buffer cache runtime offers for stream uniform reuse.
///  - StreamUniformRef: a small trivially copyable description of one stream allocation (the
///    host buffer, its offset and whatever else the runtime needs to add it to a descriptor
///    payload again, e.g. the device address of the descriptor buffer path).
///  - LastStreamUniformRef(): the allocation made by the latest BindMappedUniformBuffer call.
///  - RebindStreamUniform(ref, size): adds `ref` to the descriptor payload exactly as
///    BindMappedUniformBuffer added the allocation the first time.
template <class R>
concept StreamUniformReusable = requires(R& runtime, u32 size) {
    typename R::StreamUniformRef;
    requires std::is_trivially_copyable_v<typename R::StreamUniformRef>;
    { runtime.LastStreamUniformRef() } -> std::same_as<typename R::StreamUniformRef>;
    runtime.RebindStreamUniform(runtime.LastStreamUniformRef(), size);
    { runtime.CurrentTick() } -> std::convertible_to<u64>;
};

/// DUFOLIUM_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
[[nodiscard]] inline bool UniformStreamReuseEnabled() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_UBOREUSE");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

/// DUFOLIUM_BIND_TIMING=1: where the small uniform binds' time goes, in counter ticks (one
/// thread: the GPU back thread). BufferCache logs and resets it every 10 s.
struct UniformReuseTiming {
    u64 compare_ticks{}; ///< reading guest memory and comparing with the slot's last bytes
    u64 copy_ticks{};    ///< allocating a stream copy and filling it
    u64 binds{};
    u64 rebinds{};       ///< the previous stream copy bound again
    u64 in_place{};      ///< compared without the scratch copy (DUFOLIUM_PERF_UBO_COMPARE_IN_PLACE)
    u64 bytes{};
};
[[nodiscard]] inline UniformReuseTiming& UniformReuseTimingState() noexcept {
    static UniformReuseTiming timing;
    return timing;
}
[[nodiscard]] inline bool UniformReuseTimingOn() noexcept {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_BIND_TIMING");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
[[nodiscard]] inline u64 UniformReuseTicks() noexcept {
#if defined(__aarch64__)
    u64 value;
    asm volatile("mrs %0, cntvct_el0" : "=r"(value));
    return value;
#else
    return 0;
#endif
}

template <class Ref>
class UniformStreamReuse {
public:
    static constexpr u32 MaxBytes = 4096; // BufferCache's DEFAULT_SKIP_CACHE_SIZE
    static constexpr size_t NumStages = 5;
    static constexpr size_t NumSlots = 18; // Maxwell constant buffers per stage

    struct Slot {
        Ref ref{};
        u64 tick{};
        u32 size{}; // 0: nothing streamed yet
        std::array<u8, MaxBytes> bytes{};
    };

    void Reset() noexcept {
        for (auto& stage : slots) {
            for (Slot& slot : stage) {
                slot.size = 0;
                slot.tick = 0;
            }
        }
    }

    std::array<std::array<Slot, NumSlots>, NumStages> slots{};
    std::array<u8, MaxBytes> scratch{};
};

template <class Ref>
[[nodiscard]] inline UniformStreamReuse<Ref>& UniformStreamReuseState() noexcept {
    static UniformStreamReuse<Ref> state;
    return state;
}

/// Forgets every slot. Call it when a buffer cache (and so its runtime, scheduler and stream
/// buffer) is created: ticks restart with a new scheduler and the old references are dead.
template <class Runtime>
inline void ResetUniformStreamReuse() noexcept {
    if constexpr (StreamUniformReusable<Runtime>) {
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().Reset();
    }
}

/// Binds the small uniform buffer at `device_addr` for (stage, cbuf `index`) through the stream
/// buffer, reusing the slot's previous allocation when the bytes and the command buffer are the
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it
/// the classic way.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(Runtime& runtime, DeviceMemory& device_memory,
                                           size_t stage, u32 index, u32 binding_index,
                                           u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    Reuse& reuse = UniformStreamReuseState<typename Runtime::StreamUniformRef>();
    typename Reuse::Slot& slot = reuse.slots[stage][index];
    u8* const scratch = reuse.scratch.data();
    const bool timing = UniformReuseTimingOn();
    auto& times = UniformReuseTimingState();
    const u64 compare_start = timing ? UniformReuseTicks() : 0;
    if (timing) {
        ++times.binds;
        times.bytes += size;
    }
    // DUFOLIUM_PERF_UBO_COMPARE_IN_PLACE (hot, cpu): compare guest memory with the slot's last
    // bytes where it lies, when the range is one host-contiguous run, instead of copying it to
    // scratch first. A change is copied into the slot, and the stream copy filled from the slot,
    // so the bytes bound are always the ones the slot keeps.
    if (Common::HotSwitch::On(Common::HotSwitch::Id::UboCompareInPlace)) {
        const u8* const source = device_memory.template GetPointer<u8>(device_addr);
        if (source != nullptr &&
            device_memory.template GetPointer<u8>(device_addr + size - 1) == source + size - 1) {
            Common::HotSwitch::Used(Common::HotSwitch::Id::UboCompareInPlace);
            const bool same = slot.size == size && std::memcmp(slot.bytes.data(), source, size) == 0;
            if (timing) {
                ++times.in_place;
            }
            if (same && slot.tick == runtime.CurrentTick()) {
                runtime.RebindStreamUniform(slot.ref, size);
                if (timing) {
                    times.compare_ticks += UniformReuseTicks() - compare_start;
                    ++times.rebinds;
                }
                Nx2Profile::CountSite("ubo small reused", 0, size); // PERF-25
                return true;
            }
            if (!same) {
                std::memcpy(slot.bytes.data(), source, size);
                slot.size = size;
            }
            const u64 copy_start = timing ? UniformReuseTicks() : 0;
            if (timing) {
                times.compare_ticks += copy_start - compare_start;
            }
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            std::memcpy(span.data(), slot.bytes.data(), size);
            slot.ref = runtime.LastStreamUniformRef();
            slot.tick = runtime.CurrentTick();
            if (timing) {
                times.copy_ticks += UniformReuseTicks() - copy_start;
            }
            return true;
        }
    }
    device_memory.ReadBlockUnsafe(device_addr, scratch, size);
    const bool same_bytes =
        slot.size == size && std::memcmp(slot.bytes.data(), scratch, size) == 0;
    if (same_bytes && slot.tick == runtime.CurrentTick()) {
        runtime.RebindStreamUniform(slot.ref, size);
        if (timing) {
            times.compare_ticks += UniformReuseTicks() - compare_start;
            ++times.rebinds;
        }
        Nx2Profile::CountSite("ubo small reused", 0, size); // PERF-25
        return true;
    }
    const u64 copy_start = timing ? UniformReuseTicks() : 0;
    if (timing) {
        times.compare_ticks += copy_start - compare_start;
    }
    Nx2Profile::CountSite(same_bytes ? "ubo small copied (same bytes, new submission)"
                                     : "ubo small copied (changed)",
                          0, size);
    const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
    std::memcpy(span.data(), scratch, size);
    slot.ref = runtime.LastStreamUniformRef();
    // After the allocation: the tick the stream region is tagged with is the one current now.
    slot.tick = runtime.CurrentTick();
    if (!same_bytes) {
        slot.size = size;
        std::memcpy(slot.bytes.data(), scratch, size);
    }
    if (timing) {
        times.copy_ticks += UniformReuseTicks() - copy_start;
    }
    return true;
}

} // namespace VideoCommon
