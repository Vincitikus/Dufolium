// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <boost/icl/interval_set.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "common/scope_exit.h"
#include "common/settings.h"

#include <sys/random.h>

// FreeBSD
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
// Solaris 11 and illumos
#ifndef MAP_ALIGNED_SUPER
#define MAP_ALIGNED_SUPER 0
#endif
// macOS
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/div_ceil.h"
#include "common/free_region_manager.h"
#include "common/host_memory.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/protect_time.h"

#if __ANDROID_API__ < 30
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
static int memfd_create(const char* name, unsigned int flags) {
    return syscall(__NR_memfd_create, name, flags);
}
#endif

namespace Common {

thread_local HostMemory::AllocationTestControl* HostMemory::allocation_test_control{};

ProcessMappings ReadProcessMappings() {
    ProcessMappings mappings;
    if (std::FILE* const file = std::fopen("/proc/self/maps", "re")) {
        std::array<char, 65536> buffer;
        size_t read;
        while ((read = std::fread(buffer.data(), 1, buffer.size(), file)) > 0) {
            mappings.count += static_cast<u64>(std::count(buffer.data(), buffer.data() + read, '\n'));
        }
        std::fclose(file);
    }
    if (std::FILE* const file = std::fopen("/proc/sys/vm/max_map_count", "re")) {
        unsigned long long limit = 0;
        if (std::fscanf(file, "%llu", &limit) == 1) {
            mappings.limit = limit;
        }
        std::fclose(file);
    }
    return mappings;
}

namespace {

/// The kind of a /proc/self/maps line, from its name (no file paths: files are "file" or "lib").
std::string MapKind(std::string_view name) {
    if (name.empty()) {
        return "anon";
    }
    if (name.starts_with("[anon:") || name.starts_with("[")) {
        const size_t end = name.find(']');
        return std::string{name.substr(0, std::min<size_t>(end == std::string_view::npos ? name.size() : end + 1, 40))};
    }
    if (name.starts_with("/dev/kgsl")) {
        return "kgsl";
    }
    if (name.find("dmabuf") != std::string_view::npos) {
        return "dmabuf";
    }
    if (name.starts_with("/memfd:")) {
        const size_t end = name.find(" (deleted)");
        return std::string{name.substr(0, std::min<size_t>(end == std::string_view::npos ? name.size() : end, 40))};
    }
    if (name.find(".so") != std::string_view::npos) {
        return "lib";
    }
    if (name.starts_with("/dev/ashmem")) {
        return "ashmem";
    }
    return "file";
}

struct KindCensus {
    u64 count{};
    u64 bytes{};
    u64 single_pages{};
    u64 protected_single_pages{}; ///< r-- or --- and one page long
    u64 offset_breaks{}; ///< Next to the previous mapping of this kind, but not in file offset
    u64 longest_alternating{};
    std::array<u64, 4> by_prot{}; ///< ---, r--, rw-, other
};

} // Anonymous namespace

void LogMapsCensus() {
    const auto start = std::chrono::steady_clock::now();
    std::FILE* const file = std::fopen("/proc/self/maps", "re");
    if (file == nullptr) {
        return;
    }
    std::vector<std::pair<std::string, KindCensus>> kinds;
    std::array<u64, 4> by_prot{};
    std::array<u64, 4> by_size{}; ///< 4 KiB, up to 64 KiB, up to 2 MiB, larger
    u64 total = 0;
    std::string previous_kind;
    char previous_prot[5] = {};
    unsigned long long previous_end = 0;
    unsigned long long previous_offset_end = 0;
    u64 alternating = 0;
    std::array<char, 4096> line;
    while (std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr) {
        unsigned long long begin = 0;
        unsigned long long end = 0;
        unsigned long long offset = 0;
        char prot[5] = {};
        int name_at = 0;
        if (std::sscanf(line.data(), "%llx-%llx %4s %llx %*s %*s %n", &begin, &end, prot, &offset,
                        &name_at) < 4) {
            continue;
        }
        std::string_view name{line.data() + (name_at > 0 ? name_at : std::strlen(line.data()))};
        while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) {
            name.remove_suffix(1);
        }
        std::string kind = MapKind(name);
        const size_t prot_index = std::strncmp(prot, "---", 3) == 0   ? 0
                                  : std::strncmp(prot, "r--", 3) == 0 ? 1
                                  : std::strncmp(prot, "rw-", 3) == 0 ? 2
                                                                      : 3;
        const u64 size = end - begin;
        ++total;
        ++by_prot[prot_index];
        ++by_size[size <= 0x1000 ? 0 : size <= 0x10000 ? 1 : size <= 0x200000 ? 2 : 3];
        auto it = std::find_if(kinds.begin(), kinds.end(), [&](const auto& k) { return k.first == kind; });
        if (it == kinds.end()) {
            kinds.emplace_back(kind, KindCensus{});
            it = kinds.end() - 1;
        }
        KindCensus& census = it->second;
        ++census.count;
        census.bytes += size;
        census.single_pages += size <= 0x1000 ? 1 : 0;
        ++census.by_prot[prot_index];
        census.protected_single_pages += size <= 0x1000 && prot_index <= 1 ? 1 : 0;
        const bool adjacent = begin == previous_end && kind == previous_kind;
        census.offset_breaks += adjacent && kind != "anon" && offset != previous_offset_end ? 1 : 0;
        const bool continues = adjacent && std::strncmp(prot, previous_prot, 3) != 0;
        alternating = continues ? alternating + 1 : 1;
        census.longest_alternating = std::max(census.longest_alternating, alternating);
        previous_kind = std::move(kind);
        std::memcpy(previous_prot, prot, sizeof(prot));
        previous_end = end;
        previous_offset_end = offset + size;
    }
    std::fclose(file);
    std::sort(kinds.begin(), kinds.end(),
              [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    LOG_INFO(HW_Memory,
             "Maps census: {} mappings ({:.1f} ms to read); by protection --- {} r-- {} rw- {} "
             "other {}; by size 4 KiB {}, to 64 KiB {}, to 2 MiB {}, larger {} "
             "(DUFOLIUM_MAPS_CENSUS)",
             total, ms, by_prot[0], by_prot[1], by_prot[2], by_prot[3], by_size[0], by_size[1],
             by_size[2], by_size[3]);
    static std::vector<std::pair<std::string, u64>> last_counts;
    std::vector<std::pair<std::string, u64>> counts;
    for (size_t i = 0; i < kinds.size(); ++i) {
        const KindCensus& k = kinds[i].second;
        counts.emplace_back(kinds[i].first, k.count);
        if (i >= 8) {
            continue;
        }
        s64 delta = static_cast<s64>(k.count);
        for (const auto& [name, count] : last_counts) {
            if (name == kinds[i].first) {
                delta -= static_cast<s64>(count);
            }
        }
        LOG_INFO(HW_Memory,
                 "Maps census kind {}: {} mappings ({:+} since the last line), {} MiB, {} single pages "
                 "({} of them r-- or ---), {} offset breaks, longest run of alternating "
                 "protections {}; --- {} r-- {} rw- {} other {}",
                 kinds[i].first, k.count, delta, k.bytes >> 20, k.single_pages, k.protected_single_pages,
                 k.offset_breaks, k.longest_alternating, k.by_prot[0], k.by_prot[1], k.by_prot[2],
                 k.by_prot[3]);
    }
    last_counts = std::move(counts);
    LOG_INFO(HW_Memory,
             "Maps census separate heap: {} resident of {} allowed, {} tracked; {} rebuilds "
             "evicted {} since start. Dropped-image pages kept protected: {} in {} runs",
             g_maps_census.heap_resident.load(), g_maps_census.heap_limit.load(),
             g_maps_census.heap_maps.load(), g_maps_census.heap_rebuilds.load(),
             g_maps_census.heap_evictions.load(), g_maps_census.stale_pages.load(),
             g_maps_census.stale_runs.load());
    {
        static std::array<u64, 5> last_phys{};
        const std::array<u64, 5> phys{g_maps_census.phys_alloc_calls.load(),
                                      g_maps_census.phys_alloc_pages.load(),
                                      g_maps_census.phys_alloc_blocks.load(),
                                      g_maps_census.phys_alloc_single_page_blocks.load(),
                                      g_maps_census.phys_alloc_continuing_blocks.load()};
        LOG_INFO(HW_Memory,
                 "Maps census physical memory allocations since the last line: {} calls, {} pages "
                 "in {} blocks ({} of one page, {} continuing the block before); since start {} "
                 "calls, {} pages, {} blocks, {} continuing",
                 phys[0] - last_phys[0], phys[1] - last_phys[1], phys[2] - last_phys[2],
                 phys[3] - last_phys[3], phys[4] - last_phys[4], phys[0], phys[1], phys[2],
                 phys[4]);
        last_phys = phys;
    }
    LOG_INFO(HW_Memory,
             "Maps census joined physical allocations since start: {} right after the previous "
             "one, {} as one range elsewhere, {} the usual way (DUFOLIUM_TEST_PHYS_JOIN)",
             g_maps_census.phys_join_after.load(), g_maps_census.phys_join_whole.load(),
             g_maps_census.phys_join_usual.load());
    static MapsCensusCounters* const counters = &g_maps_census;
    static std::array<u64, 6 + static_cast<size_t>(MapCaller::Count)> last{};
    std::array<u64, 6 + static_cast<size_t>(MapCaller::Count)> now{
        counters->map_calls.load(), counters->unmap_calls.load(),
        counters->map_separate_heap.load(), 0,
        counters->sys_mmap.load(), counters->sys_mprotect.load()};
    for (size_t i = 0; i < static_cast<size_t>(MapCaller::Count); ++i) {
        now[6 + i] = counters->protect[i].load();
    }
    constexpr std::array<const char*, static_cast<size_t>(MapCaller::Count)> caller_names{
        "other",           "region protect",    "region debug",       "region cached",
        "NCE read trap",   "NCE read reprotect", "read trap arm",     "read trap protect",
        "read trap disarm", "NCE write defer",  "code memory",       "texel census"};
    std::string callers;
    for (size_t i = 0; i < static_cast<size_t>(MapCaller::Count); ++i) {
        callers += fmt::format("{}{} {}", i == 0 ? "" : ", ", caller_names[i], now[6 + i] - last[6 + i]);
    }
    LOG_INFO(HW_Memory,
             "Maps census since the last line: HostMemory Map {}, Unmap {}; separate-heap maps asked "
             "{}; mmap syscalls {}, mprotect syscalls {}; Protect by caller: {}",
             now[0] - last[0], now[1] - last[1], now[2] - last[2],
             now[4] - last[4], now[5] - last[5], callers);
    last = now;
}
static thread_local bool t_protect_failed = false;

/// The first mmap or mprotect that fails for want of mappings logs the count once.
[[maybe_unused]] static void NoteMappingFailure(const char* call, size_t size, int prot) {
    if (errno != ENOMEM) {
        return;
    }
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) {
        return;
    }
    const int saved_errno = errno;
    const ProcessMappings mappings = ReadProcessMappings();
    LOG_CRITICAL(HW_Memory, "Mappings: {} failed with ENOMEM at {} of {} (max_map_count), size {:#x}, prot {:#x}",
                 call, mappings.count, mappings.limit, size, prot);
    errno = saved_errno;
}

[[nodiscard]] static bool IsPunchEnabled() {
    static const bool punch = [] {
        const char* value = std::getenv("DUFOLIUM_PUNCH_HOLE");
        return value == nullptr || value[0] != '0';
    }();
    return punch;
}

[[maybe_unused]] constexpr size_t PageAlignment = 0x1000;
[[maybe_unused]] constexpr size_t HugePageSize = 0x200000;

#ifndef MAP_NOCORE
#define MAP_NOCORE 0
#endif

static void* ChooseVirtualBase(size_t virtual_size) {
    constexpr uintptr_t Map39BitSize = (1ULL << 39);
    constexpr uintptr_t Map36BitSize = (1ULL << 36);

    // This is not a cryptographic application, we just want something random.
    std::mt19937_64 rng;

    // We want to ensure we are allocating at an address aligned to the L2 block size.
    // For Qualcomm devices, we must also allocate memory above 36 bits.
    const size_t lower = Map36BitSize / HugePageSize;
    const size_t upper = (Map39BitSize - virtual_size) / HugePageSize;
    const size_t range = upper - lower;

    // Try up to 64 times to allocate memory at random addresses in the range.
    for (int i = 0; i < 64; i++) {
        // Calculate a possible location.
        uintptr_t hint_address = ((rng() % range) + lower) * HugePageSize;

        // Try to map.
        // Note: we may be able to take advantage of MAP_FIXED_NOREPLACE here.
        void* map_pointer =
            mmap(reinterpret_cast<void*>(hint_address), virtual_size, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_NOCORE, -1, 0);

        // If we successfully mapped, we're done.
        if (reinterpret_cast<uintptr_t>(map_pointer) == hint_address) {
            return map_pointer;
        }

        // Unmap if necessary, and try again.
        if (map_pointer != MAP_FAILED) {
            munmap(map_pointer, virtual_size);
        }
    }

    return MAP_FAILED;
}

class HostMemory::Impl {
public:
    explicit Impl(size_t backing_size_, size_t virtual_size_)
        : backing_size{backing_size_}
        , virtual_size{virtual_size_}
        , seen_words{(backing_size_ / SeenPage + 63) / 64}
    {}

    bool IsAllHole(size_t offset, size_t length) const {
        if (fd < 0) {
            return false;
        }
        // A page seen holding data since its last punch answers "not all hole" with no syscall.
        // The bit is only a hint toward the normal read: a stale bit can never cause a skip.
        if (length != 0 && AnySeenData(offset, length)) {
            return false;
        }
        const off_t data = lseek(fd, static_cast<off_t>(offset), SEEK_DATA);
        if (data < 0) {
            return errno == ENXIO; // no data at or after offset
        }
        if (static_cast<size_t>(data) < offset + length) {
            MarkSeenData(static_cast<size_t>(data));
            return false;
        }
        return true;
    }

    /// DUFOLIUM_TEST_UPLOAD_HOLE_SKIP / BUFFER_HOLE_SKIP: one bit per 4 KiB backing page, set
    /// when SEEK_DATA found data there, cleared when the page is punched whole. Made on the
    /// first hole check (only the hole-skip switches make one), so builds with those switches
    /// off hold no bitmap. Before it exists a punch clears nothing, which is safe: a bit is
    /// only a hint toward the normal read and can never cause a skip.
    static constexpr size_t SeenPage = 4096;
    std::atomic<u64>* SeenBits() const {
        std::atomic<u64>* bits = seen_bits.load(std::memory_order_acquire);
        if (bits == nullptr) {
            std::call_once(seen_once, [this] {
                seen_data = std::make_unique<std::atomic<u64>[]>(seen_words);
                seen_bits.store(seen_data.get(), std::memory_order_release);
            });
            bits = seen_bits.load(std::memory_order_acquire);
        }
        return bits;
    }
    bool AnySeenData(size_t offset, size_t length) const {
        std::atomic<u64>* const seen = SeenBits();
        const size_t first = offset / SeenPage;
        const size_t last = (std::min)((offset + length - 1) / SeenPage, seen_words * 64 - 1);
        for (size_t page = first; page <= last;) {
            const size_t word = page / 64;
            const size_t bit = page % 64;
            const size_t bits = (std::min)(last - page + 1, 64 - bit);
            const u64 mask = (bits == 64 ? ~u64{0} : ((u64{1} << bits) - 1)) << bit;
            if ((seen[word].load(std::memory_order_relaxed) & mask) != 0) {
                return true;
            }
            page += bits;
        }
        return false;
    }
    void MarkSeenData(size_t offset) const {
        const size_t page = offset / SeenPage;
        if (page / 64 < seen_words) {
            SeenBits()[page / 64].fetch_or(u64{1} << (page % 64), std::memory_order_relaxed);
        }
    }
    void ClearSeenData(size_t offset, size_t length) const {
        std::atomic<u64>* const seen = seen_bits.load(std::memory_order_acquire);
        if (seen == nullptr) {
            return; // no hole check yet: no bit to clear
        }
        const size_t first = (offset + SeenPage - 1) / SeenPage; // whole pages only
        const size_t end = (std::min)((offset + length) / SeenPage, seen_words * 64);
        for (size_t page = first; page < end;) {
            const size_t word = page / 64;
            const size_t bit = page % 64;
            const size_t bits = (std::min)(end - page, 64 - bit);
            const u64 mask = (bits == 64 ? ~u64{0} : ((u64{1} << bits) - 1)) << bit;
            seen[word].fetch_and(~mask, std::memory_order_relaxed);
            page += bits;
        }
    }

    /// DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES: writes src to [offset, +length) of the backing, but
    /// leaves out the zero bytes that land on a page the kernel holds none of (a hole reads as
    /// zero, so writing zeros there changes no byte; the write would commit a page). Each skip
    /// is the write taking effect at the SEEK_DATA that found the hole. Returns bytes left out.
    u64 CopyIntoSkippingZeroHoles(size_t offset, const u8* src, size_t length) const {
        u8* const dst = backing_base + offset;
        if (fd < 0 || length == 0) {
            std::memcpy(dst, src, length);
            return 0;
        }
        static const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const auto all_zero = [](const u8* bytes, size_t size) {
            return bytes[0] == 0 && (size == 1 || std::memcmp(bytes, bytes + 1, size - 1) == 0);
        };
        u64 skipped = 0;
        size_t copy_from = 0;  // start of the bytes not yet written (relative)
        size_t hole_until = 0; // backing offset below which the last SEEK_DATA found no data
        size_t pos = 0;
        while (pos < length) {
            const size_t at = offset + pos;
            const size_t seg_end = (std::min)((at / page + 1) * page - offset, length);
            const size_t seg = seg_end - pos;
            bool skip = false;
            if (all_zero(src + pos, seg)) {
                if (at + seg <= hole_until) {
                    skip = true;
                } else if (!AnySeenData(at, seg)) {
                    const off_t data = lseek(fd, static_cast<off_t>(at), SEEK_DATA);
                    size_t next_data = at;
                    if (data < 0) {
                        next_data = errno == ENXIO ? backing_size : at;
                    } else {
                        next_data = static_cast<size_t>(data);
                    }
                    if (next_data >= at + seg) {
                        hole_until = next_data;
                        skip = true;
                    } else if (data >= 0) {
                        MarkSeenData(next_data);
                    }
                }
            }
            if (skip) {
                if (pos > copy_from) {
                    std::memcpy(dst + copy_from, src + copy_from, pos - copy_from);
                }
                skipped += seg;
                copy_from = seg_end;
            }
            pos = seg_end;
        }
        if (length > copy_from) {
            std::memcpy(dst + copy_from, src + copy_from, length - copy_from);
        }
        return skipped;
    }

    u64 CopyHolesAsZero(size_t offset, u8* dest, size_t length) const {
        const u8* const src = backing_base + offset;
        static const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t first = offset & ~(page - 1);
        const size_t end = offset + length;
        const size_t last = (end + page - 1) & ~(page - 1);
        thread_local std::vector<unsigned char> resident;
        resident.resize((last - first) / page);
        if (fd < 0 || length == 0 ||
            mincore(backing_base + first, last - first, resident.data()) != 0) {
            std::memcpy(dest, src, length);
            return 0;
        }
        // A page in RAM holds data: copy. A page not in RAM is a hole (read as zero without
        // touching it) or data in swap (SEEK_DATA counts swap entries as data: copy, which
        // brings it back as any read would).
        u64 zeroed = 0;
        size_t pos = offset;
        while (pos < end) {
            size_t index = (pos - first) / page;
            size_t page_end = (std::min)(first + (index + 1) * page, end);
            if ((resident[index] & 1) != 0) {
                while (page_end < end && (resident[index + 1] & 1) != 0) {
                    ++index;
                    page_end = (std::min)(first + (index + 1) * page, end);
                }
                std::memcpy(dest + (pos - offset), src + (pos - offset), page_end - pos);
                pos = page_end;
                continue;
            }
            const off_t data = lseek(fd, static_cast<off_t>(pos), SEEK_DATA);
            size_t hole_end = pos;
            if (data < 0) {
                hole_end = errno == ENXIO ? end : pos;
            } else {
                hole_end = (std::min)(static_cast<size_t>(data), end);
            }
            if (hole_end > pos) {
                std::memset(dest + (pos - offset), 0, hole_end - pos);
                zeroed += hole_end - pos;
                pos = hole_end;
                continue;
            }
            std::memcpy(dest + (pos - offset), src + (pos - offset), page_end - pos);
            pos = page_end;
        }
        return zeroed;
    }

    u64 HoleBytes(size_t offset, size_t length) const {
        if (fd < 0) {
            return 0;
        }
        // SEEK_DATA / SEEK_HOLE return positions only; the shared file offset they move is not
        // used by anything else (mappings and fallocate take explicit offsets).
        const off_t end = static_cast<off_t>(offset + length);
        off_t pos = static_cast<off_t>(offset);
        u64 holes = 0;
        while (pos < end) {
            const off_t data = lseek(fd, pos, SEEK_DATA);
            if (data < 0) {
                if (errno == ENXIO) {
                    holes += static_cast<u64>(end - pos); // no data after pos
                }
                break;
            }
            if (data > pos) {
                holes += static_cast<u64>((std::min)(data, end) - pos);
            }
            if (data >= end) {
                break;
            }
            const off_t hole = lseek(fd, data, SEEK_HOLE);
            if (hole < 0) {
                break;
            }
            pos = hole;
        }
        return holes;
    }

    bool PunchHole(size_t offset, size_t length) {
        const bool punched =
            fd >= 0 &&
            fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset),
                      static_cast<off_t>(length)) == 0;
        if (punched) {
            ClearSeenData(offset, length);
        }
        return punched;
    }

    bool Init() {
        const long page_size = sysconf(_SC_PAGESIZE);
        if (allocation_test_control) {
            ++allocation_test_control->fastmem_attempts;
            if (allocation_test_control->fail_fastmem) {
                return false;
            }
        }
        if (page_size < static_cast<long>(PageAlignment) ||
            page_size % static_cast<long>(PageAlignment) != 0) {
            LOG_WARNING(Common_Memory, "Host page size {:#x} does not support fastmem", page_size);
            return false;
        }
#ifdef HAS_NCE
        if (page_size != static_cast<long>(PageAlignment) && Settings::IsNceEnabled()) {
            LOG_WARNING(Common_Memory, "Host page size {:#x} does not support fastmem with NCE", page_size);
            return false;
        }
#endif
        host_page_size = static_cast<size_t>(page_size);
        // Backing memory initialization
        fd = memfd_create("HostMemory", 0);
        bool use_anon = false;
        if (fd <= 0) {
            LOG_WARNING(Common_Memory, "memfd_create: {}", strerror(errno));
            use_anon = true;
        }
        if (!use_anon) {
            // Defined to extend the file with zeros
            int ret = ftruncate(fd, backing_size);
            if (ret != 0) {
                LOG_WARNING(Common_Memory, "ftruncate: {} (likely out-of-emory)", strerror(errno));
                use_anon = true;
            }
        }
        if (use_anon) {
            LOG_WARNING(Common_Memory, "Using private mappings instead of shared ones");
            backing_base = static_cast<u8*>(mmap(nullptr, backing_size, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE | MAP_NOCORE, -1, 0));
            if (fd > 0) {
                fd = -1;
                close(fd);
            }
        } else {
            backing_base = static_cast<u8*>(mmap(nullptr, backing_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NOCORE, fd, 0));
        }
        if (backing_base == MAP_FAILED) {
            LOG_CRITICAL(HW_Memory, "mmap failed: {}", strerror(errno));
            return false;
        }

        // Virtual memory initialization
        virtual_base = virtual_map_base = static_cast<u8*>(ChooseVirtualBase(virtual_size));
        if (virtual_base == MAP_FAILED) {
            LOG_CRITICAL(HW_Memory, "mmap failed: {}", strerror(errno));
            return false;
        }
        madvise(virtual_base, virtual_size, MADV_HUGEPAGE);
        free_manager.SetAddressSpace(virtual_base, virtual_size);

        if (host_page_size != PageAlignment) {
            if (fd < 0 || virtual_size % host_page_size != 0) {
                LOG_WARNING(Common_Memory, "Can't emulate {:#x} byte pages with host page size {:#x}",
                            PageAlignment, host_page_size);
                return false;
            }
            page_states_size = (virtual_size / PageAlignment) * sizeof(u32);
            void* const states = mmap(nullptr, page_states_size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (states == MAP_FAILED) {
                LOG_CRITICAL(HW_Memory, "mmap failed: {}", strerror(errno));
                return false;
            }
            page_states = static_cast<u32*>(states);
            LOG_INFO(Common_Memory, "Fastmem maps {:#x} byte host pages whose guest pages are contiguous",
                     host_page_size);
        }
        if (ZeroPageoutEnabled() && ZeroPageCensusSeconds() != 0 && fd >= 0) {
            pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
            if (!zero_reverse) {
                zero_reverse = std::make_unique<std::atomic<u32>[]>(backing_size / ZeroPage);
            }
            zero_marks = std::make_unique<std::atomic<u8>[]>(backing_size / ZeroPage);
            if (ZeroPageoutAge() != 0) {
                zero_seen = std::make_unique<u8[]>(backing_size / ZeroPage);
            }
        }
        if (fd >= 0) {
            std::scoped_lock lock{g_census_owner_mutex};
            if (g_census_owner == nullptr) {
                g_census_owner = this;
            }
        }
        StartZeroPageCensus();
        return true;
    }

    // DUFOLIUM_TEST_ZERO_PAGE_CENSUS=<seconds> (unset or 0 = off; restart): every that many
    // seconds a thread of its own counts the guest memory pages that are in RAM (mincore on the
    // backing mapping) and hold only zeros (read with pread, so no page is mapped or swapped in),
    // in 64 MiB steps with a 2 ms pause between steps. Says how much guest RAM a zero-page release
    // could give back. Log only; nothing reads the numbers.
    // DUFOLIUM_TEST_ZERO_PAGEOUT=1 (restart, needs DUFOLIUM_TEST_ZERO_PAGE_CENSUS; off by default):
    // each census pass hands the guest pages it found all-zero to the kernel with MADV_PAGEOUT,
    // through the guest's view and the backing view. Paging out keeps the contents, so a guest
    // write racing the check loses nothing; zram stores a page of zeros without data. The kernel
    // skips pages mapped in both views. A page that comes back to RAM is never advised again.
    // DUFOLIUM_TEST_ZERO_PAGEOUT=2: pages still in RAM after the backing view's advice have the
    // backing view's mapping dropped (MADV_DONTNEED on a shared mapping keeps the data in the
    // file) before the guest view's advice, so a page mapped in both views can leave too.
    // Both modes count, from /proc/self/pagemap, which views still map the pages that stay.
    static constexpr size_t ZeroPage = 4096;
    static int ZeroPageoutMode() {
        static const int mode = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_ZERO_PAGEOUT");
            const int m = value == nullptr || value[0] == '\0' || value[0] == '0' ? 0
                          : value[0] == '2'                                   ? 2
                                                                              : 1;
            LOG_INFO(Common_Memory, "Zero pageout: {} (DUFOLIUM_TEST_ZERO_PAGEOUT)",
                     m == 0   ? "off (default)"
                     : m == 2 ? "on, with the zero page census, backing view dropped first (2)"
                              : "on, with the zero page census");
            return m;
        }();
        return mode;
    }
    static bool ZeroPageoutEnabled() {
        return ZeroPageoutMode() != 0;
    }
    // DUFOLIUM_TEST_ZERO_PAGEOUT_AGE=<n> (restart, with DUFOLIUM_TEST_ZERO_PAGEOUT; off by default):
    // a page is advised only once n census passes in a row found it all-zero, so pages the game
    // clears and fills again between passes stay in RAM.
    static unsigned ZeroPageoutAge() {
        static const unsigned age = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_ZERO_PAGEOUT_AGE");
            const unsigned long n = value != nullptr ? std::strtoul(value, nullptr, 10) : 0;
            const unsigned a = n > 200 ? 200u : static_cast<unsigned>(n);
            if (ZeroPageoutEnabled()) {
                LOG_INFO(Common_Memory,
                         "Zero pageout age: {} (DUFOLIUM_TEST_ZERO_PAGEOUT_AGE; 0 = first pass)",
                         a == 0 ? std::string("off, advised on the first all-zero pass")
                                : fmt::format("advised after {} all-zero passes in a row", a));
            }
            return a;
        }();
        return age;
    }

    /// Present bits of /proc/self/pagemap for count pages from address (bit 63 of each entry).
    bool ReadPagemapPresent(const u8* address, size_t count, std::vector<u64>& out) {
        if (pagemap_fd < 0) {
            return false;
        }
        out.resize(count);
        const off_t at = static_cast<off_t>(reinterpret_cast<uintptr_t>(address) / ZeroPage * 8);
        return pread(pagemap_fd, out.data(), count * 8, at) == static_cast<ssize_t>(count * 8);
    }

    // Marks per page: 1 advised and out of RAM after the advice, 2 came back (never again).
    static constexpr u8 ZeroMarkOut = 1;
    static constexpr u8 ZeroMarkBack = 2;

    struct ZeroPageoutPass {
        u64 advised = 0;
        u64 left = 0;
        u64 back = 0;
        u64 views = 0;
        u64 dropped = 0;       ///< mode 2: backing view bytes whose mapping was dropped
        u64 young = 0;         ///< all-zero but not yet DUFOLIUM_TEST_ZERO_PAGEOUT_AGE passes
        u64 stay_backing = 0;  ///< stayed in RAM, mapped by the backing view only
        u64 stay_guest = 0;    ///< stayed in RAM, mapped by the guest view only
        u64 stay_both = 0;     ///< stayed in RAM, mapped by both views
        u64 stay_neither = 0;  ///< stayed in RAM, mapped by neither view
    };

    void PageOutZeroRun(size_t offset, size_t length, ZeroPageoutPass& pass) {
        constexpr int pageout = 21; // MADV_PAGEOUT
        madvise(backing_base + offset, length, pageout);
        ++pass.views;
        const size_t first = offset / ZeroPage;
        const size_t count = length / ZeroPage;
        if (ZeroPageoutMode() == 2) {
            // Pages the backing view's advice left in RAM are mapped by another view too: drop
            // the backing view's mapping of those runs so the guest view's advice can move them.
            std::vector<unsigned char> mid(count);
            if (mincore(backing_base + offset, length, mid.data()) == 0) {
                for (size_t i = 0; i < count;) {
                    if ((mid[i] & 1) == 0) {
                        ++i;
                        continue;
                    }
                    size_t run = 1;
                    while (i + run < count && (mid[i + run] & 1) != 0) {
                        ++run;
                    }
                    madvise(backing_base + offset + i * ZeroPage, run * ZeroPage, MADV_DONTNEED);
                    pass.dropped += run * ZeroPage;
                    i += run;
                }
            }
        }
        for (size_t i = 0; i < count;) {
            const u32 vpage = zero_reverse[first + i].load(std::memory_order_relaxed);
            if (vpage == 0) {
                ++i;
                continue;
            }
            size_t run = 1;
            while (i + run < count &&
                   zero_reverse[first + i + run].load(std::memory_order_relaxed) == vpage + run) {
                ++run;
            }
            // A stale entry points at a view that no longer maps this page: the advice then
            // pages out (keeps) other data or does nothing. No content is lost either way.
            madvise(virtual_base + (static_cast<size_t>(vpage - 1) * ZeroPage), run * ZeroPage,
                    pageout);
            ++pass.views;
            i += run;
        }
        std::vector<unsigned char> after(count);
        if (mincore(backing_base + offset, length, after.data()) != 0) {
            return;
        }
        pass.advised += length;
        std::vector<u64> backing_map;
        const bool have_backing_map = ReadPagemapPresent(backing_base + offset, count, backing_map);
        std::vector<u64> guest_map;
        for (size_t i = 0; i < count; ++i) {
            if ((after[i] & 1) == 0) {
                zero_marks[first + i].store(ZeroMarkOut, std::memory_order_relaxed);
                pass.left += ZeroPage;
                continue;
            }
            if (!have_backing_map) {
                continue;
            }
            constexpr u64 present = 1ULL << 63;
            const bool in_backing = (backing_map[i] & present) != 0;
            bool in_guest = false;
            const u32 vpage = zero_reverse[first + i].load(std::memory_order_relaxed);
            if (vpage != 0 &&
                ReadPagemapPresent(virtual_base + static_cast<size_t>(vpage - 1) * ZeroPage, 1,
                                   guest_map)) {
                in_guest = (guest_map[0] & present) != 0;
            }
            u64& bucket = in_backing && in_guest ? pass.stay_both
                          : in_backing           ? pass.stay_backing
                          : in_guest             ? pass.stay_guest
                                                 : pass.stay_neither;
            bucket += ZeroPage;
        }
    }

    static unsigned ZeroPageCensusSeconds() {
        static const unsigned seconds = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_ZERO_PAGE_CENSUS");
            const unsigned parsed =
                value != nullptr ? static_cast<unsigned>(std::strtoul(value, nullptr, 10)) : 0;
            LOG_INFO(Common_Memory,
                     "Zero page census: {} (every {} s; DUFOLIUM_TEST_ZERO_PAGE_CENSUS)",
                     parsed != 0 ? "on" : "off (default)", parsed);
            return parsed;
        }();
        return seconds;
    }

    // The device's zram counters (bytes): orig_data_size compr_data_size mem_used_total mem_limit
    // mem_used_max same_pages(count) pages_compacted huge_pages. same_pages are pages of one
    // repeated word (zeros) that zram keeps without storage, so pages paged out by
    // DUFOLIUM_TEST_ZERO_PAGEOUT count in swap used but cost about no RAM; this line says whether
    // that holds on the device. Read-only; may be refused by the app sandbox.
    static std::string ReadZramStat() {
        const int zram = open("/sys/block/zram0/mm_stat", O_RDONLY | O_CLOEXEC);
        if (zram < 0) {
            return fmt::format("mm_stat unreadable (errno {})", errno);
        }
        char text[256]{};
        const ssize_t got = read(zram, text, sizeof(text) - 1);
        close(zram);
        if (got <= 0) {
            return "mm_stat empty";
        }
        std::string line(text, static_cast<size_t>(got));
        while (!line.empty() && (line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        return "mm_stat " + line;
    }

    void StartZeroPageCensus() {
        const unsigned seconds = ZeroPageCensusSeconds();
        if (seconds == 0 || fd < 0 || backing_base == nullptr) {
            return;
        }
        zero_census = std::jthread([this, seconds](std::stop_token stop) {
            constexpr size_t Page = 4096;
            constexpr size_t Step = size_t{64} << 20;
            constexpr size_t Granule = size_t{1} << GranuleShift;
            std::vector<unsigned char> resident(Step / Page);
            std::vector<u64> buffer(Granule / sizeof(u64));
            /// Per granule: whole, in RAM and all-zero at the previous pass.
            std::vector<u8> zero_last((backing_size + Granule - 1) / Granule);
            std::mutex wait_mutex;
            std::condition_variable_any wake;
            u64 count = 0;
            u64 total_out = 0;  ///< DUFOLIUM_TEST_ZERO_PAGEOUT: bytes out of RAM after advice
            u64 total_back = 0; ///< DUFOLIUM_TEST_ZERO_PAGEOUT: bytes that came back
            while (!stop.stop_requested()) {
                {
                    std::unique_lock lock{wait_mutex};
                    wake.wait_for(lock, stop, std::chrono::seconds{seconds}, [] { return false; });
                }
                if (stop.stop_requested()) {
                    break;
                }
                if (count == 0) {
                    // The switches are read in Init, before the log starts: echo them here.
                    LOG_INFO(Common_Memory,
                             "Zero page census: on, every {} s; zero pageout mode {}, age {} "
                             "(DUFOLIUM_TEST_ZERO_PAGE_CENSUS, DUFOLIUM_TEST_ZERO_PAGEOUT, "
                             "DUFOLIUM_TEST_ZERO_PAGEOUT_AGE); zram at start {}",
                             seconds, zero_marks ? ZeroPageoutMode() : 0,
                             zero_marks ? ZeroPageoutAge() : 0u, ReadZramStat());
                }
                const auto start = std::chrono::steady_clock::now();
                u64 resident_bytes = 0;
                u64 zero_bytes = 0;
                u64 zero_granule_bytes = 0;
                u64 stable_granule_bytes = 0; ///< whole all-zero granules also so last pass
                u64 read_errors = 0;
                ZeroPageoutPass pageout_pass;
                for (size_t step = 0; step < backing_size && !stop.stop_requested(); step += Step) {
                    const size_t length = (std::min)(Step, backing_size - step);
                    if (mincore(backing_base + step, length, resident.data()) != 0) {
                        ++read_errors;
                        continue;
                    }
                    for (size_t granule = 0; granule < length; granule += Granule) {
                        const size_t pages = (std::min)(Granule, length - granule) / Page;
                        size_t first = granule / Page;
                        size_t in_ram = 0;
                        for (size_t i = 0; i < pages; ++i) {
                            in_ram += resident[first + i] & 1;
                        }
                        const size_t granule_index = (step + granule) >> GranuleShift;
                        const bool was_zero = granule_index < zero_last.size() &&
                                              zero_last[granule_index] != 0;
                        if (granule_index < zero_last.size()) {
                            zero_last[granule_index] = 0;
                        }
                        if (in_ram == 0) {
                            continue;
                        }
                        if (zero_marks) {
                            for (size_t i = 0; i < pages; ++i) {
                                if ((resident[first + i] & 1) == 0) {
                                    continue;
                                }
                                std::atomic<u8>& mark =
                                    zero_marks[(step + granule) / ZeroPage + i];
                                if (mark.load(std::memory_order_relaxed) == ZeroMarkOut) {
                                    mark.store(ZeroMarkBack, std::memory_order_relaxed);
                                    pageout_pass.back += ZeroPage;
                                }
                            }
                        }
                        // Only runs of pages that are in RAM are read: a pread over a page that
                        // is swapped out would swap it in.
                        size_t zero_pages = 0;
                        size_t zero_run_begin = 0;
                        size_t zero_run_length = 0;
                        const auto flush_zero_run = [&] {
                            if (zero_run_length != 0) {
                                PageOutZeroRun(step + granule + zero_run_begin * ZeroPage,
                                               zero_run_length * ZeroPage, pageout_pass);
                                zero_run_length = 0;
                            }
                        };
                        for (size_t i = 0; i < pages;) {
                            if ((resident[first + i] & 1) == 0) {
                                ++i;
                                continue;
                            }
                            size_t run = 1;
                            while (i + run < pages && (resident[first + i + run] & 1) != 0) {
                                ++run;
                            }
                            const ssize_t got =
                                pread(fd, buffer.data() + i * (Page / sizeof(u64)), run * Page,
                                      static_cast<off_t>(step + granule + i * Page));
                            if (got != static_cast<ssize_t>(run * Page)) {
                                ++read_errors;
                                i += run;
                                continue;
                            }
                            for (size_t j = i; j < i + run; ++j) {
                                u64 bits = 0;
                                const u64* const words = buffer.data() + j * (Page / sizeof(u64));
                                for (size_t w = 0; w < Page / sizeof(u64); ++w) {
                                    bits |= words[w];
                                }
                                zero_pages += bits == 0 ? 1 : 0;
                                bool old_enough = true;
                                if (zero_seen) {
                                    u8& seen = zero_seen[(step + granule) / ZeroPage + j];
                                    seen = bits != 0 ? u8{0}
                                                     : static_cast<u8>(seen < 255 ? seen + 1 : 255);
                                    old_enough = seen >= ZeroPageoutAge();
                                    pageout_pass.young += bits == 0 && !old_enough ? ZeroPage : 0;
                                }
                                const bool advise =
                                    zero_marks && bits == 0 && old_enough &&
                                    zero_marks[(step + granule) / ZeroPage + j].load(
                                        std::memory_order_relaxed) != ZeroMarkBack;
                                if (advise) {
                                    if (zero_run_length == 0) {
                                        zero_run_begin = j;
                                    }
                                    ++zero_run_length;
                                } else {
                                    flush_zero_run();
                                }
                            }
                            flush_zero_run();
                            i += run;
                        }
                        resident_bytes += in_ram * Page;
                        zero_bytes += zero_pages * Page;
                        if (zero_pages == pages) {
                            zero_granule_bytes += pages * Page;
                            stable_granule_bytes += was_zero ? pages * Page : 0;
                            if (granule_index < zero_last.size()) {
                                zero_last[granule_index] = 1;
                            }
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds{2});
                }
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                ++count;
                LOG_INFO(Common_Memory,
                         "Zero page census #{}: guest memory in RAM {} MiB, all-zero pages {} MiB, "
                         "of them in whole all-zero 64 KiB granules {} MiB ({} MiB of those "
                         "granules were whole, in RAM and all-zero at the last pass too, {} s "
                         "before); {} ms, {} read errors",
                         count, resident_bytes >> 20, zero_bytes >> 20, zero_granule_bytes >> 20,
                         stable_granule_bytes >> 20, seconds, ms, read_errors);
                if (zero_marks) {
                    LOG_INFO(Common_Memory,
                             "Zero pageout #{}: advised {} MiB in {} calls, out of RAM after it {} "
                             "MiB, came back since the last pass {} MiB (not advised again); "
                             "too young {} MiB; backing view dropped {} MiB; stayed in RAM mapped "
                             "by backing only {} MiB, guest only {} MiB, both {} MiB, neither {} MiB (pagemap {})",
                             count, pageout_pass.advised >> 20, pageout_pass.views,
                             pageout_pass.left >> 20, pageout_pass.back >> 20,
                             pageout_pass.young >> 20, pageout_pass.dropped >> 20,
                             pageout_pass.stay_backing >> 20,
                             pageout_pass.stay_guest >> 20, pageout_pass.stay_both >> 20,
                             pageout_pass.stay_neither >> 20, pagemap_fd >= 0 ? "ok" : "closed");
                    total_out += pageout_pass.left;
                    total_back += pageout_pass.back;
                    LOG_INFO(Common_Memory,
                             "Zero pageout total: {} MiB out of RAM, {} MiB came back, {} MiB still "
                             "out; zram {}",
                             total_out >> 20, total_back >> 20,
                             (total_out - (std::min)(total_back, total_out)) >> 20, ReadZramStat());
                }
            }
        });
    }


    ~Impl() {
        Release();
    }

    void* Allocate(size_t size) {
        if (allocation_test_control) {
            ++allocation_test_control->fallback_attempts;
            if (allocation_test_control->fail_fallback) {
                return nullptr;
            }
        }
        auto* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (ptr == MAP_FAILED) {
            LOG_CRITICAL(HW_Memory, "Failed to allocate fallback buffer with size {:#x}, {}", size, strerror(errno));
            return nullptr;
        }
        return ptr;
    }

    void Map(size_t virtual_offset, size_t host_offset, size_t length, MemoryPermission perms) {
        // Intersect the range with our address space.
        const size_t intended_offset = virtual_offset;
        AdjustMap(&virtual_offset, &length);
        if (length != 0) {
            host_offset += virtual_offset - intended_offset;
        }

        if (page_states) {
            if (length == 0) {
                return;
            }
            std::scoped_lock lk{page_states_mutex};
            const size_t first = StateIndex(virtual_offset);
            const u32 state = PageMapped | PermissionBits(perms);
            for (size_t i = 0; i < length / PageAlignment; ++i) {
                const u32 host_page = static_cast<u32>(host_offset / PageAlignment + i);
                page_states[first + i] = state | (host_page << PageOffsetShift);
            }
            UpdateHostPages(virtual_offset, length, true);
            return;
        }

        if (zero_reverse && length != 0) [[unlikely]] {
            const size_t host_page = host_offset / ZeroPage;
            const size_t virtual_page = virtual_offset / ZeroPage;
            const size_t count = (std::min)(length / ZeroPage, backing_size / ZeroPage - host_page);
            for (size_t i = 0; i < count; ++i) {
                zero_reverse[host_page + i].store(static_cast<u32>(virtual_page + i + 1),
                                                  std::memory_order_relaxed);
            }
        }

        // We are removing a placeholder.
        free_manager.AllocateBlock(virtual_base + virtual_offset, length);

        // Deduce mapping protection flags.
        int prot_flags = PROT_NONE;
        if (True(perms & MemoryPermission::Read))
            prot_flags |= PROT_READ;
        if (True(perms & MemoryPermission::Write))
            prot_flags |= PROT_WRITE;
        if (True(perms & MemoryPermission::Execute))
            prot_flags |= PROT_EXEC;
        int flags = (fd >= 0 ? MAP_SHARED : MAP_PRIVATE) | MAP_FIXED;
        if (MapsCensusEnabled()) [[unlikely]] {
            g_maps_census.sys_mmap.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 time_begin = ProtectTime::Enabled() ? ProtectTime::NowNs() : 0;
        void* ret = mmap(virtual_base + virtual_offset, length, prot_flags, flags, fd, host_offset);
        if (time_begin != 0) [[unlikely]] {
            ProtectTime::Note(ProtectTime::Site::Map, time_begin);
        }
        if (ret == MAP_FAILED) {
            NoteMappingFailure("mmap", length, prot_flags);
        }
        ASSERT_MSG(ret != MAP_FAILED, "mmap: {} {}", strerror(errno), fd);
    }

    void Unmap(size_t virtual_offset, size_t length) {
        // The method name is wrong. We're still talking about the virtual range.
        // We don't want to unmap, we want to reserve this memory.

        // Intersect the range with our address space.
        AdjustMap(&virtual_offset, &length);

        if (page_states) {
            if (length == 0) {
                return;
            }
            std::scoped_lock lk{page_states_mutex};
            std::fill_n(page_states + StateIndex(virtual_offset), length / PageAlignment, 0u);
            UpdateHostPages(virtual_offset, length, true);
            return;
        }

        // Merge with any adjacent placeholder mappings.
        auto [merged_pointer, merged_size] =
            free_manager.FreeBlock(virtual_base + virtual_offset, length);

        if (MapsCensusEnabled()) [[unlikely]] {
            g_maps_census.sys_mmap.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 time_begin = ProtectTime::Enabled() ? ProtectTime::NowNs() : 0;
        void* ret = mmap(merged_pointer, merged_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (time_begin != 0) [[unlikely]] {
            ProtectTime::Note(ProtectTime::Site::Unmap, time_begin);
        }
        if (ret == MAP_FAILED) {
            NoteMappingFailure("mmap", merged_size, PROT_NONE);
        }
        ASSERT_MSG(ret != MAP_FAILED, "mmap: {}", strerror(errno));
    }

    void Protect(size_t virtual_offset, size_t length, bool read, bool write, bool execute) {
        // Intersect the range with our address space.
        AdjustMap(&virtual_offset, &length);

        if (page_states) {
            if (length == 0) {
                return;
            }
            const u32 bits = (read ? PageRead : 0u) | (write ? PageWrite : 0u) |
                             (execute ? PageExecute : 0u);
            std::scoped_lock lk{page_states_mutex};
            u32* const states = page_states + StateIndex(virtual_offset);
            for (size_t i = 0; i < length / PageAlignment; ++i) {
                states[i] = (states[i] & ~PagePermissionMask) | bits;
            }
            UpdateHostPages(virtual_offset, length, false);
            return;
        }

        int flags = PROT_NONE;
        if (read) {
            flags |= PROT_READ;
        }
        if (write) {
            flags |= PROT_WRITE;
        }
#ifdef HAS_NCE
        if (execute) {
            flags |= PROT_EXEC;
        }
#endif
        if (MapsCensusEnabled()) [[unlikely]] {
            g_maps_census.sys_mprotect.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 time_begin = ProtectTime::Enabled() ? ProtectTime::NowNs() : 0;
        int ret = mprotect(virtual_base + virtual_offset, length, flags);
        if (time_begin != 0) [[unlikely]] {
            ProtectTime::Note(ProtectTime::t_site, time_begin);
        }
        if (ret != 0) {
            NoteMappingFailure("mprotect", length, flags);
            if (errno == ENOMEM && HostMemory::ProtectSurviveEnabled()) {
                // The caller frees mappings and tries again (the heap tracker).
                t_protect_failed = true;
                return;
            }
        }
        ASSERT_MSG(ret == 0, "mprotect failed: {}", strerror(errno));
    }

    void EnableDirectMappedAddress() {
        virtual_base = nullptr;
    }

    const size_t backing_size; ///< Size of the backing memory in bytes
    const size_t virtual_size; ///< Size of the virtual address placeholder in bytes
    const size_t seen_words; ///< Words of seen_data (one bit per 4 KiB backing page)
    /// Pages seen holding data since last punch; made on the first hole check (SeenBits)
    mutable std::unique_ptr<std::atomic<u64>[]> seen_data;
    mutable std::atomic<std::atomic<u64>*> seen_bits{nullptr}; ///< seen_data once made
    mutable std::once_flag seen_once;

    u8* backing_base{reinterpret_cast<u8*>(MAP_FAILED)};
    u8* virtual_base{reinterpret_cast<u8*>(MAP_FAILED)};
    u8* virtual_map_base{reinterpret_cast<u8*>(MAP_FAILED)};

private:
    /// Release all resources in the object
    void Release() {
        {
            std::scoped_lock lock{g_census_owner_mutex};
            if (g_census_owner == this) {
                g_census_owner = nullptr;
            }
        }
        if (zero_census.joinable()) {
            zero_census.request_stop();
            zero_census.join();
        }
        if (page_states != nullptr) {
            munmap(page_states, page_states_size);
        }

        if (virtual_map_base != MAP_FAILED) {
            int ret = munmap(virtual_map_base, virtual_size);
            ASSERT_MSG(ret == 0, "munmap failed: {}", strerror(errno));
        }

        if (backing_base != MAP_FAILED) {
            int ret = munmap(backing_base, backing_size);
            ASSERT_MSG(ret == 0, "munmap failed: {}", strerror(errno));
        }

        if (fd != -1) {
            int ret = close(fd);
            ASSERT_MSG(ret == 0, "close failed: {}", strerror(errno));
        }
    }

    void AdjustMap(size_t* virtual_offset, size_t* length) {
        if (virtual_base != nullptr) {
            return;
        }

        // If we are direct mapped, we want to make sure we are operating on a region
        // that is in range of our virtual mapping.
        size_t intended_start = *virtual_offset;
        size_t intended_end = intended_start + *length;
        size_t address_space_start = reinterpret_cast<size_t>(virtual_map_base);
        size_t address_space_end = address_space_start + virtual_size;

        if (address_space_start > intended_end || intended_start > address_space_end) {
            *virtual_offset = 0;
            *length = 0;
        } else {
            *virtual_offset = (std::max)(intended_start, address_space_start);
            *length = (std::min)(intended_end, address_space_end) - *virtual_offset;
        }
    }

    static constexpr u32 PageRead = 1u << 0;
    static constexpr u32 PageWrite = 1u << 1;
    static constexpr u32 PageExecute = 1u << 2;
    static constexpr u32 PagePermissionMask = PageRead | PageWrite | PageExecute;
    static constexpr u32 PageMapped = 1u << 3;
    static constexpr u32 PageOffsetShift = 4;

    static u32 PermissionBits(MemoryPermission perms) {
        return (True(perms & MemoryPermission::Read) ? PageRead : 0u) |
               (True(perms & MemoryPermission::Write) ? PageWrite : 0u) |
               (True(perms & MemoryPermission::Execute) ? PageExecute : 0u);
    }

    static int ProtectionFlags(u32 bits) {
        int prot = PROT_NONE;
        if ((bits & PageRead) != 0) {
            prot |= PROT_READ;
        }
        if ((bits & PageWrite) != 0) {
            prot |= PROT_WRITE;
        }
#ifdef HAS_NCE
        if ((bits & PageExecute) != 0) {
            prot |= PROT_EXEC;
        }
#endif
        return prot;
    }

    struct HostPage {
        bool mapped;
        size_t host_offset;
        int prot;
    };

    size_t StateIndex(size_t virtual_offset) const {
        const size_t base = virtual_base != nullptr ? 0 : reinterpret_cast<size_t>(virtual_map_base);
        return (virtual_offset - base) / PageAlignment;
    }

    HostPage ResolveHostPage(size_t virtual_offset) const {
        const u32* const states = page_states + StateIndex(virtual_offset);
        const u32 first = states[0];
        const size_t host_offset = size_t(first >> PageOffsetShift) * PageAlignment;
        if ((first & PageMapped) == 0 || host_offset % host_page_size != 0) {
            return {};
        }
        u32 permissions = first & PagePermissionMask;
        for (size_t i = 1; i < host_page_size / PageAlignment; ++i) {
            const u32 state = states[i];
            if ((state & PageMapped) == 0 || (state >> PageOffsetShift) != (first >> PageOffsetShift) + i) {
                return {};
            }
            permissions &= state;
        }
        return {true, host_offset, ProtectionFlags(permissions)};
    }

    void UpdateHostPages(size_t virtual_offset, size_t length, bool remap) {
        const size_t begin = AlignDown(virtual_offset, host_page_size);
        const size_t end = AlignUp(virtual_offset + length, host_page_size);
        const auto apply = [&](size_t run_begin, size_t run_end, const HostPage& page) {
            u8* const address = virtual_base + run_begin;
            const size_t size = run_end - run_begin;
            if (MapsCensusEnabled()) [[unlikely]] {
                (remap ? g_maps_census.sys_mmap : g_maps_census.sys_mprotect)
                    .fetch_add(1, std::memory_order_relaxed);
            }
            if (!page.mapped) {
                if (remap) {
                    void* ret = mmap(address, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
                    if (ret == MAP_FAILED) {
                        NoteMappingFailure("mmap", size, PROT_NONE);
                    }
                    ASSERT_MSG(ret != MAP_FAILED, "mmap: {}", strerror(errno));
                }
            } else if (remap) {
                void* ret = mmap(address, size, page.prot, MAP_SHARED | MAP_FIXED, fd, off_t(page.host_offset));
                if (ret == MAP_FAILED) {
                    NoteMappingFailure("mmap", size, page.prot);
                }
                ASSERT_MSG(ret != MAP_FAILED, "mmap: {}", strerror(errno));
            } else {
                int ret = mprotect(address, size, page.prot);
                if (ret != 0) {
                    NoteMappingFailure("mprotect", size, page.prot);
                }
                ASSERT_MSG(ret == 0, "mprotect failed: {}", strerror(errno));
            }
        };
        size_t run_begin = begin;
        HostPage run = ResolveHostPage(begin);
        for (size_t offset = begin + host_page_size; offset < end; offset += host_page_size) {
            const HostPage page = ResolveHostPage(offset);
            const bool continues = page.mapped == run.mapped &&
                                   (!page.mapped || (page.prot == run.prot &&
                                                     page.host_offset == run.host_offset + (offset - run_begin)));
            if (!continues) {
                apply(run_begin, offset, run);
                run_begin = offset;
                run = page;
            }
        }
        apply(run_begin, end, run);
    }

    int fd{-1}; // memfd file descriptor, -1 is the error value of memfd_create
    FreeRegionManager free_manager{};
    size_t host_page_size{PageAlignment};
    u32* page_states{};
    size_t page_states_size{};
    std::mutex page_states_mutex;
    std::jthread zero_census;   ///< DUFOLIUM_TEST_ZERO_PAGE_CENSUS, stopped in Release
    /// DUFOLIUM_TEST_ZERO_PAGEOUT: per backing page, the guest view page that maps it last (+1)
    std::unique_ptr<std::atomic<u32>[]> zero_reverse;
    std::unique_ptr<std::atomic<u8>[]> zero_marks; ///< DUFOLIUM_TEST_ZERO_PAGEOUT page marks
    int pagemap_fd = -1; ///< DUFOLIUM_TEST_ZERO_PAGEOUT: /proc/self/pagemap, never closed
    /// DUFOLIUM_TEST_ZERO_PAGEOUT_AGE: per backing page, census passes in a row it was all-zero
    std::unique_ptr<u8[]> zero_seen;

public:
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: the file-backed guest memory LogGuestBackingSwap reads;
    /// set and cleared under g_census_owner_mutex, which the reader holds while it reads.
    static inline Impl* g_census_owner = nullptr;
    static inline std::mutex g_census_owner_mutex;

    /// Bytes of the backing file: holes (never written or punched), in RAM (mincore on the
    /// backing view, in 64 MiB steps), and the rest, which is in swap.
    void LogBackingSwap() const {
        const auto begin = std::chrono::steady_clock::now();
        const u64 holes = HoleBytes(0, backing_size);
        constexpr size_t Step = size_t{64} << 20;
        const size_t page = ZeroPage;
        std::vector<unsigned char> resident(Step / page);
        u64 in_ram = 0;
        u64 failed = 0;
        for (size_t offset = 0; offset < backing_size; offset += Step) {
            const size_t length = (std::min)(Step, backing_size - offset);
            if (mincore(backing_base + offset, length, resident.data()) != 0) {
                ++failed;
                continue;
            }
            for (size_t i = 0; i < length / page; ++i) {
                in_ram += (resident[i] & 1) != 0 ? page : 0;
            }
        }
        const u64 data = backing_size - (std::min<u64>)(holes, backing_size);
        const u64 swapped = data - (std::min)(in_ram, data);
        LOG_INFO(Common_Memory,
                 "Memory holders Q10: game memory file {} MiB: holes {} MiB, data {} MiB = in RAM "
                 "{} MiB + in swap {} MiB (data - in RAM); {} steps mincore refused; read in {} ms "
                 "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
                 backing_size >> 20, holes >> 20, data >> 20, in_ram >> 20, swapped >> 20, failed,
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - begin)
                     .count());
    }
};

bool HoleRunsAsZero() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO");
        const bool result = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Common_Memory, "Hole runs as zero: {} (DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO={})",
                 result ? "on" : "off", value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

bool ZeroWritesIntoHoles() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES");
        const bool result = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Common_Memory,
                 "Zero writes into holes: {} (DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES={})",
                 result ? "on" : "off", value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

void NoteZeroWritesIntoHoles(u64 bytes, u64 skipped, u64 ns) {
    static std::atomic<u64> writes{0}, written{0}, left_out{0}, total_ns{0};
    static std::atomic<s64> next_log_ns{0};
    writes.fetch_add(1, std::memory_order_relaxed);
    written.fetch_add(bytes, std::memory_order_relaxed);
    left_out.fetch_add(skipped, std::memory_order_relaxed);
    total_ns.fetch_add(ns, std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = next_log_ns.load(std::memory_order_relaxed);
    constexpr s64 Window = 10'000'000'000;
    if (due == 0) {
        next_log_ns.compare_exchange_strong(due, now + Window, std::memory_order_relaxed);
        return;
    }
    if (now < due || !next_log_ns.compare_exchange_strong(due, now + Window,
                                                          std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(Common_Memory,
             "Zero writes into holes in 10 s (DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES): {} writes, {} "
             "MiB written, {} MiB of zeros left out of never-held pages; {} ms",
             writes.exchange(0, std::memory_order_relaxed),
             written.exchange(0, std::memory_order_relaxed) >> 20,
             left_out.exchange(0, std::memory_order_relaxed) >> 20,
             total_ns.exchange(0, std::memory_order_relaxed) / 1'000'000);
}

void NoteHoleRunsRead(bool texture, u64 bytes, u64 zeroed, u64 ns) {
    static std::atomic<u64> texture_reads{0}, buffer_reads{0}, read_bytes{0}, zero_bytes{0},
        total_ns{0};
    static std::atomic<s64> next_log_ns{0};
    (texture ? texture_reads : buffer_reads).fetch_add(1, std::memory_order_relaxed);
    read_bytes.fetch_add(bytes, std::memory_order_relaxed);
    zero_bytes.fetch_add(zeroed, std::memory_order_relaxed);
    total_ns.fetch_add(ns, std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = next_log_ns.load(std::memory_order_relaxed);
    constexpr s64 Window = 10'000'000'000;
    if (due == 0) {
        next_log_ns.compare_exchange_strong(due, now + Window, std::memory_order_relaxed);
        return;
    }
    if (now < due || !next_log_ns.compare_exchange_strong(due, now + Window,
                                                          std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(Common_Memory,
             "Hole runs as zero in 10 s (DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO): {} texture reads, {} "
             "buffer reads, {} MiB read, {} MiB of never-held pages zero-filled without a read; "
             "{} ms",
             texture_reads.exchange(0, std::memory_order_relaxed),
             buffer_reads.exchange(0, std::memory_order_relaxed),
             read_bytes.exchange(0, std::memory_order_relaxed) >> 20,
             zero_bytes.exchange(0, std::memory_order_relaxed) >> 20,
             total_ns.exchange(0, std::memory_order_relaxed) / 1'000'000);
}

void LogGuestBackingSwap() {
    std::scoped_lock lock{HostMemory::Impl::g_census_owner_mutex};
    if (HostMemory::Impl::g_census_owner != nullptr) {
        HostMemory::Impl::g_census_owner->LogBackingSwap();
    }
}

HostMemory::HostMemory(size_t backing_size_, size_t virtual_size_)
    : backing_size(allocation_test_control ? allocation_test_control->backing_size : backing_size_)
    , virtual_size(allocation_test_control ? allocation_test_control->virtual_size : virtual_size_)
    , num_granules(Common::DivCeil(backing_size, size_t{1} << GranuleShift))
{
    granules = std::make_unique<std::atomic<u8>[]>(num_granules);
    // Try to allocate a fastmem arena.
    impl = std::make_unique<HostMemory::Impl>(AlignUp(backing_size, PageAlignment), AlignUp(virtual_size, PageAlignment) + HugePageSize);
    if (impl->Init()) {
        backing_base = impl->backing_base;
        virtual_base = impl->virtual_base;
        if (virtual_base) {
            // Ensure the virtual base is aligned to the L2 block size.
            virtual_base = reinterpret_cast<u8*>(Common::AlignUp(uintptr_t(virtual_base), HugePageSize));
            virtual_base_offset = virtual_base - impl->virtual_base;
        }
    } else {
        LOG_WARNING(HW_Memory, "Platform can support fastmem, but can't create it");
        fallback_buffer = true;
        backing_base = static_cast<u8*>(impl->Allocate(backing_size));
        virtual_base = nullptr;
        impl.reset();
    }
}

HostMemory::~HostMemory() {
    if (fallback_buffer && backing_base) {
        munmap(backing_base, backing_size);
    }
}

HostMemory::HostMemory(HostMemory&& other) noexcept {
    Swap(other);
}

HostMemory& HostMemory::operator=(HostMemory&& other) noexcept {
    HostMemory replacement{std::move(other)};
    Swap(replacement);
    return *this;
}

void HostMemory::Swap(HostMemory& other) noexcept {
    std::swap(backing_size, other.backing_size);
    std::swap(virtual_size, other.virtual_size);
    std::swap(impl, other.impl);
    std::swap(backing_base, other.backing_base);
    std::swap(virtual_base, other.virtual_base);
    std::swap(virtual_base_offset, other.virtual_base_offset);
    std::swap(granules, other.granules);
    std::swap(num_granules, other.num_granules);
    std::swap(fallback_buffer, other.fallback_buffer);
}

namespace {
/// DUFOLIUM_PROTECT_STATS=1 (measure only): a shadow of the permission each page last got from
/// Protect, to count protect calls that ask for the permission every page already has. Pages
/// that Map or Unmap touched are unknown again.
struct ProtectShadow {
    static constexpr size_t LeafBits = 16;
    static constexpr size_t TopEntries = size_t{1} << 20;
    std::array<std::atomic<std::atomic<u8>*>, TopEntries> top{};
    std::atomic<u64> calls{};
    std::atomic<u64> redundant{};
    std::atomic<u64> redundant_to_rw{};
    std::atomic<u64> redundant_ns{};
    std::atomic<u64> all_ns{};
    std::atomic<u64> next_log_ns{};

    static bool Enabled() {
        static const bool on = [] {
            const char* const value = std::getenv("DUFOLIUM_PROTECT_STATS");
            return value != nullptr && value[0] == '1';
        }();
        return on;
    }

    std::atomic<u8>* Leaf(size_t page) {
        const size_t index = (page >> LeafBits) & (TopEntries - 1);
        std::atomic<u8>* leaf = top[index].load(std::memory_order_acquire);
        if (leaf == nullptr) {
            auto* const fresh = new std::atomic<u8>[size_t{1} << LeafBits]{};
            if (top[index].compare_exchange_strong(leaf, fresh, std::memory_order_acq_rel)) {
                leaf = fresh;
            } else {
                delete[] fresh;
            }
        }
        return leaf;
    }

    /// Stores state (0 = unknown) for every page; returns whether all had it before.
    bool Set(size_t offset, size_t length, u8 state) {
        bool same = state != 0;
        const size_t first = offset >> 12;
        const size_t last = (offset + length - 1) >> 12;
        for (size_t page = first; page <= last; ++page) {
            std::atomic<u8>& slot = Leaf(page)[page & ((size_t{1} << LeafBits) - 1)];
            same &= slot.exchange(state, std::memory_order_relaxed) == state;
        }
        return same;
    }
};

ProtectShadow& Shadow() {
    static auto* const shadow = new ProtectShadow;
    return *shadow;
}

u64 ShadowNowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}
} // Anonymous namespace

void HostMemory::Map(size_t virtual_offset, size_t host_offset, size_t length, MemoryPermission perms, bool separate_heap) {
    if (MapsCensusEnabled()) [[unlikely]] {
        g_maps_census.map_calls.fetch_add(1, std::memory_order_relaxed);
    }
    ASSERT(virtual_offset % PageAlignment == 0);
    ASSERT(host_offset % PageAlignment == 0);
    ASSERT(length % PageAlignment == 0);
    ASSERT(virtual_offset + length <= virtual_size);
    ASSERT(host_offset + length <= backing_size);
    if (length == 0 || !virtual_base || !impl) {
        return;
    }
    impl->Map(virtual_offset + virtual_base_offset, host_offset, length, perms);
    if (ProtectShadow::Enabled()) [[unlikely]] {
        Shadow().Set(virtual_offset, length, 0);
    }
}

void HostMemory::Unmap(size_t virtual_offset, size_t length, bool separate_heap) {
    if (MapsCensusEnabled()) [[unlikely]] {
        g_maps_census.unmap_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (length != 0 && ProtectShadow::Enabled()) [[unlikely]] {
        Shadow().Set(virtual_offset, length, 0);
    }
    ASSERT(virtual_offset % PageAlignment == 0);
    ASSERT(length % PageAlignment == 0);
    ASSERT(virtual_offset + length <= virtual_size);
    if (length == 0 || !virtual_base || !impl) {
        return;
    }
    impl->Unmap(virtual_offset + virtual_base_offset, length);
}

bool HostMemory::ProtectSurviveEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_PROTECT_SURVIVE");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_Memory, "A page protection that fails for want of mappings: {}",
                 on ? "frees separate-heap maps and tries again (DUFOLIUM_PERF_PROTECT_SURVIVE=1)"
                    : "stops the process (default)");
        return on;
    }();
    return enabled;
}

bool HostMemory::TakeProtectFailure() {
    return std::exchange(t_protect_failed, false);
}

void HostMemory::Protect(size_t virtual_offset, size_t length, MemoryPermission perm,
                         MapCaller caller) {
    ASSERT(virtual_offset % PageAlignment == 0);
    ASSERT(length % PageAlignment == 0);
    ASSERT(virtual_offset + length <= virtual_size);
    if (length == 0 || !virtual_base || !impl) {
        return;
    }
    g_protect_calls.fetch_add(1, std::memory_order_relaxed);
    g_protect_bytes.fetch_add(length, std::memory_order_relaxed);
    if (MapsCensusEnabled()) [[unlikely]] {
        g_maps_census.protect[static_cast<size_t>(caller)].fetch_add(1, std::memory_order_relaxed);
    }
    const bool read = True(perm & MemoryPermission::Read);
    const bool write = True(perm & MemoryPermission::Write);
    const bool execute = True(perm & MemoryPermission::Execute);
    if (!ProtectShadow::Enabled()) [[likely]] {
        impl->Protect(virtual_offset + virtual_base_offset, length, read, write, execute);
        return;
    }
    ProtectShadow& shadow = Shadow();
    const u8 state = static_cast<u8>(0x8 | (read ? 1 : 0) | (write ? 2 : 0) | (execute ? 4 : 0));
    const bool redundant = shadow.Set(virtual_offset, length, state);
    const u64 begin = ShadowNowNs();
    impl->Protect(virtual_offset + virtual_base_offset, length, read, write, execute);
    const u64 end = ShadowNowNs();
    shadow.calls.fetch_add(1, std::memory_order_relaxed);
    shadow.all_ns.fetch_add(end - begin, std::memory_order_relaxed);
    if (redundant) {
        shadow.redundant.fetch_add(1, std::memory_order_relaxed);
        shadow.redundant_to_rw.fetch_add(read && write ? 1 : 0, std::memory_order_relaxed);
        shadow.redundant_ns.fetch_add(end - begin, std::memory_order_relaxed);
    }
    u64 due = shadow.next_log_ns.load(std::memory_order_relaxed);
    if (due == 0) {
        shadow.next_log_ns.compare_exchange_strong(due, end + 10'000'000'000ULL,
                                                   std::memory_order_relaxed);
    } else if (end >= due && shadow.next_log_ns.compare_exchange_strong(
                                 due, end + 10'000'000'000ULL, std::memory_order_relaxed)) {
        const u64 calls = shadow.calls.exchange(0, std::memory_order_relaxed);
        const u64 same = shadow.redundant.exchange(0, std::memory_order_relaxed);
        const u64 same_rw = shadow.redundant_to_rw.exchange(0, std::memory_order_relaxed);
        const u64 same_ns = shadow.redundant_ns.exchange(0, std::memory_order_relaxed);
        const u64 all_ns = shadow.all_ns.exchange(0, std::memory_order_relaxed);
        LOG_INFO(Common_Memory,
                 "Protect calls in 10 s (DUFOLIUM_PROTECT_STATS): {} taking {} ms; {} asked for "
                 "the permission every page already had ({} of them read-write), taking {} ms",
                 calls, all_ns / 1'000'000, same, same_rw, same_ns / 1'000'000);
    }
}

/// DUFOLIUM_TEST_PAGE_PUNCH=1 (off when unset or 0): guest backing is handed back to the kernel in
/// 4 KiB pages, not only in whole 64 KiB granules, when the guest kernel frees pages and when a
/// fresh allocation clears pages that may hold old data (a memset there makes the host commit
/// every page, even ones the game never touches).
[[nodiscard]] static bool IsPagePunchEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PAGE_PUNCH");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Common_Memory, "Page punch: {} (DUFOLIUM_TEST_PAGE_PUNCH={})", on ? "on" : "off",
                 value != nullptr ? value : "unset");
        return on;
    }();
    return enabled;
}

namespace {
struct PagePunchCounters {
    std::atomic<u64> clear_bytes{};
    std::atomic<u64> clear_calls{};
    std::atomic<u64> free_bytes{};
    std::atomic<u64> free_calls{};
    std::atomic<u64> failed{};
    std::atomic<u64> next_log_ns{};
};
PagePunchCounters page_punch;

void NotePagePunch(std::atomic<u64>& bytes, std::atomic<u64>& calls, size_t punched) {
    bytes.fetch_add(punched, std::memory_order_relaxed);
    calls.fetch_add(1, std::memory_order_relaxed);
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    u64 due = page_punch.next_log_ns.load(std::memory_order_relaxed);
    if (due == 0) {
        page_punch.next_log_ns.compare_exchange_strong(due, now + 10'000'000'000ULL,
                                                       std::memory_order_relaxed);
        return;
    }
    if (now < due || !page_punch.next_log_ns.compare_exchange_strong(
                         due, now + 10'000'000'000ULL, std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(Common_Memory,
             "Page punch in 10 s (DUFOLIUM_TEST_PAGE_PUNCH): on clear {} KiB in {} calls, on free "
             "{} KiB in {} calls, {} failed (memset or kept instead)",
             page_punch.clear_bytes.exchange(0, std::memory_order_relaxed) >> 10,
             page_punch.clear_calls.exchange(0, std::memory_order_relaxed),
             page_punch.free_bytes.exchange(0, std::memory_order_relaxed) >> 10,
             page_punch.free_calls.exchange(0, std::memory_order_relaxed),
             page_punch.failed.exchange(0, std::memory_order_relaxed));
}
} // Anonymous namespace

void HostMemory::ClearBackingRegion(size_t physical_offset, size_t length, u32 fill_value) {
    if (length == 0) {
        return;
    }
    MarkUsed(physical_offset, length);
    if (fill_value != 0) {
        std::memset(backing_base + physical_offset, fill_value, length);
        MarkDirty(physical_offset, length);
        return;
    }
    // Fresh backing memory is zero and the host gives it no RAM until it's touched: clear only
    // the granules that may hold data (title 1's heap made the host commit every page of it).
    // A granule cleared in full is zero again.
    // Handing a whole granule back to the kernel frees its RAM; a memset would commit it.
    const bool punch = IsPunchEnabled();
    const size_t end = physical_offset + length;
    for (size_t offset = physical_offset; offset < end;) {
        const size_t index = offset >> GranuleShift;
        const size_t granule_begin = index << GranuleShift;
        const size_t granule_end = granule_begin + (size_t{1} << GranuleShift);
        const size_t clear_end = (std::min)(granule_end, end);
        if ((granules[index].load(std::memory_order_acquire) & GranuleDirty) != 0) {
            const bool whole = offset == granule_begin && clear_end == granule_end;
            bool cleared = false;
            cleared = whole && punch && impl && impl->PunchHole(granule_begin, granule_end - granule_begin);
            if (cleared) {
                punched_bytes.fetch_add(granule_end - granule_begin, std::memory_order_relaxed);
            } else if (!whole && punch && impl && IsPagePunchEnabled()) {
                // Part of a granule: punching zeroes it like the memset, without committing it.
                if (impl->PunchHole(offset, clear_end - offset)) {
                    cleared = true;
                    punched_bytes.fetch_add(clear_end - offset, std::memory_order_relaxed);
                    NotePagePunch(page_punch.clear_bytes, page_punch.clear_calls,
                                  clear_end - offset);
                } else {
                    page_punch.failed.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (!cleared) {
                std::memset(backing_base + offset, 0, clear_end - offset);
            }
            if (whole) {
                granules[index].fetch_and(static_cast<u8>(~GranuleDirty), std::memory_order_release);
            }
        }
        offset = clear_end;
    }
}

void HostMemory::MarkUsed(size_t physical_offset, size_t length) {
    if (length == 0) {
        return;
    }
    const size_t last = (physical_offset + length - 1) >> GranuleShift;
    for (size_t index = physical_offset >> GranuleShift; index <= last; ++index) {
        if ((granules[index].load(std::memory_order_relaxed) & GranuleUsed) == 0) {
            granules[index].fetch_or(GranuleUsed, std::memory_order_release);
        }
    }
}

void HostMemory::MarkDirty(size_t physical_offset, size_t length) {
    if (length == 0) {
        return;
    }
    const size_t last = (physical_offset + length - 1) >> GranuleShift;
    for (size_t index = physical_offset >> GranuleShift; index <= last; ++index) {
        granules[index].fetch_or(GranuleDirty, std::memory_order_release);
    }
}

void HostMemory::DecommitBackingRegion(size_t physical_offset, size_t length) {
    if (length == 0) {
        return;
    }
    static const bool free_punch = [] {
        const char* value = std::getenv("DUFOLIUM_FREE_PUNCH");
        return value == nullptr || value[0] != '0';
    }();
    if (!free_punch || !IsPunchEnabled() || !impl) {
        return;
    }
    const size_t granule_size = size_t{1} << GranuleShift;
    const size_t end = physical_offset + length;
    if (IsPagePunchEnabled()) {
        // Every freed page goes back to the kernel; only granules freed whole become clean,
        // the rest stay dirty (they may still hold data outside this run).
        const size_t page_begin = AlignUp(physical_offset, PageAlignment);
        const size_t page_end = AlignDown(end, PageAlignment);
        if (page_end <= page_begin) {
            return;
        }
        if (!impl->PunchHole(page_begin, page_end - page_begin)) {
            page_punch.failed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const size_t clean_begin = AlignUp(page_begin, granule_size);
        const size_t clean_end = AlignDown(page_end, granule_size);
        for (size_t index = clean_begin >> GranuleShift; index < (clean_end >> GranuleShift);
             ++index) {
            granules[index].fetch_and(static_cast<u8>(~GranuleDirty), std::memory_order_release);
        }
        punched_bytes.fetch_add(page_end - page_begin, std::memory_order_relaxed);
        NotePagePunch(page_punch.free_bytes, page_punch.free_calls, page_end - page_begin);
        return;
    }
    const size_t punch_begin = AlignUp(physical_offset, granule_size);
    const size_t punch_end = AlignDown(end, granule_size);
    if (punch_end <= punch_begin) {
        return;
    }
    const size_t punch_size = punch_end - punch_begin;
    if (!impl->PunchHole(punch_begin, punch_size)) {
        return;
    }
    const size_t first_granule = punch_begin >> GranuleShift;
    const size_t last_granule = (punch_end >> GranuleShift) - 1;
    for (size_t index = first_granule; index <= last_granule; ++index) {
        granules[index].fetch_and(static_cast<u8>(~GranuleDirty), std::memory_order_release);
    }
    punched_bytes.fetch_add(punch_size, std::memory_order_relaxed);
}

u64 HostMemory::CopyHolesAsZero(size_t physical_offset, u8* dest, size_t length) const {
    if (!impl) {
        std::memcpy(dest, backing_base + physical_offset, length);
        return 0;
    }
    return impl->CopyHolesAsZero(physical_offset, dest, length);
}

u64 HostMemory::CopyIntoSkippingZeroHoles(size_t physical_offset, const u8* src,
                                          size_t length) const {
    if (!impl) {
        std::memcpy(backing_base + physical_offset, src, length);
        return 0;
    }
    return impl->CopyIntoSkippingZeroHoles(physical_offset, src, length);
}

bool HostMemory::IsAllHole(size_t physical_offset, size_t length) const {
    return impl && impl->IsAllHole(physical_offset, length);
}

u64 HostMemory::HoleBytes(size_t physical_offset, size_t length) const {
    return impl ? impl->HoleBytes(physical_offset, length) : 0;
}

u64 HostMemory::ConsumePunchedBytes() {
    return punched_bytes.exchange(0, std::memory_order_acq_rel);
}

void HostMemory::ForgetContents() {
    for (size_t index = 0; index < num_granules; ++index) {
        if ((granules[index].load(std::memory_order_relaxed) & GranuleUsed) != 0) {
            granules[index].fetch_or(GranuleDirty, std::memory_order_release);
        }
    }
}

const u8* HostMemory::GuestViewPointer(size_t virtual_offset) const noexcept {
    if (!impl) {
        return virtual_base != nullptr ? virtual_base + virtual_offset : nullptr;
    }
    // Same address Impl::Map hands to mmap: its base (nullptr when direct mapped) plus the
    // offset Map adds.
    return reinterpret_cast<const u8*>(reinterpret_cast<uintptr_t>(impl->virtual_base) +
                                       virtual_base_offset + virtual_offset);
}

void HostMemory::EnableDirectMappedAddress() {
    if (impl) {
        impl->EnableDirectMappedAddress();
        virtual_size += reinterpret_cast<uintptr_t>(virtual_base);
    }
}

} // namespace Common
