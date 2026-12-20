// SPDX-FileCopyrightText: Copyright 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/malloc_big_sites.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#if defined(__linux__)
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "common/logging.h"

namespace Common {

#if defined(__linux__) && (defined(__aarch64__) || defined(__x86_64__))

namespace {

#if defined(__aarch64__)
constexpr unsigned JumpSlotType = R_AARCH64_JUMP_SLOT;
#else
constexpr unsigned JumpSlotType = R_X86_64_JUMP_SLOT;
#endif

using MallocFn = void* (*)(size_t);
using CallocFn = void* (*)(size_t, size_t);
using ReallocFn = void* (*)(void*, size_t);
using FreeFn = void (*)(void*);
using PosixMemalignFn = int (*)(void**, size_t, size_t);
using AlignedFn = void* (*)(size_t, size_t);
using UsableFn = size_t (*)(const void*);

struct RealFunctions {
    MallocFn malloc{};
    CallocFn calloc{};
    ReallocFn realloc{};
    FreeFn free{};
    PosixMemalignFn posix_memalign{};
    AlignedFn aligned_alloc{};
    AlignedFn memalign{};
    UsableFn usable{};
};
RealFunctions g_real;
size_t g_min_bytes{};

constexpr size_t Frames = 4;
constexpr size_t Capacity = size_t{1} << 15; // power of two, linear probing
constexpr size_t TopSites = 12;

struct Record {
    uintptr_t ptr; // 0 = empty slot
    size_t size;
    uintptr_t frames[Frames];
};

Record* g_table{};    // Capacity records, mmap'd so the table itself is not a malloc
Record* g_snapshot{}; // copy taken by the report thread
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
size_t g_live{};
std::atomic<uint64_t> g_noted{};
std::atomic<uint64_t> g_noted_bytes{};
std::atomic<uint64_t> g_table_full{};
uint32_t g_slots_patched{};
uint32_t g_libraries_patched{};

void Lock() {
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
}
void Unlock() {
    g_lock.clear(std::memory_order_release);
}

size_t Slot(uintptr_t ptr) {
    return static_cast<size_t>((ptr >> 4) * 0x9E3779B97F4A7C15ULL) & (Capacity - 1);
}

uintptr_t Strip(uintptr_t address) {
    return address & 0x00FFFFFFFFFFFFFFULL; // top-byte tags (TBI/MTE)
}

/// The hook's return address (in the library that called the allocator) and up to Frames - 1
/// callers above it, through the frame records (x29 chain) from the hook's own frame. Each step
/// must go up the same stack by less than 64 KiB and stay 16-byte aligned, else the walk stops:
/// guest fibers and code built without frame pointers end the chain instead of being read.
void Capture(uintptr_t (&frames)[Frames], uintptr_t return_address, void* hook_frame) {
    std::fill(std::begin(frames), std::end(frames), uintptr_t{0});
    frames[0] = Strip(return_address);
    auto* fp = static_cast<uintptr_t*>(hook_frame);
    for (size_t level = 1; level < Frames && fp != nullptr; ++level) {
        const auto next = reinterpret_cast<uintptr_t*>(fp[0]);
        const uintptr_t here = reinterpret_cast<uintptr_t>(fp);
        const uintptr_t there = reinterpret_cast<uintptr_t>(next);
        if (there <= here || there - here > (64 << 10) || (there & 15) != 0) {
            break;
        }
        frames[level] = Strip(next[1]);
        fp = next;
    }
}

__attribute__((noinline)) void Note(void* ptr, size_t size, uintptr_t return_address,
                                    void* hook_frame) {
    if (ptr == nullptr) {
        return;
    }
    Record record{};
    record.ptr = reinterpret_cast<uintptr_t>(ptr);
    record.size = size;
    Capture(record.frames, return_address, hook_frame);
    g_noted.fetch_add(1, std::memory_order_relaxed);
    g_noted_bytes.fetch_add(size, std::memory_order_relaxed);
    Lock();
    if (g_live + 1 >= Capacity / 2) {
        Unlock();
        g_table_full.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    size_t slot = Slot(record.ptr);
    while (g_table[slot].ptr != 0 && g_table[slot].ptr != record.ptr) {
        slot = (slot + 1) & (Capacity - 1);
    }
    if (g_table[slot].ptr == 0) {
        ++g_live;
    }
    g_table[slot] = record;
    Unlock();
}

/// Removes a block by address (linear probing, backward-shift delete: no tombstones).
void Erase(uintptr_t ptr) {
    Lock();
    size_t slot = Slot(ptr);
    while (g_table[slot].ptr != 0 && g_table[slot].ptr != ptr) {
        slot = (slot + 1) & (Capacity - 1);
    }
    if (g_table[slot].ptr == 0) {
        Unlock();
        return;
    }
    --g_live;
    size_t hole = slot;
    size_t next = (slot + 1) & (Capacity - 1);
    while (g_table[next].ptr != 0) {
        const size_t home = Slot(g_table[next].ptr);
        const bool moves = hole <= next ? (home <= hole || home > next) : (home <= hole && home > next);
        if (moves) {
            g_table[hole] = g_table[next];
            hole = next;
        }
        next = (next + 1) & (Capacity - 1);
    }
    g_table[hole].ptr = 0;
    Unlock();
}

void Forget(void* ptr) {
    if (ptr != nullptr && g_real.usable(ptr) >= g_min_bytes) {
        Erase(reinterpret_cast<uintptr_t>(ptr));
    }
}

#define RETURN_AND_FRAME                                                                          \
    reinterpret_cast<uintptr_t>(__builtin_return_address(0)), __builtin_frame_address(0)

void* HookMalloc(size_t size) {
    void* const ptr = g_real.malloc(size);
    if (size >= g_min_bytes) [[unlikely]] {
        Note(ptr, size, RETURN_AND_FRAME);
    }
    return ptr;
}

void* HookCalloc(size_t count, size_t size) {
    void* const ptr = g_real.calloc(count, size);
    size_t bytes = 0;
    if (!__builtin_mul_overflow(count, size, &bytes) && bytes >= g_min_bytes) [[unlikely]] {
        Note(ptr, bytes, RETURN_AND_FRAME);
    }
    return ptr;
}

void* HookRealloc(void* old, size_t size) {
    const bool old_big = old != nullptr && g_real.usable(old) >= g_min_bytes;
    void* const ptr = g_real.realloc(old, size);
    if (old_big && (ptr != nullptr || size == 0)) {
        Erase(reinterpret_cast<uintptr_t>(old));
    }
    if (size >= g_min_bytes) [[unlikely]] {
        Note(ptr, size, RETURN_AND_FRAME);
    }
    return ptr;
}

void HookFree(void* ptr) {
    Forget(ptr);
    g_real.free(ptr);
}

int HookPosixMemalign(void** out, size_t alignment, size_t size) {
    const int result = g_real.posix_memalign(out, alignment, size);
    if (result == 0 && size >= g_min_bytes) [[unlikely]] {
        Note(*out, size, RETURN_AND_FRAME);
    }
    return result;
}

void* HookAlignedAlloc(size_t alignment, size_t size) {
    void* const ptr = g_real.aligned_alloc(alignment, size);
    if (size >= g_min_bytes) [[unlikely]] {
        Note(ptr, size, RETURN_AND_FRAME);
    }
    return ptr;
}

void* HookMemalign(size_t alignment, size_t size) {
    void* const ptr = g_real.memalign(alignment, size);
    if (size >= g_min_bytes) [[unlikely]] {
        Note(ptr, size, RETURN_AND_FRAME);
    }
    return ptr;
}

#undef RETURN_AND_FRAME

struct Replacement {
    const char* name;
    void* hook;
};

const Replacement* Find(const char* name) {
    static const Replacement replacements[] = {
        {"malloc", reinterpret_cast<void*>(&HookMalloc)},
        {"calloc", reinterpret_cast<void*>(&HookCalloc)},
        {"realloc", reinterpret_cast<void*>(&HookRealloc)},
        {"free", reinterpret_cast<void*>(&HookFree)},
        {"posix_memalign", reinterpret_cast<void*>(&HookPosixMemalign)},
        {"aligned_alloc", reinterpret_cast<void*>(&HookAlignedAlloc)},
        {"memalign", reinterpret_cast<void*>(&HookMemalign)},
    };
    for (const Replacement& replacement : replacements) {
        if (std::strcmp(replacement.name, name) == 0) {
            return &replacement;
        }
    }
    return nullptr;
}

bool Skipped(const char* path) {
    if (path == nullptr || path[0] == '\0') {
        return true; // the executable itself (app_process) and the vdso
    }
    const char* const slash = std::strrchr(path, '/');
    const char* const name = slash != nullptr ? slash + 1 : path;
    // The allocator's own library and the loader: their calls are the allocator itself.
    static constexpr const char* skip[] = {"libc.so", "libc.so.6", "libdl.so", "libdl.so.2",
                                           "ld-android.so", "linker64", "libc_malloc_debug.so",
                                           "libc_malloc_hooks.so"};
    for (const char* skipped : skip) {
        if (std::strcmp(name, skipped) == 0) {
            return true;
        }
    }
    return std::strncmp(name, "ld-linux", 8) == 0 || std::strstr(name, "vdso") != nullptr;
}

int PatchObject(dl_phdr_info* info, size_t, void*) {
    if (Skipped(info->dlpi_name)) {
        return 0;
    }
    const ElfW(Addr) base = info->dlpi_addr;
    const ElfW(Dyn)* dynamic = nullptr;
    uintptr_t relro_begin = 0;
    uintptr_t relro_end = 0;
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr)& phdr = info->dlpi_phdr[i];
        if (phdr.p_type == PT_DYNAMIC) {
            dynamic = reinterpret_cast<const ElfW(Dyn)*>(base + phdr.p_vaddr);
        } else if (phdr.p_type == PT_GNU_RELRO) {
            relro_begin = base + phdr.p_vaddr;
            relro_end = relro_begin + phdr.p_memsz;
        }
    }
    if (dynamic == nullptr) {
        return 0;
    }
    // Bionic leaves d_ptr unrelocated (an offset); glibc relocates it. Add the base when needed.
    const auto address = [base](ElfW(Addr) value) {
        return value < base ? base + value : value;
    };
    const ElfW(Sym)* symbols = nullptr;
    const char* strings = nullptr;
    const ElfW(Rela)* relocations = nullptr;
    size_t relocation_bytes = 0;
    bool rela = true;
    for (const ElfW(Dyn)* entry = dynamic; entry->d_tag != DT_NULL; ++entry) {
        switch (entry->d_tag) {
        case DT_SYMTAB:
            symbols = reinterpret_cast<const ElfW(Sym)*>(address(entry->d_un.d_ptr));
            break;
        case DT_STRTAB:
            strings = reinterpret_cast<const char*>(address(entry->d_un.d_ptr));
            break;
        case DT_JMPREL:
            relocations = reinterpret_cast<const ElfW(Rela)*>(address(entry->d_un.d_ptr));
            break;
        case DT_PLTRELSZ:
            relocation_bytes = entry->d_un.d_val;
            break;
        case DT_PLTREL:
            rela = entry->d_un.d_val == DT_RELA;
            break;
        default:
            break;
        }
    }
    if (symbols == nullptr || strings == nullptr || relocations == nullptr || !rela) {
        return 0;
    }
    const long page = sysconf(_SC_PAGESIZE);
    uint32_t patched = 0;
    for (size_t i = 0; i < relocation_bytes / sizeof(ElfW(Rela)); ++i) {
        const ElfW(Rela)& relocation = relocations[i];
        if (ELF64_R_TYPE(relocation.r_info) != JumpSlotType) {
            continue;
        }
        const ElfW(Sym)& symbol = symbols[ELF64_R_SYM(relocation.r_info)];
        const Replacement* const replacement = Find(strings + symbol.st_name);
        if (replacement == nullptr) {
            continue;
        }
        const uintptr_t slot = base + relocation.r_offset;
        if (reinterpret_cast<std::atomic<void*>*>(slot)->load(std::memory_order_relaxed) ==
            replacement->hook) {
            continue; // patched by an earlier scan
        }
        const uintptr_t page_begin = slot & ~static_cast<uintptr_t>(page - 1);
        const bool in_relro = slot >= relro_begin && slot < relro_end;
        if (mprotect(reinterpret_cast<void*>(page_begin), static_cast<size_t>(page),
                     PROT_READ | PROT_WRITE) != 0) {
            continue;
        }
        reinterpret_cast<std::atomic<void*>*>(slot)->store(replacement->hook,
                                                          std::memory_order_release);
        if (in_relro) {
            mprotect(reinterpret_cast<void*>(page_begin), static_cast<size_t>(page), PROT_READ);
        }
        ++patched;
    }
    if (patched != 0) {
        g_slots_patched += patched;
        ++g_libraries_patched;
    }
    return 0;
}

std::string Describe(uintptr_t address) {
    if (address == 0) {
        return "?";
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(address), &info) == 0 || info.dli_fname == nullptr) {
        return fmt::format("{:#x}", address);
    }
    const char* const slash = std::strrchr(info.dli_fname, '/');
    const char* const name = slash != nullptr ? slash + 1 : info.dli_fname;
    std::string text = fmt::format("{}+{:#x}", name,
                                   address - reinterpret_cast<uintptr_t>(info.dli_fbase));
    if (info.dli_sname != nullptr) {
        text += fmt::format("({})", info.dli_sname);
    }
    return text;
}

bool SameSite(const Record& a, const Record& b) {
    return std::equal(std::begin(a.frames), std::end(a.frames), std::begin(b.frames));
}

void Report() {
    Lock();
    size_t count = 0;
    for (size_t i = 0; i < Capacity; ++i) {
        if (g_table[i].ptr != 0) {
            g_snapshot[count++] = g_table[i];
        }
    }
    Unlock();
    std::sort(g_snapshot, g_snapshot + count, [](const Record& a, const Record& b) {
        return std::lexicographical_compare(std::begin(a.frames), std::end(a.frames),
                                            std::begin(b.frames), std::end(b.frames));
    });
    struct Site {
        size_t first;
        size_t blocks;
        uint64_t bytes;
    };
    Site top[TopSites]{};
    size_t sites = 0;
    uint64_t live_bytes = 0;
    for (size_t i = 0; i < count;) {
        Site site{i, 0, 0};
        while (i < count && SameSite(g_snapshot[site.first], g_snapshot[i])) {
            site.bytes += g_snapshot[i].size;
            ++site.blocks;
            ++i;
        }
        live_bytes += site.bytes;
        ++sites;
        size_t place = TopSites;
        while (place > 0 && (top[place - 1].blocks == 0 || top[place - 1].bytes < site.bytes)) {
            --place;
        }
        if (place < TopSites) {
            std::move_backward(top + place, top + TopSites - 1, top + TopSites);
            top[place] = site;
        }
    }
    LOG_INFO(Common_Memory,
             "Malloc big sites: {} KiB live in {} blocks of {} KiB or more at {} call sites; "
             "{} noted since start ({} MiB); table full {}",
             live_bytes >> 10, count, g_min_bytes >> 10, sites,
             g_noted.load(std::memory_order_relaxed),
             g_noted_bytes.load(std::memory_order_relaxed) >> 20,
             g_table_full.load(std::memory_order_relaxed));
    for (size_t i = 0; i < TopSites && top[i].blocks != 0; ++i) {
        const Record& record = g_snapshot[top[i].first];
        std::string chain;
        for (size_t frame = 0; frame < Frames && record.frames[frame] != 0; ++frame) {
            chain += frame == 0 ? "" : " < ";
            chain += Describe(record.frames[frame]);
        }
        if (chain.size() > 2400) {
            chain.resize(2400);
        }
        LOG_INFO(Common_Memory, "Malloc big sites #{}: {} KiB in {} blocks: {}", i + 1,
                 top[i].bytes >> 10, top[i].blocks, chain);
    }
}

} // Anonymous namespace

void StartMallocBigSites() {
    static std::atomic<bool> started{false};
    if (started.exchange(true)) {
        return;
    }
    const char* const value = std::getenv("DUFOLIUM_TEST_MALLOC_BIG_SITES");
    const unsigned long kib = value != nullptr ? std::strtoul(value, nullptr, 10) : 0;
    if (kib == 0) {
        LOG_INFO(Common_Memory,
                 "Malloc big sites: off (DUFOLIUM_TEST_MALLOC_BIG_SITES unset or 0)");
        return;
    }
    void* const libc = dlopen("libc.so", RTLD_NOW | RTLD_NOLOAD);
    void* const handle = libc != nullptr ? libc : RTLD_DEFAULT;
    g_real.malloc = reinterpret_cast<MallocFn>(dlsym(handle, "malloc"));
    g_real.calloc = reinterpret_cast<CallocFn>(dlsym(handle, "calloc"));
    g_real.realloc = reinterpret_cast<ReallocFn>(dlsym(handle, "realloc"));
    g_real.free = reinterpret_cast<FreeFn>(dlsym(handle, "free"));
    g_real.posix_memalign = reinterpret_cast<PosixMemalignFn>(dlsym(handle, "posix_memalign"));
    g_real.aligned_alloc = reinterpret_cast<AlignedFn>(dlsym(handle, "aligned_alloc"));
    g_real.memalign = reinterpret_cast<AlignedFn>(dlsym(handle, "memalign"));
    g_real.usable = reinterpret_cast<UsableFn>(dlsym(handle, "malloc_usable_size"));
    const size_t table_bytes = Capacity * sizeof(Record);
    void* const table = mmap(nullptr, table_bytes * 2, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (g_real.malloc == nullptr || g_real.calloc == nullptr || g_real.realloc == nullptr ||
        g_real.free == nullptr || g_real.posix_memalign == nullptr ||
        g_real.aligned_alloc == nullptr || g_real.memalign == nullptr ||
        g_real.usable == nullptr || table == MAP_FAILED) {
        LOG_WARNING(Common_Memory, "Malloc big sites: off, allocator functions or table missing");
        return;
    }
    g_table = static_cast<Record*>(table);
    g_snapshot = g_table + Capacity;
    g_min_bytes = static_cast<size_t>(std::min<unsigned long>(kib, 1UL << 20)) << 10;
    dl_iterate_phdr(&PatchObject, nullptr);
    LOG_INFO(Common_Memory,
             "Malloc big sites: on, blocks of {} KiB or more, {} allocator slots patched in {} "
             "libraries; report every 30 s (DUFOLIUM_TEST_MALLOC_BIG_SITES)",
             g_min_bytes >> 10, g_slots_patched, g_libraries_patched);
    std::thread([] {
        while (true) {
            std::this_thread::sleep_for(std::chrono::seconds{30});
            // Libraries loaded since the last scan (audio, codecs, a later device).
            const uint32_t before = g_libraries_patched;
            dl_iterate_phdr(&PatchObject, nullptr);
            if (g_libraries_patched != before) {
                LOG_INFO(Common_Memory, "Malloc big sites: {} more libraries patched ({} slots)",
                         g_libraries_patched - before, g_slots_patched);
            }
            Report();
        }
    }).detach();
}

#else

void StartMallocBigSites() {
    if (const char* const value = std::getenv("DUFOLIUM_TEST_MALLOC_BIG_SITES");
        value != nullptr && value[0] != '0') {
        LOG_INFO(Common_Memory, "Malloc big sites: not supported on this platform");
    }
}

#endif

} // namespace Common
