// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "common/alignment.h"
#include "common/logging.h"
#include "core/hle/kernel/k_page_bitmap.h"
#include "core/hle/kernel/k_spin_lock.h"
#include "core/hle/kernel/k_typed_address.h"
#include "core/hle/kernel/memory_types.h"
#include "core/hle/kernel/svc_results.h"

namespace Kernel {

class KDynamicPageManager {
public:
    class PageBuffer {
    private:
        u8 m_buffer[PageSize];
    };
    static_assert(sizeof(PageBuffer) == PageSize);

public:
    KDynamicPageManager() = default;
    KDynamicPageManager(const KDynamicPageManager&) = delete;
    KDynamicPageManager& operator=(const KDynamicPageManager&) = delete;
    ~KDynamicPageManager() {
        ReleaseLazyBacking();
    }

    /// DUFOLIUM_TEST_KERNEL_PAGES_LAZY=1 (a test, restart): the backing is an anonymous mapping,
    /// which reads as zero and takes no memory until a page is written, instead of a zero-filled
    /// vector. Initialize then skips its clears (the pages are already zero), so only the pages
    /// the kernel's slab heaps really take become resident. Off: the vector, as before.
    static bool LazyBacking() {
#if defined(__linux__) || defined(__ANDROID__)
        static const bool lazy = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_KERNEL_PAGES_LAZY");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(Kernel, "Kernel dynamic pages: backing made on first write = {} "
                             "(DUFOLIUM_TEST_KERNEL_PAGES_LAZY, a test)",
                     on ? 1 : 0);
            return on;
        }();
        return lazy;
#else
        return false;
#endif
    }

    template <typename T>
    T* GetPointer(KVirtualAddress addr) {
        return reinterpret_cast<T*>(m_backing + (addr - m_address));
    }

    template <typename T>
    const T* GetPointer(KVirtualAddress addr) const {
        return reinterpret_cast<T*>(m_backing + (addr - m_address));
    }

    Result Initialize(KVirtualAddress memory, size_t size, size_t align) {
        // We need to have positive size.
        R_UNLESS(size > 0, ResultOutOfMemory);
        bool zeroed = false;
#if defined(__linux__) || defined(__ANDROID__)
        if (LazyBacking()) {
            ReleaseLazyBacking();
            void* const base = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (base != MAP_FAILED) {
                m_lazy_base = static_cast<u8*>(base);
                m_lazy_size = size;
                m_backing = m_lazy_base;
                zeroed = true;
                LOG_INFO(Kernel, "Kernel dynamic pages: {} KiB mapped, untouched until used",
                         size >> 10);
            }
        }
#endif
        if (!zeroed) {
            m_backing_memory.resize(size);
            m_backing = m_backing_memory.data();
        }

        // Set addresses.
        m_address = memory;
        m_aligned_address = Common::AlignDown(GetInteger(memory), align);

        // Calculate extents.
        const size_t managed_size = m_address + size - m_aligned_address;
        const size_t overhead_size = Common::AlignUp(
            KPageBitmap::CalculateManagementOverheadSize(managed_size / sizeof(PageBuffer)),
            sizeof(PageBuffer));
        R_UNLESS(overhead_size < size, ResultOutOfMemory);

        // Set tracking fields.
        m_size = Common::AlignDown(size - overhead_size, sizeof(PageBuffer));
        m_count = m_size / sizeof(PageBuffer);

        // Clear the management region (a fresh anonymous mapping is zero already).
        u64* management_ptr = GetPointer<u64>(m_address + size - overhead_size);
        if (!zeroed) {
            std::memset(management_ptr, 0, overhead_size);
        }

        // Initialize the bitmap.
        const size_t allocatable_region_size =
            (m_address + size - overhead_size) - m_aligned_address;
        ASSERT(allocatable_region_size >= sizeof(PageBuffer));

        m_page_bitmap.Initialize(management_ptr, allocatable_region_size / sizeof(PageBuffer));

        // Free the pages to the bitmap.
        for (size_t i = 0; i < m_count; i++) {
            // Ensure the freed page is all-zero (a fresh anonymous mapping is zero already).
            if (!zeroed) {
                std::memset(GetPointer<PageBuffer>(m_address) + i, 0, PageSize);
            }

            // Set the bit for the free page.
            m_page_bitmap.SetBit((m_address + (i * sizeof(PageBuffer)) - m_aligned_address) /
                                 sizeof(PageBuffer));
        }

        R_SUCCEED();
    }

    KVirtualAddress GetAddress() const {
        return m_address;
    }
    size_t GetSize() const {
        return m_size;
    }
    size_t GetUsed() const {
        return m_used;
    }
    size_t GetPeak() const {
        return m_peak;
    }
    size_t GetCount() const {
        return m_count;
    }

    PageBuffer* Allocate() {
        // Take the lock.
        // TODO(bunnei): We should disable interrupts here via KScopedInterruptDisable.
        KScopedSpinLock lk(m_lock);

        // Find a random free block.
        s64 soffset = m_page_bitmap.FindFreeBlock(true);
        if (soffset < 0) [[unlikely]] {
            return nullptr;
        }

        const size_t offset = static_cast<size_t>(soffset);

        // Update our tracking.
        m_page_bitmap.ClearBit(offset);
        m_peak = (std::max)(m_peak, (++m_used));
        ReportLazyResidentLocked();

        return GetPointer<PageBuffer>(m_aligned_address) + offset;
    }

    PageBuffer* Allocate(size_t count) {
        // Take the lock.
        // TODO(bunnei): We should disable interrupts here via KScopedInterruptDisable.
        KScopedSpinLock lk(m_lock);

        // Find a random free block.
        s64 soffset = m_page_bitmap.FindFreeRange(count);
        if (soffset < 0) [[likely]] {
            return nullptr;
        }

        const size_t offset = static_cast<size_t>(soffset);

        // Update our tracking.
        m_page_bitmap.ClearRange(offset, count);
        m_used += count;
        m_peak = (std::max)(m_peak, m_used);
        ReportLazyResidentLocked();

        return GetPointer<PageBuffer>(m_aligned_address) + offset;
    }

    void Free(PageBuffer* pb) {
        // Ensure all pages in the heap are zero.
        std::memset(pb, 0, PageSize);

        // Take the lock.
        // TODO(bunnei): We should disable interrupts here via KScopedInterruptDisable.
        KScopedSpinLock lk(m_lock);

        // Set the bit for the free page.
        size_t offset =
            (reinterpret_cast<uint64_t>(pb) - GetInteger(m_aligned_address)) / sizeof(PageBuffer);
        m_page_bitmap.SetBit(offset);

        // Decrement our used count.
        --m_used;
    }

private:
    KSpinLock m_lock;
    KPageBitmap m_page_bitmap;
    size_t m_used{};
    size_t m_peak{};
    size_t m_count{};
    KVirtualAddress m_address{};
    KVirtualAddress m_aligned_address{};
    size_t m_size{};

    /// With DUFOLIUM_TEST_KERNEL_PAGES_LAZY=1 only (log only): each time the peak of pages handed
    /// out passes another 1 MiB, one line with how much of the mapping is resident (mincore).
    /// The off path's zero-filled vector is resident in full (its size is in the "mapped" line).
    /// At most one line per MiB of the heap; nothing runs when the switch is off.
    void ReportLazyResidentLocked() {
#if defined(__linux__) || defined(__ANDROID__)
        if (m_lazy_base == nullptr || m_peak * sizeof(PageBuffer) < m_next_report_bytes) {
            return;
        }
        m_next_report_bytes = (m_peak * sizeof(PageBuffer) / (1u << 20) + 1) << 20;
        const long host_page = sysconf(_SC_PAGESIZE);
        if (host_page <= 0) {
            return;
        }
        const size_t pages = (m_lazy_size + host_page - 1) / static_cast<size_t>(host_page);
        std::vector<unsigned char> resident(pages);
        if (mincore(m_lazy_base, m_lazy_size, resident.data()) != 0) {
            return;
        }
        size_t in = 0;
        for (const unsigned char bit : resident) {
            in += bit & 1;
        }
        LOG_INFO(Kernel,
                 "Kernel dynamic pages: {} KiB of {} KiB mapped resident; peak handed out {} KiB "
                 "(DUFOLIUM_TEST_KERNEL_PAGES_LAZY, log only)",
                 in * static_cast<size_t>(host_page) >> 10, m_lazy_size >> 10,
                 m_peak * sizeof(PageBuffer) >> 10);
#endif
    }

    void ReleaseLazyBacking() {
#if defined(__linux__) || defined(__ANDROID__)
        if (m_lazy_base != nullptr) {
            munmap(m_lazy_base, m_lazy_size);
            m_lazy_base = nullptr;
            m_lazy_size = 0;
            m_backing = nullptr;
        }
#endif
    }

    // TODO(bunnei): Back by host memory until we emulate kernel virtual address space.
    std::vector<u8> m_backing_memory;
    u8* m_backing{};
    u8* m_lazy_base{};
    size_t m_lazy_size{};
    size_t m_next_report_bytes{};
};

} // namespace Kernel
