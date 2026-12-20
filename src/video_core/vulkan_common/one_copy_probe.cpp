// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__) || defined(__ANDROID__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/vulkan_common/one_copy_probe.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::OneCopyProbe {

namespace {

constexpr const char* FdExtension = "VK_KHR_external_memory_fd";
constexpr const char* DmaBufExtension = "VK_EXT_external_memory_dma_buf";
constexpr size_t ProbeSize = size_t{2} << 20;

#if defined(__linux__) || defined(__ANDROID__)
// linux/dma-heap.h, spelled out so the probe builds against any sysroot.
struct DmaHeapAllocationData {
    u64 len;
    u32 fd;
    u32 fd_flags;
    u64 heap_flags;
};
constexpr unsigned long DmaHeapIoctlAlloc = _IOWR('H', 0x0, DmaHeapAllocationData);

/// A dma-buf from the system heap, or -1 with the reason.
int AllocateFromHeap(std::string& why) {
    const int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap < 0) {
        why = fmt::format("open /dev/dma_heap/system: {}", std::strerror(errno));
        return -1;
    }
    DmaHeapAllocationData data{
        .len = ProbeSize,
        .fd = 0,
        .fd_flags = O_RDWR | O_CLOEXEC,
        .heap_flags = 0,
    };
    const int result = ioctl(heap, DmaHeapIoctlAlloc, &data);
    const int saved = errno;
    close(heap);
    if (result < 0) {
        why = fmt::format("heap alloc: {}", std::strerror(saved));
        return -1;
    }
    return static_cast<int>(data.fd);
}

/// A dma-buf behind an Android hardware buffer (BLOB, GPU data buffer), looked up at run time so
/// nothing new is linked; -1 with the reason. The returned fd is a dup the caller owns.
int AllocateFromHardwareBuffer(std::string& why) {
    void* const library = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        why = "libnativewindow.so not loaded";
        return -1;
    }
    struct Desc {
        u32 width, height, layers, format;
        u64 usage;
        u32 stride, rfu0;
        u64 rfu1;
    };
    struct NativeHandle {
        int version, num_fds, num_ints;
        int data[1];
    };
    using AllocateFn = int (*)(const Desc*, void**);
    using ReleaseFn = void (*)(void*);
    using HandleFn = const NativeHandle* (*)(const void*);
    const auto allocate = reinterpret_cast<AllocateFn>(dlsym(library, "AHardwareBuffer_allocate"));
    const auto release = reinterpret_cast<ReleaseFn>(dlsym(library, "AHardwareBuffer_release"));
    const auto handle_of =
        reinterpret_cast<HandleFn>(dlsym(library, "AHardwareBuffer_getNativeHandle"));
    if (allocate == nullptr || release == nullptr || handle_of == nullptr) {
        why = fmt::format("symbols: allocate {} release {} native handle {}", allocate != nullptr,
                          release != nullptr, handle_of != nullptr);
        return -1;
    }
    constexpr u32 FormatBlob = 0x21;
    constexpr u64 CpuReadOften = 3ULL;
    constexpr u64 CpuWriteOften = 3ULL << 4;
    constexpr u64 GpuDataBuffer = 1ULL << 24;
    const Desc desc{
        .width = static_cast<u32>(ProbeSize),
        .height = 1,
        .layers = 1,
        .format = FormatBlob,
        .usage = CpuReadOften | CpuWriteOften | GpuDataBuffer,
        .stride = 0,
        .rfu0 = 0,
        .rfu1 = 0,
    };
    void* buffer = nullptr;
    if (const int result = allocate(&desc, &buffer); result != 0 || buffer == nullptr) {
        why = fmt::format("hardware buffer allocate: {}", result);
        return -1;
    }
    const NativeHandle* const handle = handle_of(buffer);
    int fd = -1;
    if (handle == nullptr || handle->num_fds < 1) {
        why = "hardware buffer has no fd";
    } else {
        fd = fcntl(handle->data[0], F_DUPFD_CLOEXEC, 0);
        if (fd < 0) {
            why = fmt::format("dup: {}", std::strerror(errno));
        }
    }
    release(buffer); // the dup keeps the pages
    return fd;
}

std::string MemoryFlags(VkMemoryPropertyFlags flags) {
    std::string text;
    const auto add = [&](VkMemoryPropertyFlags bit, const char* name) {
        if ((flags & bit) != 0) {
            text += text.empty() ? name : fmt::format("+{}", name);
        }
    };
    add(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "device-local");
    add(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "host-visible");
    add(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "coherent");
    add(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "cached");
    return text.empty() ? std::string{"none"} : text;
}
#endif

} // Anonymous namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ONE_COPY_PROBE");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Render_Vulkan, "One-copy probe: {} (DUFOLIUM_TEST_ONE_COPY_PROBE={})",
                 on ? "on" : "off", value != nullptr ? value : "unset");
        return on;
    }();
    return enabled;
}

void AddExtensions(const std::set<std::string, std::less<>>& supported,
                   std::set<std::string, std::less<>>& loaded) {
    if (!Enabled()) {
        return;
    }
    for (const char* const name : {FdExtension, DmaBufExtension}) {
        if (supported.contains(name)) {
            loaded.insert(name);
        }
    }
}

void Run(const Device& device, bool extensions_loaded) {
    if (!Enabled()) {
        return;
    }
#if defined(__linux__) || defined(__ANDROID__)
    const auto begin = std::chrono::steady_clock::now();
    std::string heap_why;
    std::string hardware_why;
    const char* source = "system heap";
    int fd = AllocateFromHeap(heap_why);
    if (fd < 0) {
        source = "hardware buffer";
        fd = AllocateFromHardwareBuffer(hardware_why);
    }
    if (fd < 0) {
        LOG_INFO(Render_Vulkan,
                 "One-copy probe: no shareable memory ({}; {}) (DUFOLIUM_TEST_ONE_COPY_PROBE)",
                 heap_why, hardware_why);
        return;
    }
    // Two CPU views of the same pages, as guest RAM has (backing view and guest view).
    void* const first = mmap(nullptr, ProbeSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    void* const second = mmap(nullptr, ProbeSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    bool views_alias = false;
    if (first != MAP_FAILED && second != MAP_FAILED) {
        auto* const a = static_cast<u32*>(first);
        const auto* const b = static_cast<const u32*>(second);
        for (size_t i = 0; i < ProbeSize / sizeof(u32); i += 1024) {
            a[i] = static_cast<u32>(0x5A5A0000u + i);
        }
        views_alias = true;
        for (size_t i = 0; i < ProbeSize / sizeof(u32); i += 1024) {
            views_alias = views_alias && b[i] == static_cast<u32>(0x5A5A0000u + i);
        }
    }
    std::string vulkan = "not tried (extensions not loaded)";
    if (extensions_loaded && views_alias) {
        const vk::DeviceDispatch& dld = device.GetDispatchLoader();
        const VkDevice logical = *device.GetLogical();
        VkMemoryFdPropertiesKHR fd_properties{
            .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            .pNext = nullptr,
            .memoryTypeBits = 0,
        };
        const VkResult props_result =
            dld.vkGetMemoryFdPropertiesKHR != nullptr
                ? dld.vkGetMemoryFdPropertiesKHR(logical,
                                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                                 fd, &fd_properties)
                : VK_ERROR_EXTENSION_NOT_PRESENT;
        const VkExternalMemoryBufferCreateInfo external_ci{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        const VkBufferCreateInfo buffer_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &external_ci,
            .flags = 0,
            .size = ProbeSize,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        // What the driver says about importing a dma-buf for such a buffer (required before an
        // import: VUID-VkImportMemoryFdInfoKHR-handleType-00669).
        const VkPhysicalDeviceExternalBufferInfo external_info{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
            .pNext = nullptr,
            .flags = 0,
            .usage = buffer_ci.usage,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkExternalBufferProperties external_properties{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
            .pNext = nullptr,
            .externalMemoryProperties = {},
        };
        if (dld.vkGetPhysicalDeviceExternalBufferProperties != nullptr) {
            dld.vkGetPhysicalDeviceExternalBufferProperties(device.GetPhysical(), &external_info,
                                                            &external_properties);
        }
        const VkExternalMemoryFeatureFlags features =
            external_properties.externalMemoryProperties.externalMemoryFeatures;
        const bool importable = (features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
        const bool dedicated_only = (features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkMemoryRequirements requirements{};
        const VkResult buffer_result =
            props_result != VK_SUCCESS ? props_result
            : !importable              ? VK_ERROR_FORMAT_NOT_SUPPORTED
                                       : dld.vkCreateBuffer(logical, &buffer_ci, nullptr, &buffer);
        if (buffer_result == VK_SUCCESS) {
            requirements = device.GetLogical().GetBufferMemoryRequirements(buffer);
        }
        VkPhysicalDeviceMemoryProperties memory_properties{};
        dld.vkGetPhysicalDeviceMemoryProperties(device.GetPhysical(), &memory_properties);
        const u32 usable = fd_properties.memoryTypeBits & requirements.memoryTypeBits;
        u32 type = 32;
        for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
            if ((usable & (1u << i)) == 0) {
                continue;
            }
            const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
            if (type == 32 || ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                               (memory_properties.memoryTypes[type].propertyFlags &
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0)) {
                type = i;
            }
        }
        VkResult import_result = VK_ERROR_FEATURE_NOT_PRESENT;
        int import_fd = -1;
        if (buffer_result == VK_SUCCESS && type != 32) {
            import_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0); // a successful import owns this fd
            const VkMemoryDedicatedAllocateInfo dedicated_info{
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .pNext = nullptr,
                .image = VK_NULL_HANDLE,
                .buffer = buffer,
            };
            const VkImportMemoryFdInfoKHR import_info{
                .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                .pNext = dedicated_only ? &dedicated_info : nullptr,
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                .fd = import_fd,
            };
            const VkMemoryAllocateInfo allocate_info{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &import_info,
                .allocationSize = (std::max<VkDeviceSize>)(requirements.size, ProbeSize),
                .memoryTypeIndex = type,
            };
            import_result = import_fd >= 0
                                ? dld.vkAllocateMemory(logical, &allocate_info, nullptr, &memory)
                                : VK_ERROR_INVALID_EXTERNAL_HANDLE;
            if (import_result != VK_SUCCESS && import_fd >= 0) {
                close(import_fd);
            }
        }
        VkResult bind_result = VK_ERROR_FEATURE_NOT_PRESENT;
        std::string same_bytes = "not checked (memory not host-visible)";
        if (import_result == VK_SUCCESS) {
            bind_result = dld.vkBindBufferMemory(logical, buffer, memory, 0);
            const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[type].propertyFlags;
            void* mapped = nullptr;
            if (bind_result == VK_SUCCESS && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                dld.vkMapMemory(logical, memory, 0, ProbeSize, 0, &mapped) == VK_SUCCESS &&
                mapped != nullptr) {
                const auto* const c = static_cast<const u32*>(mapped);
                bool same = true;
                for (size_t i = 0; i < ProbeSize / sizeof(u32); i += 1024) {
                    same = same && c[i] == static_cast<u32>(0x5A5A0000u + i);
                }
                same_bytes = same ? "same bytes as the CPU views" : "DIFFERENT bytes";
                dld.vkUnmapMemory(logical, memory);
            }
        }
        vulkan = fmt::format(
            "external features {:#x} (importable {}, dedicated only {}), fd properties {} (types "
            "{:#x}), buffer {} (needs {} KiB, types {:#x}), import {} "
            "into type {} ({}), bind {}, {}",
            features, importable, dedicated_only, static_cast<int>(props_result), fd_properties.memoryTypeBits,
            static_cast<int>(buffer_result), requirements.size >> 10, requirements.memoryTypeBits,
            static_cast<int>(import_result), type,
            type != 32 ? MemoryFlags(memory_properties.memoryTypes[type].propertyFlags)
                       : std::string{"none usable"},
            static_cast<int>(bind_result), same_bytes);
        if (memory != VK_NULL_HANDLE) {
            dld.vkFreeMemory(logical, memory, nullptr);
        }
        if (buffer != VK_NULL_HANDLE) {
            dld.vkDestroyBuffer(logical, buffer, nullptr);
        }
    }
    if (first != MAP_FAILED) {
        munmap(first, ProbeSize);
    }
    if (second != MAP_FAILED) {
        munmap(second, ProbeSize);
    }
    close(fd);
    LOG_INFO(Render_Vulkan,
             "One-copy probe: {} KiB from the {}{}; two CPU views {}; Vulkan: {}; {} ms "
             "(DUFOLIUM_TEST_ONE_COPY_PROBE)",
             ProbeSize >> 10, source,
             heap_why.empty() ? std::string{} : fmt::format(" (heap: {})", heap_why),
             views_alias ? "share pages" : "do NOT share pages", vulkan,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
#else
    static_cast<void>(device);
    static_cast<void>(extensions_loaded);
#endif
}

} // namespace Vulkan::OneCopyProbe
