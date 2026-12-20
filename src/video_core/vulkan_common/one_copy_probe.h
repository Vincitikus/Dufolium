// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <set>
#include <string>

namespace Vulkan {

class Device;

namespace OneCopyProbe {

/// DUFOLIUM_TEST_ONE_COPY_PROBE=1 (off when unset or 0): whether the device setup should load
/// the extensions the probe needs.
[[nodiscard]] bool Enabled();

/// Extensions to load with the probe on (only those the device reports).
void AddExtensions(const std::set<std::string, std::less<>>& supported,
                   std::set<std::string, std::less<>>& loaded);

/// Log only, once per device: can one page of memory be both CPU-mapped (as guest RAM would be)
/// and a Vulkan buffer's memory, so a guest buffer needs no device-local twin? Allocates 2 MiB
/// of shareable memory, maps it twice, imports it into Vulkan, binds a buffer and compares the
/// bytes; frees everything before returning.
void Run(const Device& device, bool extensions_loaded);

} // namespace OneCopyProbe
} // namespace Vulkan
