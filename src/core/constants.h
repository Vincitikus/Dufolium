// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include "common/common_types.h"

// This is to consolidate system-wide constants that are used by multiple components of Dufolium.
// This is especially to prevent the case of something in frontend duplicating a constexpr array or
// directly including some service header for the sole purpose of data.
namespace Core::Constants {

// ACC Service - The Dufolium profile picture JPEG, used as the user icon when no other is set.
extern const std::array<u8, 23526> ACCOUNT_BACKUP_JPEG;

} // namespace Core::Constants
