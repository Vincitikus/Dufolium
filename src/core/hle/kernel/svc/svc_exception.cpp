// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cctype>
#include "core/core.h"
#include "core/debugger/debugger.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/kernel/svc_types.h"
#include "core/memory.h"
#include "hid_core/hid_types.h"
#include "hid_core/hid_core.h"
#include "hid_core/frontend/emulated_controller.h"
#include "core/reporter.h"

namespace Kernel::Svc {

/// Break program execution
void Break(Core::System& system, BreakReason reason, u64 info1, u64 info2) {
    BreakReason break_reason =
        reason & static_cast<BreakReason>(~BreakReason::NotificationOnlyFlag);
    bool notification_only = True(reason & BreakReason::NotificationOnlyFlag);

    bool has_dumped_buffer{};
    std::vector<u8> debug_buffer;

    const auto handle_debug_buffer = [&](u64 addr, u64 sz) {
        if (sz == 0 || addr == 0 || has_dumped_buffer) {
            return;
        }

        auto& memory = GetCurrentMemory(system.Kernel());

        // This typically is an error code so we're going to assume this is the case
        if (sz == sizeof(u32)) {
            LOG_CRITICAL(Debug_Emulated, "debug_buffer_err_code={:X}", memory.Read32(addr));
        } else {
            // We don't know what's in here so we'll hexdump it
            debug_buffer.resize(sz);
            memory.ReadBlock(addr, debug_buffer.data(), sz);
            std::string hexdump;
            for (std::size_t i = 0; i < debug_buffer.size(); i++) {
                hexdump += fmt::format("{:02X} ", debug_buffer[i]);
                if ((i + 1) % 32 == 0) {
                    hexdump += '\n';
                }
            }
            LOG_CRITICAL(Debug_Emulated, "debug_buffer=\n{}", hexdump);
        }
        has_dumped_buffer = true;
    };
    switch (break_reason) {
    case BreakReason::Panic:
        LOG_CRITICAL(Debug_Emulated, "Userspace PANIC! info1={:#016x}, info2={:#016x}", info1,
                     info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::Assert:
        LOG_CRITICAL(Debug_Emulated, "Userspace Assertion failed! info1={:#016x}, info2={:#016x}",
                     info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::User:
        LOG_WARNING(Debug_Emulated, "Userspace Break! {:#016x} with size {:#016x}", info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    case BreakReason::PreLoadDll:
        LOG_INFO(Debug_Emulated,
                 "Userspace Attempting to load an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PostLoadDll:
        LOG_INFO(Debug_Emulated, "Userspace Loaded an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PreUnloadDll:
        LOG_INFO(Debug_Emulated,
                 "Userspace Attempting to unload an NRO at {:#016x} with size {:#016x}", info1,
                 info2);
        break;
    case BreakReason::PostUnloadDll:
        LOG_INFO(Debug_Emulated, "Userspace Unloaded an NRO at {:#016x} with size {:#016x}",
                 info1, info2);
        break;
    case BreakReason::CppException: {
        LOG_CRITICAL(Debug_Emulated,
                     "Signalling debugger. Uncaught C++ exception encountered. info1={:#x}, "
                     "info2={:#x}",
                     info1, info2);
        // Name the exception: libc++abi keeps a __cxa_exception header (0x80 bytes on AArch64,
        // std::type_info* at +8) before each thrown object, and a type_info keeps its mangled
        // name pointer at +8. Try info1/info2 and the words info1 points at as thrown objects.
        auto& memory = GetCurrentMemory(system.Kernel());
        const auto describe = [&](u64 object) {
            if (object < 0x80 || !memory.IsValidVirtualAddressRange(object - 0x80, 0x80)) {
                return;
            }
            const u64 type_info = memory.Read64(object - 0x78);
            if (!memory.IsValidVirtualAddressRange(type_info, 0x10)) {
                return;
            }
            const u64 name_ptr = memory.Read64(type_info + 8) & ~(u64{1} << 63);
            if (!memory.IsValidVirtualAddress(name_ptr)) {
                return;
            }
            const std::string name = memory.ReadCString(name_ptr, 256);
            if (name.empty() || !std::isprint(static_cast<unsigned char>(name[0]))) {
                return;
            }
            const u64 vtable = memory.Read64(object);
            LOG_CRITICAL(Debug_Emulated,
                         "C++ exception object {:#x}: type {} (vtable {:#x}, words {:#x} {:#x})",
                         object, name, vtable, memory.Read64(object + 8),
                         memory.Read64(object + 16));
        };
        describe(info1);
        describe(info2);
        if (info1 != 0 && info2 >= 8 && info2 <= 0x100 &&
            memory.IsValidVirtualAddressRange(info1, info2)) {
            for (u64 off = 0; off + 8 <= info2; off += 8) {
                describe(memory.Read64(info1 + off));
            }
        }
        handle_debug_buffer(info1, info2);
        break;
    }
    default:
        LOG_WARNING(
            Debug_Emulated,
            "Signalling debugger, Unknown break reason {:#x}, info1={:#016x}, info2={:#016x}",
            reason, info1, info2);
        handle_debug_buffer(info1, info2);
        break;
    }

    system.GetReporter().SaveSvcBreakReport(
        static_cast<u32>(reason), notification_only, info1, info2,
        has_dumped_buffer ? std::make_optional(debug_buffer) : std::nullopt);

    if (!notification_only) {
        LOG_CRITICAL(
            Debug_Emulated,
            "Emulated program broke execution! reason={:#016x}, info1={:#016x}, info2={:#016x}",
            reason, info1, info2);

        handle_debug_buffer(info1, info2);

        // The game is done for: stop whatever rumble it left running, since nothing will
        // (an aborted game kept the Odin 3 vibrating until the app was closed).
        {
            using Core::HID::DeviceIndex;
            using Core::HID::NpadIdType;
            auto& hid = system.HIDCore();
            for (const NpadIdType id : {NpadIdType::Player1, NpadIdType::Player2,
                                        NpadIdType::Player3, NpadIdType::Player4,
                                        NpadIdType::Player5, NpadIdType::Player6,
                                        NpadIdType::Player7, NpadIdType::Player8,
                                        NpadIdType::Handheld}) {
                if (auto* controller = hid.GetEmulatedController(id)) {
                    controller->SetVibration(DeviceIndex::Left, Core::HID::DEFAULT_VIBRATION_VALUE);
                    controller->SetVibration(DeviceIndex::Right, Core::HID::DEFAULT_VIBRATION_VALUE);
                }
            }
        }

        system.CurrentPhysicalCore().LogBacktrace(system.Kernel());
    }

    const bool should_break = !notification_only;
    if (system.DebuggerEnabled() && should_break) {
        auto* thread = system.Kernel().GetCurrentEmuThread();
        system.GetDebugger().NotifyThreadStopped(thread);
        thread->RequestSuspend(system.Kernel(), Kernel::SuspendType::Debug);
    }
}

void ReturnFromException(Core::System& system, Result result) {
    UNIMPLEMENTED();
}

void Break64(Core::System& system, BreakReason break_reason, uint64_t arg, uint64_t size) {
    Break(system, break_reason, arg, size);
}

void Break64From32(Core::System& system, BreakReason break_reason, uint32_t arg, uint32_t size) {
    Break(system, break_reason, arg, size);
}

void ReturnFromException64(Core::System& system, Result result) {
    ReturnFromException(system, result);
}

void ReturnFromException64From32(Core::System& system, Result result) {
    ReturnFromException(system, result);
}

} // namespace Kernel::Svc
