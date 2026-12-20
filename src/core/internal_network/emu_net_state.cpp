// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/logging.h"
#include "core/internal_network/emu_net_state.h"
#include "core/internal_network/network.h"
#include "core/internal_network/network_interface.h"

#include <common/settings.h>

#include <mutex>

namespace Network {

EmuNetState& EmuNetState::Get() {
    static EmuNetState instance;
    return instance;
}

u8 QualityToBars(u8 q) {
    if (q == 0)
        return 0;
    else if (q < 34)
        return 1;
    else if (q < 67)
        return 2;
    else
        return 3;
}

void RefreshFromHost() {
    auto& st = Network::EmuNetState::Get();
    std::scoped_lock lk{st.mtx};

    const auto sel = GetSelectedNetworkInterface();

    if (!sel.has_value()) {
        st.connected = false;
        st.via_wifi = false;
        st.wifi_enabled = false;
        st.ethernet_enabled = false;
        std::memset(st.ssid, 0, sizeof(st.ssid));
        st.secure = false;
        st.bars = 0;
        return;
    }

    st.wifi_enabled = !Settings::values.airplane_mode.GetValue();
    st.ethernet_enabled = sel->kind == HostAdapterKind::Ethernet;

    st.connected = true;
    st.via_wifi = sel->kind == HostAdapterKind::Wifi;
    std::strncpy(st.ssid, sel->name.c_str(), sizeof(st.ssid) - 1);
    st.secure = true;
    st.ip = TranslateIPv4(sel->ip_address);
    st.mask = TranslateIPv4(sel->subnet_mask);
    st.gw = TranslateIPv4(sel->gateway);

    /* non-Windows stub */
    st.bars = st.via_wifi ? 2 : 3;
}

} // namespace Network
