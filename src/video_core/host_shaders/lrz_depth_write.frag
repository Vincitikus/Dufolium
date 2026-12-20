// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450

void main() {
    gl_FragDepth = gl_FragCoord.z;
}
