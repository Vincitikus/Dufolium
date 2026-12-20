# SPDX-FileCopyrightText: 2026 Dufolium contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Host tool: merges learned tables with the app's own load and save code. Built only with
# -DDUFOLIUM_TABLE_MERGE=ON.
add_executable(dufolium-table-merge table_merge.cpp)
target_link_libraries(dufolium-table-merge PRIVATE video_core common fmt::fmt)
