// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include <fmt/format.h>

#include "common/profile_dir.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/file_sys/frame_rate_table.h"

namespace FileSys::FrameRateTable {
namespace {

std::string Trim(std::string_view text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return std::string{text.substr(begin, end - begin)};
}

std::string Upper(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](char c) { return static_cast<char>(std::toupper(static_cast<unsigned char>(c))); });
    return text;
}

std::vector<std::string> Split(std::string_view text) {
    std::vector<std::string> tokens;
    std::istringstream stream{std::string{text}};
    std::string token;
    while (stream >> token) {
        tokens.push_back(token);
    }
    return tokens;
}

std::optional<u64> Hex(std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    if (text.empty() || text.size() > 16) {
        return std::nullopt;
    }
    u64 value{};
    for (const char c : text) {
        const int digit = std::isdigit(static_cast<unsigned char>(c))
                              ? c - '0'
                              : (std::isxdigit(static_cast<unsigned char>(c))
                                     ? std::toupper(static_cast<unsigned char>(c)) - 'A' + 10
                                     : -1);
        if (digit < 0) {
            return std::nullopt;
        }
        value = (value << 4) | static_cast<u64>(digit);
    }
    return value;
}

std::optional<u32> Word(std::string_view text) {
    const auto value = Hex(text);
    if (!value || *value > 0xFFFFFFFFULL) {
        return std::nullopt;
    }
    return static_cast<u32>(*value);
}

/// A signed decimal (or 0x) number, as deltas and sizes are written.
std::optional<s64> Number(std::string_view text) {
    const std::string copy{text};
    char* end{};
    const long long value = std::strtoll(copy.c_str(), &end, 0);
    if (copy.empty() || end == nullptr || *end != '\0') {
        return std::nullopt;
    }
    return static_cast<s64>(value);
}

/// Hex bytes, in one or more tokens (spaces between bytes or words are allowed).
std::optional<std::vector<u8>> Bytes(std::span<const std::string> tokens) {
    std::string digits;
    for (const auto& token : tokens) {
        digits += token;
    }
    if (digits.empty() || digits.size() % 2 != 0) {
        return std::nullopt;
    }
    std::vector<u8> bytes;
    for (size_t i = 0; i < digits.size(); i += 2) {
        const auto value = Hex(std::string_view{digits}.substr(i, 2));
        if (!value) {
            return std::nullopt;
        }
        bytes.push_back(static_cast<u8>(*value));
    }
    return bytes;
}

/// "<from>..<to>" or "<delta>".
std::optional<std::pair<s32, s32>> Range(std::string_view text) {
    if (const size_t dots = text.find(".."); dots != std::string_view::npos) {
        const auto from = Number(text.substr(0, dots));
        const auto to = Number(text.substr(dots + 2));
        if (!from || !to || *from > *to) {
            return std::nullopt;
        }
        return std::make_pair(static_cast<s32>(*from), static_cast<s32>(*to));
    }
    const auto delta = Number(text);
    if (!delta) {
        return std::nullopt;
    }
    return std::make_pair(static_cast<s32>(*delta), static_cast<s32>(*delta));
}

/// "<word>[/<mask>]".
std::optional<std::pair<u32, u32>> Masked(std::string_view text) {
    const size_t slash = text.find('/');
    const auto value = Word(text.substr(0, slash));
    if (!value) {
        return std::nullopt;
    }
    u32 mask = 0xFFFFFFFF;
    if (slash != std::string_view::npos) {
        const auto parsed = Word(text.substr(slash + 1));
        if (!parsed) {
            return std::nullopt;
        }
        mask = *parsed;
    }
    return std::make_pair(*value & mask, mask);
}

/// "find <label> [after <label> <from>..<to>] = <term>; <term>; ..."
bool ParseFind(std::string_view rest, Find& find, std::string& error) {
    const size_t equals = rest.find('=');
    if (equals == std::string_view::npos) {
        error = "find needs '='";
        return false;
    }
    const auto head = Split(rest.substr(0, equals));
    if (head.size() != 1 && !(head.size() == 4 && head[1] == "after")) {
        error = "find <label> [after <label> <from>..<to>] = ...";
        return false;
    }
    find.label = head[0];
    if (head.size() == 4) {
        find.after = head[2];
        const auto range = Range(head[3]);
        if (!range) {
            error = "bad window " + head[3];
            return false;
        }
        std::tie(find.after_from, find.after_to) = *range;
    }
    std::string_view terms = rest.substr(equals + 1);
    while (!terms.empty()) {
        const size_t semicolon = terms.find(';');
        const std::string term_text = Trim(terms.substr(0, semicolon));
        terms = semicolon == std::string_view::npos ? std::string_view{} : terms.substr(semicolon + 1);
        if (term_text.empty()) {
            continue;
        }
        const auto tokens = Split(term_text);
        Term term;
        std::string_view word_text;
        if (tokens.size() == 1 && !tokens[0].starts_with('@')) {
            word_text = tokens[0];
        } else if (tokens.size() == 2 && tokens[0].starts_with('@')) {
            const auto range = Range(std::string_view{tokens[0]}.substr(1));
            if (!range) {
                error = "bad term position " + tokens[0];
                return false;
            }
            std::tie(term.from, term.to) = *range;
            word_text = tokens[1];
        } else {
            error = "bad term '" + term_text + "'";
            return false;
        }
        const auto masked = Masked(word_text);
        if (!masked) {
            error = "bad word " + std::string{word_text};
            return false;
        }
        std::tie(term.value, term.mask) = *masked;
        if (find.terms.empty() && (term.from != 0 || term.to != 0)) {
            error = "the first term is the word itself (no @)";
            return false;
        }
        find.terms.push_back(term);
    }
    if (find.terms.empty()) {
        error = "find without terms";
        return false;
    }
    return true;
}

bool ParseLine(const std::string& line, Entry& entry, std::string& error) {
    const auto tokens = Split(line);
    const std::string& key = tokens[0];
    const auto rest = Trim(std::string_view{line}.substr(line.find(key) + key.size()));
    if (key == "module" && tokens.size() == 2) {
        entry.module = tokens[1];
    } else if (key == "build" && tokens.size() == 2) {
        std::string id = Upper(tokens[1]);
        id = id.substr(0, id.find_last_not_of('0') + 1);
        entry.build_id = id;
    } else if (key == "replaces" && !rest.empty()) {
        entry.replaces = rest;
    } else if (key == "swap-interval" && tokens.size() == 2 && tokens[1] == "free") {
        entry.free_swap_interval = true;
    } else if (key == "enable-env" && tokens.size() == 2) {
        entry.enable_env = tokens[1];
    } else if (key == "realtime-step") {
        // call <offset> hash <hash> register <n> cave <offset> state <offset> units <n>
        if (tokens.size() != 13) {
            error = "realtime-step call <offset> hash <hash> register <n> cave <offset> state "
                    "<offset> units <n>";
            return false;
        }
        Loader::RealtimeStepHook hook;
        u32 seen{};
        for (size_t i = 1; i + 1 < tokens.size(); i += 2) {
            const std::string& field = tokens[i];
            const std::string& value = tokens[i + 1];
            bool ok = false;
            if (field == "call" || field == "cave" || field == "state") {
                if (const auto parsed = Hex(value); parsed && *parsed <= 0xFFFFFFFFULL) {
                    const u32 offset = static_cast<u32>(*parsed);
                    (field == "call" ? hook.call_site
                                     : field == "cave" ? hook.routine : hook.state) = offset;
                    seen |= field == "call" ? 1U : field == "cave" ? 2U : 4U;
                    ok = true;
                }
            } else if (field == "hash") {
                if (const auto parsed = Hex(value)) {
                    hook.instruction_hash = *parsed;
                    seen |= 8U;
                    ok = true;
                }
            } else if (field == "register") {
                if (const auto parsed = Number(value); parsed && *parsed >= 0 && *parsed <= 31) {
                    hook.step_register = static_cast<u32>(*parsed);
                    seen |= 16U;
                    ok = true;
                }
            } else if (field == "units") {
                char* end{};
                const float units = std::strtof(value.c_str(), &end);
                if (end != nullptr && *end == '\0' && units > 0.0f) {
                    hook.units_per_second = units;
                    seen |= 32U;
                    ok = true;
                }
            }
            if (!ok) {
                error = "realtime-step: bad " + field + " " + value;
                return false;
            }
        }
        if (seen != 63U) {
            error = "realtime-step needs call, hash, register, cave, state and units";
            return false;
        }
        entry.realtime_step = hook;
    } else if (key == "state" && tokens.size() == 3) {
        const auto offset = Hex(tokens[1]);
        const auto size = Number(tokens[2]);
        if (!offset || !size || *size <= 0) {
            error = "state <offset> <size>";
            return false;
        }
        entry.state_offset = *offset;
        entry.state_size = static_cast<u64>(*size);
    } else if (key == "write" && tokens.size() >= 3) {
        Write write;
        const auto offset = Hex(tokens[1]);
        if (!offset) {
            error = "bad offset " + tokens[1];
            return false;
        }
        write.offset = *offset;
        size_t i = 2;
        const size_t bytes_begin = i;
        while (i < tokens.size() && tokens[i] != "expect" && tokens[i] != "cave") {
            ++i;
        }
        const auto bytes = Bytes(std::span{tokens}.subspan(bytes_begin, i - bytes_begin));
        if (!bytes) {
            error = "bad bytes";
            return false;
        }
        write.bytes = *bytes;
        while (i < tokens.size()) {
            if (tokens[i] == "cave") {
                write.cave = true;
                ++i;
                continue;
            }
            // expect <bytes...> up to "cave" or the end
            const size_t begin = ++i;
            while (i < tokens.size() && tokens[i] != "cave") {
                ++i;
            }
            const auto expect = Bytes(std::span{tokens}.subspan(begin, i - begin));
            if (!expect) {
                error = "bad expected bytes";
                return false;
            }
            write.expect = *expect;
        }
        entry.writes.push_back(std::move(write));
    } else if (key == "find") {
        Find find;
        if (!ParseFind(rest, find, error)) {
            return false;
        }
        entry.finds.push_back(std::move(find));
    } else if (key == "put" && (tokens.size() == 4 || (tokens.size() == 6 && tokens[4] == "keep"))) {
        Put put;
        put.label = tokens[1];
        const auto delta = Number(tokens[2]);
        const auto value = Word(tokens[3]);
        const auto keep = tokens.size() == 6 ? Word(tokens[5]) : std::optional<u32>{0};
        if (!delta || !value || !keep) {
            error = "put <label> <delta> <word> [keep <mask>]";
            return false;
        }
        put.delta = static_cast<s32>(*delta);
        put.value = *value;
        put.keep = *keep;
        entry.puts.push_back(std::move(put));
    } else {
        error = "unknown line '" + line + "'";
        return false;
    }
    return true;
}

std::vector<Entry> ParseFile(const std::filesystem::path& path) {
    std::vector<Entry> entries;
    std::ifstream file{path};
    if (!file) {
        return entries;
    }
    const std::string source = path.filename().string();
    std::optional<Entry> entry;
    bool broken{};
    std::string line;
    size_t number{};
    while (std::getline(file, line)) {
        ++number;
        if (const size_t hash = line.find('#'); hash != std::string::npos) {
            line.resize(hash);
        }
        line = Trim(line);
        if (line.empty()) {
            continue;
        }
        if (line.starts_with("patch ")) {
            if (entry) {
                LOG_WARNING(Loader, "Frame rate table {}:{}: entry \"{}\" has no end, dropped",
                            source, number, entry->name);
            }
            entry.emplace();
            entry->name = Trim(std::string_view{line}.substr(6));
            entry->source = source;
            broken = false;
            continue;
        }
        if (!entry) {
            LOG_WARNING(Loader, "Frame rate table {}:{}: '{}' outside an entry", source, number,
                        line);
            continue;
        }
        if (line == "end") {
            const bool code_changes = !entry->writes.empty() || !entry->puts.empty() ||
                                      !entry->finds.empty() || entry->state_size != 0;
            if (broken) {
                // Logged where it broke.
            } else if (entry->realtime_step && code_changes) {
                LOG_WARNING(Loader,
                            "Frame rate table {}: entry \"{}\" mixes realtime-step with write, "
                            "find, put or state, dropped",
                            source, entry->name);
            } else if (entry->realtime_step || !entry->writes.empty() || !entry->puts.empty()) {
                entries.push_back(std::move(*entry));
            } else {
                LOG_WARNING(Loader, "Frame rate table {}: entry \"{}\" changes nothing, dropped",
                            source, entry->name);
            }
            entry.reset();
            continue;
        }
        std::string error;
        if (!broken && !ParseLine(line, *entry, error)) {
            LOG_WARNING(Loader, "Frame rate table {}:{}: {}; entry \"{}\" dropped", source, number,
                        error, entry->name);
            broken = true;
        }
    }
    if (entry) {
        LOG_WARNING(Loader, "Frame rate table {}: entry \"{}\" has no end, dropped", source,
                    entry->name);
    }
    return entries;
}

u32 ReadWord(std::span<const u8> code, size_t index) {
    u32 value;
    std::memcpy(&value, code.data() + index * sizeof(u32), sizeof(value));
    return value;
}

bool TermMatches(std::span<const u8> code, size_t count, size_t anchor, const Term& term) {
    const s64 from = static_cast<s64>(anchor) + term.from;
    const s64 to = static_cast<s64>(anchor) + term.to;
    if (from < 0 || to >= static_cast<s64>(count)) {
        return false;
    }
    for (s64 index = from; index <= to; ++index) {
        if ((ReadWord(code, static_cast<size_t>(index)) & term.mask) == term.value) {
            return true;
        }
    }
    return false;
}

} // Anonymous namespace

bool OptedOut(const Entry& entry) {
    if (entry.enable_env.empty()) {
        return false;
    }
    const char* const value = std::getenv(entry.enable_env.c_str());
    return value == nullptr || std::string_view{value} != "1";
}

std::vector<Entry> Load(u64 title_id) {
    static std::mutex mutex;
    static std::unordered_map<u64, std::vector<Entry>> cache;
    std::scoped_lock lock{mutex};
    if (const auto it = cache.find(title_id); it != cache.end()) {
        return it->second;
    }
    // The APK ships the entries as tables/<key>/f.txt (common/profile_dir.h): placed here as
    // builtin-frame_rate.txt first.
    Common::Profiles::PlaceShipped(title_id);
    const auto dir = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::DufoliumDir) / "answers" /
                     fmt::format("{:016X}", title_id);
    std::vector<Entry> entries = ParseFile(dir / "builtin-frame_rate.txt");
    for (Entry& own : ParseFile(dir / "frame_rate.txt")) {
        const auto same = std::ranges::find(entries, own.name, &Entry::name);
        if (same != entries.end()) {
            *same = std::move(own);
        } else {
            entries.push_back(std::move(own));
        }
    }
    if (!entries.empty()) {
        LOG_INFO(Loader, "Frame rate table for {:016X}: {} entries", title_id, entries.size());
    }
    cache.emplace(title_id, entries);
    return entries;
}

Result Apply(u64 title_id, std::string_view module, std::string_view build_id,
             const ModuleImage& image, std::span<const std::string> disabled) {
    Result result;
    const std::vector<Entry> entries = Load(title_id);
    if (entries.empty()) {
        return result;
    }
    const std::string build = Upper(std::string{build_id});
    const u64 text_end = image.text_offset + image.text_size;
    const u64 cave_end = std::min<u64>((text_end + 0xFFF) & ~u64{0xFFF}, image.rodata_offset);
    std::span<u8> code_span{};
    if (text_end <= image.memory.size()) {
        code_span = image.memory.subspan(image.text_offset, image.text_size);
    }
    const size_t count = code_span.size() / sizeof(u32);
    std::vector<std::string> replaced;
    for (const Entry& entry : entries) {
        if (entry.module != module || OptedOut(entry)) {
            continue;
        }
        if (std::ranges::find(disabled, entry.name) != disabled.end()) {
            LOG_INFO(Loader, "    - Skipping \"{}\": disabled in Add-Ons", entry.name);
            continue;
        }
        if (std::ranges::find(replaced, entry.name) != replaced.end()) {
            LOG_INFO(Loader, "    - Skipping \"{}\": included in an applied entry", entry.name);
            continue;
        }
        if (!entry.build_id.empty() && entry.build_id != build) {
            LOG_INFO(Loader, "    - Skipping \"{}\": build id {} is not {}", entry.name, build,
                     entry.build_id);
            continue;
        }
        const auto skip = [&](std::string_view why) {
            LOG_WARNING(Loader, "    - Skipping \"{}\" ({}): {}", entry.name, entry.source, why);
        };
        const auto fits = [&](u64 offset, u64 size) {
            return offset <= image.memory.size() && size <= image.memory.size() - offset;
        };
        if (entry.realtime_step) {
            const Loader::RealtimeStepBounds bounds{
                .text_end = text_end,
                .executable_end = cave_end,
                .bss_start = image.bss_offset,
                .bss_end = image.bss_offset + image.bss_size,
            };
            const std::string why = Loader::ApplyRealtimeStep(*entry.realtime_step, bounds,
                                                              image.memory);
            if (!why.empty()) {
                skip(why);
                continue;
            }
            LOG_INFO(Loader,
                     "    - Applying frame rate entry \"{}\" ({}): real-time step at {}+{:#x}, "
                     "{} units/s",
                     entry.name, entry.source, module, entry.realtime_step->call_site,
                     entry.realtime_step->units_per_second);
            result.applied.push_back(entry.name);
            result.realtime_step_state = entry.realtime_step->state;
            result.realtime_step_units = entry.realtime_step->units_per_second;
            result.free_swap_interval = result.free_swap_interval || entry.free_swap_interval;
            if (!entry.replaces.empty()) {
                replaced.push_back(entry.replaces);
            }
            continue;
        }
        if (entry.state_size != 0) {
            const u64 bss_end = image.bss_offset + image.bss_size;
            if (entry.state_offset < image.bss_offset || entry.state_offset > bss_end ||
                entry.state_size > bss_end - entry.state_offset ||
                !fits(entry.state_offset, entry.state_size) ||
                !std::all_of(image.memory.begin() + entry.state_offset,
                             image.memory.begin() + entry.state_offset + entry.state_size,
                             [](u8 byte) { return byte == 0; })) {
                skip("its state is not zero-filled BSS");
                continue;
            }
        }
        bool ok = true;
        for (const Write& write : entry.writes) {
            if (!fits(write.offset, write.bytes.size()) || !fits(write.offset, write.expect.size())) {
                skip(fmt::format("{:#x} is past the module's end", write.offset));
                ok = false;
                break;
            }
            const auto at = image.memory.begin() + write.offset;
            if (write.cave &&
                (write.offset < text_end || write.offset + write.bytes.size() > cave_end ||
                 !std::all_of(at, at + write.bytes.size(), [](u8 byte) { return byte == 0; }))) {
                skip(fmt::format("{:#x} is not free executable padding", write.offset));
                ok = false;
                break;
            }
            if (!std::equal(write.expect.begin(), write.expect.end(), at)) {
                skip(fmt::format("unexpected bytes at {:#x}", write.offset));
                ok = false;
                break;
            }
        }
        // Find each labelled word: exactly one match.
        std::unordered_map<std::string, size_t> found;
        for (const Find& find : entry.finds) {
            if (!ok) {
                break;
            }
            s64 first = 0;
            s64 last = static_cast<s64>(count) - 1;
            if (!find.after.empty()) {
                const auto base = found.find(find.after);
                if (base == found.end()) {
                    skip(fmt::format("find {}: {} is not found before it", find.label, find.after));
                    ok = false;
                    break;
                }
                first = std::max<s64>(0, static_cast<s64>(base->second) + find.after_from);
                last = std::min<s64>(last, static_cast<s64>(base->second) + find.after_to);
            }
            size_t matches{};
            size_t site{};
            for (s64 index = first; index <= last; ++index) {
                const size_t anchor = static_cast<size_t>(index);
                if (std::ranges::all_of(find.terms, [&](const Term& term) {
                        return TermMatches(code_span, count, anchor, term);
                    })) {
                    site = anchor;
                    ++matches;
                }
            }
            if (matches != 1) {
                skip(fmt::format("find {}: {} matches", find.label, matches));
                ok = false;
                break;
            }
            found.emplace(find.label, site);
        }
        for (const Put& put : entry.puts) {
            if (!ok) {
                break;
            }
            const auto site = found.find(put.label);
            const s64 index = site == found.end() ? -1 : static_cast<s64>(site->second) + put.delta;
            if (index < 0 || index >= static_cast<s64>(count)) {
                skip(fmt::format("put {}: no such word", put.label));
                ok = false;
            }
        }
        if (!ok) {
            continue;
        }
        for (const Write& write : entry.writes) {
            std::memcpy(image.memory.data() + write.offset, write.bytes.data(), write.bytes.size());
        }
        for (const Put& put : entry.puts) {
            const size_t index = static_cast<size_t>(static_cast<s64>(found.at(put.label)) + put.delta);
            const u32 old = ReadWord(code_span, index);
            const u32 word = put.value | (old & put.keep);
            std::memcpy(code_span.data() + index * sizeof(u32), &word, sizeof(word));
        }
        std::string sites;
        for (const auto& [label, site] : found) {
            sites += fmt::format(" {}={}+{:#x}", label, module, image.text_offset + site * sizeof(u32));
        }
        LOG_INFO(Loader, "    - Applying frame rate entry \"{}\" ({}) to {}{}", entry.name,
                 entry.source, module, sites);
        result.applied.push_back(entry.name);
        result.free_swap_interval = result.free_swap_interval || entry.free_swap_interval;
        if (!entry.replaces.empty()) {
            replaced.push_back(entry.replaces);
        }
    }
    return result;
}

} // namespace FileSys::FrameRateTable
