// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string_view>
#include <tuple>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/logging.h"
#include "common/profile_dir.h"
#include "common/table_fsync.h"
#include "common/zstd_compression.h"
#include "video_core/renderer_vulkan/translation_answers.h"
#include "video_core/renderer_vulkan/vk_file_stages.h"

namespace Vulkan {
namespace {

using VideoCommon::EnvRead;
using VideoCommon::EnvReadKind;

constexpr u32 TableMagic = 0x31544145; // "EAT1"
/// Version 2 stores each program's variant count as a u16; version 1 (a u8) still loads.
constexpr u32 TableVersion = 2;
/// StoredRuntime's fields and what SplitStages::Normalize derives from them.
constexpr u32 NormalizeVersion = 1;
constexpr size_t HeaderSize = 32;
constexpr size_t MaxTableBytes = size_t{64} << 20;
constexpr u32 MaxCbufBanks = 18;
constexpr u32 MaxCbufOffset = 0x10000;
constexpr u32 MaxMissesLogged = 64;
constexpr auto LogExportInterval = std::chrono::minutes{5};

constexpr std::string_view ExportBegin = "Translation answers export begin";
constexpr std::string_view ExportEnd = "Translation answers export end";
constexpr std::string_view AnswerPrefix = "Answer ";

constexpr std::array TextureTypeNames{"1D",   "1DArray",   "2D",     "2DArray", "3D",
                                      "Cube", "CubeArray", "Buffer", "2DRect"};

constexpr std::array<const char*, TranslationAnswers::SetCount> SetNames{
    "vertex",    "fragment",  "full-vertex", "full-tesc", "full-tese",
    "full-geom", "full-frag", "task",        "mesh"};

const char* SetName(size_t set) {
    return set < SetNames.size() ? SetNames[set] : "unknown";
}

void Mix(u64& hash, u64 value) {
    hash = (hash ^ value) * 0x100000001b3ULL;
}

/// Only numbers the translator reads, within each kind's range (the content rule).
bool ValidRead(const EnvRead& read) {
    const u32 bank = static_cast<u32>(read.key >> 32) & 0xFF;
    const u32 offset = static_cast<u32>(read.key);
    const bool plain_cbuf = (read.key >> 40) == 0 && bank < MaxCbufBanks && offset < MaxCbufOffset;
    switch (read.kind) {
    case EnvReadKind::CbufValue:
        return plain_cbuf;
    case EnvReadKind::StoragePointer:
        return ((read.key >> 63) != 0 || (read.key >> 40) == 0) && bank < MaxCbufBanks &&
               offset < MaxCbufOffset && read.value <= 1;
    case EnvReadKind::TextureType:
        return read.key <= 0xFFFF'FFFFULL && read.value < TextureTypeNames.size();
    case EnvReadKind::TexturePixelFormat:
        return read.key <= 0xFFFF'FFFFULL && read.value < 1024;
    case EnvReadKind::ViewportTransform:
        return read.key == 0 && read.value <= 1;
    case EnvReadKind::ReplaceConstant:
        return plain_cbuf && read.value < 16;
    case EnvReadKind::StageState:
        return read.key < VideoCommon::StageStateEnd;
    }
    return false;
}

/// Constant buffer words that only hold a storage pointer's address: they vary by run and the
/// translator takes the pointer's classification, so they don't tell variants apart.
bool PointerWord(std::span<const EnvRead> reads, const EnvRead& read) {
    if (read.kind != EnvReadKind::CbufValue) {
        return false;
    }
    return std::ranges::any_of(reads, [&](const EnvRead& pointer) {
        return pointer.kind == EnvReadKind::StoragePointer && (pointer.key >> 63) == 0 &&
               (pointer.key == read.key || pointer.key + 4 == read.key);
    });
}

std::string ReadText(const EnvRead& read) {
    const u32 bank = static_cast<u32>(read.key >> 32) & 0xFF;
    const u32 offset = static_cast<u32>(read.key);
    switch (read.kind) {
    case EnvReadKind::CbufValue:
        return fmt::format("cbuf {}:{:#x}={:#x}", bank, offset, read.value);
    case EnvReadKind::StoragePointer:
        if ((read.key >> 63) != 0) {
            return fmt::format("pointer {}:{:#x}+{:#x}={}", bank, offset,
                               static_cast<u32>(read.key >> 40) & 0x3fffff, read.value);
        }
        return fmt::format("pointer {}:{:#x}={}", bank, offset, read.value);
    case EnvReadKind::TextureType:
        return fmt::format("texture {:#x}={}", read.key,
                           read.value < TextureTypeNames.size() ? TextureTypeNames[read.value]
                                                                : "unknown");
    case EnvReadKind::TexturePixelFormat:
        return fmt::format("format {:#x}={:#x}", read.key, read.value);
    case EnvReadKind::ViewportTransform:
        return fmt::format("viewport={}", read.value);
    case EnvReadKind::ReplaceConstant:
        return fmt::format("replace {}:{:#x}={}", bank, offset, read.value);
    case EnvReadKind::StageState:
        return fmt::format("state {:#x}={:#x}", read.key, read.value);
    }
    return "unknown";
}

std::optional<EnvRead> ParseRead(std::string_view token) {
    const std::string text{token};
    unsigned bank{};
    unsigned offset{};
    unsigned indirect{};
    unsigned value{};
    char name[16]{};
    unsigned long long handle{};
    EnvRead read;
    if (text.starts_with("cbuf ") &&
        std::sscanf(text.c_str(), "cbuf %u:%x=%x", &bank, &offset, &value) == 3) {
        read = {EnvReadKind::CbufValue, (u64{bank} << 32) | offset, value};
    } else if (text.starts_with("pointer ") && text.find('+') != std::string::npos &&
               std::sscanf(text.c_str(), "pointer %u:%x+%x=%u", &bank, &offset, &indirect,
                           &value) == 4) {
        read = {EnvReadKind::StoragePointer,
                (u64{1} << 63) | (u64{indirect & 0x3fffff} << 40) | (u64{bank} << 32) | offset,
                value};
    } else if (text.starts_with("pointer ") &&
               std::sscanf(text.c_str(), "pointer %u:%x=%u", &bank, &offset, &value) == 3) {
        read = {EnvReadKind::StoragePointer, (u64{bank} << 32) | offset, value};
    } else if (text.starts_with("texture ") &&
               std::sscanf(text.c_str(), "texture %llx=%15s", &handle, name) == 2) {
        const auto found = std::ranges::find_if(
            TextureTypeNames, [&](const char* type) { return std::strcmp(type, name) == 0; });
        if (found == TextureTypeNames.end()) {
            return std::nullopt;
        }
        read = {EnvReadKind::TextureType, handle,
                static_cast<u32>(found - TextureTypeNames.begin())};
    } else if (text.starts_with("format ") &&
               std::sscanf(text.c_str(), "format %llx=%x", &handle, &value) == 2) {
        read = {EnvReadKind::TexturePixelFormat, handle, value};
    } else if (text.starts_with("viewport=") &&
               std::sscanf(text.c_str(), "viewport=%u", &value) == 1) {
        read = {EnvReadKind::ViewportTransform, 0, value};
    } else if (text.starts_with("replace ") &&
               std::sscanf(text.c_str(), "replace %u:%x=%u", &bank, &offset, &value) == 3) {
        read = {EnvReadKind::ReplaceConstant, (u64{bank} << 32) | offset, value};
    } else if (text.starts_with("state ") &&
               std::sscanf(text.c_str(), "state %llx=%x", &handle, &value) == 2) {
        read = {EnvReadKind::StageState, handle, value};
    } else {
        return std::nullopt;
    }
    return read;
}

std::string RuntimeText(const StoredRuntime& runtime) {
    std::string attributes;
    for (const u8 type : runtime.attribute_types) {
        attributes += fmt::format("{:x}", type);
    }
    std::string colors;
    for (const u8 type : runtime.color_output_types) {
        colors += fmt::format("{:x}", type);
    }
    return fmt::format("a={} c={} alpha={:x}/{:08x} point={:08x} flags={:x}", attributes, colors,
                       runtime.alpha_test, runtime.alpha_reference, runtime.point_size,
                       runtime.flags);
}

/// The first runtime part `a` and `b` differ in, with both values.
std::string RuntimeDiff(const StoredRuntime& a, const StoredRuntime& b) {
    for (size_t index = 0; index < a.attribute_types.size(); ++index) {
        if (a.attribute_types[index] != b.attribute_types[index]) {
            return fmt::format("attribute {} type {} vs {}", index, a.attribute_types[index],
                               b.attribute_types[index]);
        }
    }
    for (size_t index = 0; index < a.color_output_types.size(); ++index) {
        if (a.color_output_types[index] != b.color_output_types[index]) {
            return fmt::format("color output {} type {} vs {}", index,
                               a.color_output_types[index], b.color_output_types[index]);
        }
    }
    if (a.alpha_test != b.alpha_test || a.alpha_reference != b.alpha_reference) {
        return fmt::format("alpha test {:x}/{:08x} vs {:x}/{:08x}", a.alpha_test,
                           a.alpha_reference, b.alpha_test, b.alpha_reference);
    }
    if (a.point_size != b.point_size) {
        return fmt::format("point size {:08x} vs {:08x}", a.point_size, b.point_size);
    }
    if (a.flags != b.flags) {
        return fmt::format("flags {:x} vs {:x} (1 depth mode, 2 y negate, 4 point size, 8 early "
                           "depth, 16 dual source)",
                           a.flags, b.flags);
    }
    return {};
}

/// The first read `a` and `b` differ in, with both values.
std::string ReadsDiff(std::span<const EnvRead> a, std::span<const EnvRead> b) {
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() || j < b.size()) {
        if (i < a.size() && j < b.size() && a[i].kind == b[j].kind && a[i].key == b[j].key) {
            if (a[i].value != b[j].value) {
                return fmt::format("{} vs {}", ReadText(a[i]), ReadText(b[j]));
            }
            ++i;
            ++j;
            continue;
        }
        const bool a_first = j >= b.size() ||
                             (i < a.size() && std::tie(a[i].kind, a[i].key) <
                                                  std::tie(b[j].kind, b[j].key));
        if (a_first) {
            return fmt::format("{} vs none", ReadText(a[i]));
        }
        return fmt::format("none vs {}", ReadText(b[j]));
    }
    return {};
}

class Writer {
public:
    template <typename T>
    void Put(const T& value) {
        const auto* bytes = reinterpret_cast<const u8*>(&value);
        data.insert(data.end(), bytes, bytes + sizeof(T));
    }
    void PutBytes(std::span<const u8> bytes) {
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    std::vector<u8> data;
};

class Reader {
public:
    explicit Reader(std::span<const u8> data_) : data{data_} {}
    template <typename T>
    bool Get(T& value) {
        if (data.size() - position < sizeof(T)) {
            return false;
        }
        std::memcpy(&value, data.data() + position, sizeof(T));
        position += sizeof(T);
        return true;
    }
    bool GetBytes(std::span<u8> bytes) {
        if (data.size() - position < bytes.size()) {
            return false;
        }
        std::memcpy(bytes.data(), data.data() + position, bytes.size());
        position += bytes.size();
        return true;
    }

private:
    std::span<const u8> data;
    size_t position{};
};

void PutRuntime(Writer& out, const StoredRuntime& runtime) {
    out.PutBytes(runtime.attribute_types);
    out.PutBytes(runtime.color_output_types);
    out.Put(runtime.alpha_reference);
    out.Put(runtime.point_size);
    out.Put(runtime.alpha_test);
    out.Put(runtime.flags);
}

bool GetRuntime(Reader& in, StoredRuntime& runtime) {
    return in.GetBytes(runtime.attribute_types) && in.GetBytes(runtime.color_output_types) &&
           in.Get(runtime.alpha_reference) && in.Get(runtime.point_size) &&
           in.Get(runtime.alpha_test) && in.Get(runtime.flags);
}

/// DUFOLIUM_TEST_ANSWERS_PACKED_READS=1: loaded variants keep their reads packed (a test).
bool PackedReadsOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ANSWERS_PACKED_READS");
        return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
    }();
    return on;
}

void PutVarint(std::vector<u8>& out, u64 value) {
    while (value >= 0x80) {
        out.push_back(static_cast<u8>(value | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<u8>(value));
}

u64 GetVarint(const u8*& at) {
    u64 value{};
    for (u32 shift = 0;; shift += 7) {
        const u8 byte = *at++;
        value |= static_cast<u64>(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) {
            return value;
        }
    }
}

/// Sorted reads as runs of one kind: kind, run length, then per read the key's distance from
/// the previous key of the run and the value, as varints. Empty when the reads aren't sorted.
std::vector<u8> PackReads(std::span<const EnvRead> reads) {
    std::vector<u8> out;
    if (!std::ranges::is_sorted(reads)) {
        return out;
    }
    for (size_t first = 0; first < reads.size();) {
        size_t last = first;
        while (last < reads.size() && reads[last].kind == reads[first].kind) {
            ++last;
        }
        out.push_back(static_cast<u8>(reads[first].kind));
        PutVarint(out, last - first);
        u64 previous{};
        for (size_t index = first; index < last; ++index) {
            PutVarint(out, reads[index].key - previous);
            PutVarint(out, reads[index].value);
            previous = reads[index].key;
        }
        first = last;
    }
    return out;
}

/// Calls `func` with each read PackReads stored, in order.
template <typename Func>
void ForEachPacked(const u8* at, size_t count, Func&& func) {
    while (count != 0) {
        EnvRead read{};
        read.kind = static_cast<EnvReadKind>(*at++);
        u64 run = GetVarint(at);
        u64 previous{};
        for (; run != 0 && count != 0; --run, --count) {
            read.key = previous + GetVarint(at);
            read.value = static_cast<u32>(GetVarint(at));
            previous = read.key;
            func(read);
        }
    }
}

/// The longest run of constant buffer words read at adjacent offsets.
size_t AdjacentWords(std::span<const EnvRead> reads) {
    size_t longest{};
    size_t run{};
    const EnvRead* previous{};
    for (const EnvRead& read : reads) {
        if (read.kind != EnvReadKind::CbufValue) {
            previous = nullptr;
            continue;
        }
        run = previous != nullptr && read.key == previous->key + 4 ? run + 1 : 1;
        longest = std::max(longest, run);
        previous = &read;
    }
    return longest;
}

bool WriteFile(const std::filesystem::path& path, std::span<const char> bytes) {
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            return false;
        }
    }
    static_cast<void>(Common::TableFsync::SyncBeforeRename(tmp));
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

} // Anonymous namespace

std::optional<StoredRuntime> StoredRuntime::From(const Shader::RuntimeInfo& info, size_t set,
                                                 const Shader::VaryingState& loads) {
    if (info.xfb_count != 0) {
        return std::nullopt;
    }
    StoredRuntime runtime{};
    if (set == 0) {
        for (size_t index = 0; index < runtime.attribute_types.size(); ++index) {
            runtime.attribute_types[index] =
                loads.Generic(index) ? static_cast<u8>(info.generic_input_types[index]) : 0;
        }
        if (info.convert_depth_mode) {
            runtime.flags |= 1;
        }
        if (info.fixed_state_point_size) {
            runtime.flags |= 4;
            std::memcpy(&runtime.point_size, &*info.fixed_state_point_size,
                        sizeof(runtime.point_size));
        }
    } else {
        for (size_t index = 0; index < runtime.color_output_types.size(); ++index) {
            runtime.color_output_types[index] = static_cast<u8>(info.color_output_types[index]);
        }
        if (info.alpha_test_func) {
            runtime.alpha_test = static_cast<u8>(*info.alpha_test_func);
            if (*info.alpha_test_func != Shader::CompareFunction::Always &&
                *info.alpha_test_func != Shader::CompareFunction::Never) {
                std::memcpy(&runtime.alpha_reference, &info.alpha_test_reference,
                            sizeof(runtime.alpha_reference));
            }
        }
        if (info.force_early_z) {
            runtime.flags |= 8;
        }
        if (info.dual_source_blend) {
            runtime.flags |= 16;
        }
    }
    if (info.y_negate) {
        runtime.flags |= 2;
    }
    return runtime;
}

Shader::RuntimeInfo StoredRuntime::Apply(size_t set) const {
    Shader::RuntimeInfo info{};
    for (size_t index = 0; index < attribute_types.size(); ++index) {
        info.generic_input_types[index] = static_cast<Shader::AttributeType>(attribute_types[index]);
    }
    for (size_t index = 0; index < color_output_types.size(); ++index) {
        info.color_output_types[index] = static_cast<Shader::AttributeType>(color_output_types[index]);
    }
    if (alpha_test != 0xFF) {
        info.alpha_test_func = static_cast<Shader::CompareFunction>(alpha_test);
        std::memcpy(&info.alpha_test_reference, &alpha_reference, sizeof(alpha_reference));
    }
    if ((flags & 4) != 0) {
        float size{};
        std::memcpy(&size, &point_size, sizeof(size));
        info.fixed_state_point_size = size;
    }
    info.convert_depth_mode = (flags & 1) != 0;
    info.y_negate = (flags & 2) != 0;
    info.force_early_z = (flags & 8) != 0;
    info.dual_source_blend = (flags & 16) != 0;
    if (set < 2) {
        SplitStages::Normalize(info, set == 0 ? Shader::Stage::VertexB : Shader::Stage::Fragment);
    }
    return info;
}

bool StoredRuntime::Valid() const noexcept {
    const auto attribute = [](u8 type) {
        return type <= static_cast<u8>(Shader::AttributeType::Disabled);
    };
    return std::ranges::all_of(attribute_types, attribute) &&
           std::ranges::all_of(color_output_types, attribute) &&
           (alpha_test == 0xFF || alpha_test <= static_cast<u8>(Shader::CompareFunction::Always)) &&
           flags < 32;
}

u64 TranslationAnswers::VariantHash(const StoredRuntime& runtime, u32 texture_bank,
                                    std::span<const EnvRead> reads) {
    u64 hash = 0xcbf29ce484222325ULL;
    for (const u8 type : runtime.attribute_types) {
        Mix(hash, type);
    }
    for (const u8 type : runtime.color_output_types) {
        Mix(hash, type);
    }
    for (const u64 value : {u64{runtime.alpha_reference}, u64{runtime.point_size},
                            u64{runtime.alpha_test}, u64{runtime.flags}, u64{texture_bank}}) {
        Mix(hash, value);
    }
    for (const EnvRead& read : reads) {
        if (PointerWord(reads, read)) {
            continue;
        }
        Mix(hash, static_cast<u64>(read.kind));
        Mix(hash, read.key);
        Mix(hash, read.value);
    }
    return hash == 0 ? 1 : hash;
}

std::vector<EnvRead> TranslationAnswers::ReadsOf(const StoredVariant& variant) const {
    if (!variant.packed) {
        return variant.reads;
    }
    ++unpacked;
    std::vector<EnvRead> reads;
    reads.reserve(variant.packed_count);
    ForEachPacked(variant.packed.get(), variant.packed_count,
                  [&](const EnvRead& read) { reads.push_back(read); });
    return reads;
}

void TranslationAnswers::PackLoadedReads() {
    const auto start = std::chrono::steady_clock::now();
    size_t variants{};
    size_t plain_bytes{};
    size_t packed_bytes{};
    for (auto& [key, entry] : entries) {
        for (StoredVariant& variant : entry.variants) {
            ++variants;
            if (variant.packed || variant.reads.empty()) {
                continue;
            }
            const std::vector<u8> bytes = PackReads(variant.reads);
            if (bytes.empty()) {
                continue;
            }
            variant.packed = std::unique_ptr<u8[]>(new u8[bytes.size()]);
            std::memcpy(variant.packed.get(), bytes.data(), bytes.size());
            variant.packed_size = static_cast<u32>(bytes.size());
            variant.packed_count = static_cast<u16>(variant.reads.size());
            plain_bytes += variant.reads.capacity() * sizeof(EnvRead);
            packed_bytes += bytes.size();
            std::vector<EnvRead>{}.swap(variant.reads);
            ++packed_variants;
        }
        entry.variants.shrink_to_fit();
    }
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    LOG_INFO(Render_Vulkan,
             "Translation answers: {} of {} variants' reads packed, {} KiB -> {} KiB, {:.1f} ms",
             packed_variants, variants, plain_bytes / 1024, packed_bytes / 1024, ms);
}

void TranslationAnswers::Sort(Entry& entry) {
    std::ranges::stable_sort(entry.variants, std::greater{}, &StoredVariant::draws);
}

bool TranslationAnswers::Merge(size_t set, u64 native_key, StoredVariant variant, bool builtin) {
    const u64 key = Key(set, native_key);
    auto [it, inserted] = entries.try_emplace(key);
    Entry& entry = it->second;
    if (inserted) {
        entry_keys.emplace(key, std::make_pair(static_cast<u8>(set), native_key));
        entry.builtin = builtin;
    }
    variant.builtin = builtin;
    const auto same = std::ranges::find(entry.variants, variant.hash, &StoredVariant::hash);
    if (same != entry.variants.end()) {
        same->draws = std::max(same->draws, variant.draws);
        same->builtin |= builtin;
        return true;
    }
    entry.variants.push_back(std::move(variant));
    Sort(entry);
    return Trim(key, entry);
}

bool TranslationAnswers::Trim(u64 key, Entry& entry) {
    while (entry.variants.size() > MaxVariants) {
        const auto unused = std::find_if(
            entry.variants.rbegin(), entry.variants.rend(),
            [&](const StoredVariant& variant) { return !pinned.contains(PinKey(key, variant.hash)); });
        if (unused == entry.variants.rend()) {
            break;
        }
        evicted_variants.insert(PinKey(key, unused->hash));
        entry.variants.erase(std::next(unused).base());
        ++evicted;
    }
    if (entry.variants.size() > MaxKeptVariants) {
        entry.variants.resize(MaxKeptVariants);
        return false;
    }
    return true;
}

bool TranslationAnswers::LoadFile(const std::filesystem::path& path, bool builtin,
                                  LoadCount& count, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const auto size = static_cast<size_t>(in.tellg());
    if (size < HeaderSize || size > MaxTableBytes) {
        error = "bad size";
        return false;
    }
    std::vector<u8> file(size);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(file.data()), static_cast<std::streamsize>(size));
    Reader header{file};
    u32 magic{};
    u32 version{};
    u32 normalize{};
    u32 reserved{};
    u64 raw_size{};
    u64 checksum{};
    if (!in || !header.Get(magic) || !header.Get(version) || !header.Get(normalize) ||
        !header.Get(reserved) || !header.Get(raw_size) || !header.Get(checksum) ||
        magic != TableMagic) {
        error = "not a table";
        return false;
    }
    if ((version != TableVersion && version != 1) || normalize != NormalizeVersion) {
        error = fmt::format("version {}/{}, this build reads 1 to {}/{}", version, normalize,
                            TableVersion, NormalizeVersion);
        return false;
    }
    const auto raw = Common::Compression::TryDecompressDataZSTD(
        std::span{file}.subspan(HeaderSize), MaxTableBytes);
    if (!raw || raw->size() != raw_size ||
        Common::CityHash64(reinterpret_cast<const char*>(raw->data()), raw->size()) != checksum) {
        error = "bad checksum";
        return false;
    }
    Reader body{*raw};
    u32 entry_count{};
    if (!body.Get(entry_count)) {
        error = "cut short";
        return false;
    }
    for (u32 index = 0; index < entry_count; ++index) {
        u8 set{};
        u64 native_key{};
        u32 entry_corrected{};
        u16 variant_count{};
        const auto get_count = [&] {
            u8 short_count{};
            if (version != 1) {
                return body.Get(variant_count);
            }
            const bool read = body.Get(short_count);
            variant_count = short_count;
            return read;
        };
        if (!body.Get(set) || !body.Get(native_key) || !body.Get(entry_corrected) ||
            !get_count() || set >= SetCount) {
            error = "cut short";
            return false;
        }
        for (u16 v = 0; v < variant_count; ++v) {
            StoredVariant variant;
            u16 read_count{};
            if (!body.Get(variant.draws) || !body.Get(variant.texture_bank) ||
                !GetRuntime(body, variant.runtime) || !body.Get(read_count)) {
                error = "cut short";
                return false;
            }
            variant.reads.resize(read_count);
            bool reads_valid = read_count <= MaxReads;
            for (EnvRead& read : variant.reads) {
                u8 kind{};
                if (!body.Get(kind) || !body.Get(read.key) || !body.Get(read.value)) {
                    error = "cut short";
                    return false;
                }
                read.kind = static_cast<EnvReadKind>(kind);
                reads_valid &= ValidRead(read);
            }
            if (!reads_valid || !variant.runtime.Valid() || variant.texture_bank >= MaxCbufBanks) {
                ++count.dropped;
                continue;
            }
            std::ranges::sort(variant.reads);
            variant.hash = VariantHash(variant.runtime, variant.texture_bank, variant.reads);
            count.reads += variant.reads.size();
            ++count.variants;
            Merge(set, native_key, std::move(variant), builtin);
        }
        if (const auto found = entries.find(Key(set, native_key)); found != entries.end()) {
            found->second.corrected = std::max(found->second.corrected, entry_corrected);
        }
        ++count.programs;
    }
    return true;
}

bool TranslationAnswers::Import(const std::filesystem::path& path, LoadCount& count,
                                std::string& error) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    std::vector<std::string> block;
    std::vector<std::string> last;
    bool inside = false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find(ExportBegin) != std::string::npos) {
            inside = true;
            block.clear();
        } else if (const auto end = line.find(ExportEnd); end != std::string::npos && inside) {
            inside = false;
            unsigned long long lines{};
            unsigned long long checksum{};
            if (std::sscanf(line.c_str() + end + ExportEnd.size(), " %llu %llx", &lines,
                            &checksum) != 2 ||
                lines != block.size()) {
                continue;
            }
            std::string joined;
            for (const std::string& answer : block) {
                joined += answer;
                joined += '\n';
            }
            if (Common::CityHash64(joined.data(), joined.size()) == checksum) {
                last = std::move(block);
            }
            block.clear();
        } else if (const auto at = line.find(AnswerPrefix); at != std::string::npos && inside) {
            std::string answer = line.substr(at);
            while (!answer.empty() && (answer.back() == '\r' || answer.back() == '\n')) {
                answer.pop_back();
            }
            block.push_back(std::move(answer));
        }
    }
    if (last.empty()) {
        error = "no complete export block";
        return false;
    }
    for (const std::string& answer : last) {
        char set_name[16]{};
        unsigned long long native_key{};
        unsigned long long draws{};
        unsigned bank{};
        char attributes[40]{};
        char colors[16]{};
        unsigned alpha_test{};
        unsigned alpha_reference{};
        unsigned point_size{};
        unsigned flags{};
        unsigned entry_corrected{};
        if (std::sscanf(answer.c_str(),
                        "Answer %15s %llx corrected=%u draws=%llu bank=%u runtime a=%39s c=%15s "
                        "alpha=%x/%x point=%x flags=%x",
                        set_name, &native_key, &entry_corrected, &draws, &bank, attributes,
                        colors, &alpha_test, &alpha_reference, &point_size, &flags) != 11 ||
            std::strlen(attributes) != 32 || std::strlen(colors) != 8) {
            ++count.dropped;
            continue;
        }
        const auto named = std::ranges::find_if(
            SetNames, [&](const char* name) { return std::strcmp(name, set_name) == 0; });
        if (named == SetNames.end()) {
            ++count.dropped;
            continue;
        }
        const size_t set = static_cast<size_t>(named - SetNames.begin());
        StoredVariant variant;
        variant.draws = draws;
        variant.texture_bank = bank;
        const auto hex = [](char c) -> u8 {
            return static_cast<u8>(c >= 'a' ? c - 'a' + 10 : c - '0');
        };
        for (size_t index = 0; index < 32; ++index) {
            variant.runtime.attribute_types[index] = hex(attributes[index]);
        }
        for (size_t index = 0; index < 8; ++index) {
            variant.runtime.color_output_types[index] = hex(colors[index]);
        }
        variant.runtime.alpha_test = static_cast<u8>(alpha_test);
        variant.runtime.alpha_reference = alpha_reference;
        variant.runtime.point_size = point_size;
        variant.runtime.flags = static_cast<u8>(flags);
        bool valid = variant.runtime.Valid() && bank < MaxCbufBanks && alpha_test <= 0xFF &&
                     flags <= 0xFF;
        if (const auto reads_at = answer.find("; reads: "); reads_at != std::string::npos) {
            std::string_view rest{answer};
            rest.remove_prefix(reads_at + 9);
            while (!rest.empty() && valid) {
                const size_t comma = rest.find(", ");
                const auto read = ParseRead(rest.substr(0, comma));
                valid = read && ValidRead(*read) && variant.reads.size() < MaxReads;
                if (valid) {
                    variant.reads.push_back(*read);
                }
                rest = comma == std::string_view::npos ? std::string_view{}
                                                       : rest.substr(comma + 2);
            }
        }
        if (!valid) {
            ++count.dropped;
            continue;
        }
        std::ranges::sort(variant.reads);
        variant.hash = VariantHash(variant.runtime, variant.texture_bank, variant.reads);
        count.reads += variant.reads.size();
        ++count.variants;
        Merge(set, native_key, std::move(variant), false);
        auto& entry = entries[Key(set, native_key)];
        entry.corrected = std::max(entry.corrected, entry_corrected);
    }
    count.programs = last.size();
    return true;
}

void TranslationAnswers::Load(const std::filesystem::path& dir_, std::string header_) {
    std::scoped_lock lock{mutex};
    dir = dir_;
    header = std::move(header_);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string notes;
    const auto load = [&](const std::string& name, bool builtin) {
        LoadCount count;
        std::string error;
        const auto path = dir / name;
        if (!std::filesystem::exists(path, ec)) {
            notes += fmt::format(", {} none", name);
            return;
        }
        LoadFile(path, builtin, count, error);
        notes += fmt::format(", {} {} programs", name, count.programs);
        if (!error.empty()) {
            notes += fmt::format(" (ignored: {})", error);
        }
        if (count.dropped != 0) {
            notes += fmt::format(" ({} variants dropped by the content rule)", count.dropped);
        }
    };
    load(Common::Profiles::FileName(dir, Common::Profiles::Table::Answers, true), true);
    load(Common::Profiles::FileName(dir, Common::Profiles::Table::Answers, false), false);
    if (const auto path = dir / "import.txt"; std::filesystem::exists(path, ec)) {
        LoadCount count;
        std::string error;
        Import(path, count, error);
        notes += fmt::format(", import.txt {} variants", count.variants);
        if (!error.empty()) {
            notes += fmt::format(" ({})", error);
        }
        if (count.dropped != 0) {
            notes += fmt::format(" ({} lines dropped)", count.dropped);
        }
        auto done = dir / "import.done.txt";
        std::filesystem::rename(path, done, ec);
        dirty = true;
    }
    loaded_programs = entries.size();
    size_t largest{};
    u64 largest_key{};
    size_t longest_run{};
    for (auto& [key, entry] : entries) {
        entry.loaded = true;
        loaded_variants += entry.variants.size();
        for (StoredVariant& variant : entry.variants) {
            variant.loaded = true;
            loaded_reads += variant.reads.size();
            if (variant.reads.size() > largest) {
                largest = variant.reads.size();
                largest_key = key;
            }
            longest_run = std::max(longest_run, AdjacentWords(variant.reads));
        }
    }
    loaded = true;
    packed_reads = PackedReadsOn();
    LOG_INFO(Render_Vulkan,
             "Translation answers: reads kept packed after load = {} "
             "(DUFOLIUM_TEST_ANSWERS_PACKED_READS, a test)",
             packed_reads ? "on" : "off");
    if (packed_reads) {
        PackLoadedReads();
    }
    last_log_export = std::chrono::steady_clock::now();
    LOG_INFO(Render_Vulkan,
             "Translation answers: {} programs, {} variants, {} reads loaded from {}{}",
             loaded_programs, loaded_variants, loaded_reads, dir.filename().string(), notes);
    // The content rule: single values the translator read, never a block of the game's data.
    if (const auto found = entry_keys.find(largest_key); found != entry_keys.end()) {
        LOG_INFO(Render_Vulkan,
                 "Translation answers: largest variant {} reads ({} {:016x}), longest run of "
                 "adjacent constant words {}; {} variants kept for pipelines",
                 largest, SetName(found->second.first), found->second.second, longest_run,
                 pinned.size());
    }
}

bool TranslationAnswers::Has(size_t set, u64 native_key) const {
    std::scoped_lock lock{mutex};
    const auto found = entries.find(Key(set, native_key));
    return found != entries.end() && !found->second.variants.empty();
}

void TranslationAnswers::Pin(size_t set, u64 native_key, u64 variant) {
    std::scoped_lock lock{mutex};
    pinned.insert(PinKey(Key(set, native_key), variant));
}

bool TranslationAnswers::HasVariant(size_t set, u64 native_key, u64 variant) const {
    std::scoped_lock lock{mutex};
    const auto found = entries.find(Key(set, native_key));
    return found != entries.end() &&
           std::ranges::find(found->second.variants, variant, &StoredVariant::hash) !=
               found->second.variants.end();
}

std::vector<TranslationAnswers::Variant> TranslationAnswers::VariantsFor(size_t set,
                                                                         u64 native_key) const {
    std::vector<Variant> variants;
    std::scoped_lock lock{mutex};
    const auto found = entries.find(Key(set, native_key));
    if (found == entries.end()) {
        return variants;
    }
    for (const StoredVariant& stored : found->second.variants) {
        variants.push_back(Variant{
            .info = stored.runtime.Apply(set),
            .texture_bank = stored.texture_bank,
            .reads = ReadsOf(stored),
            .hash = stored.hash,
            .origin = !found->second.loaded ? Origin::NewProgram
                      : !stored.loaded      ? Origin::NewVariant
                                            : Origin::Known,
        });
    }
    return variants;
}

u64 TranslationAnswers::HashOf(size_t set, const Shader::RuntimeInfo& info,
                               const Shader::VaryingState& loads, u32 texture_bank,
                               std::span<const EnvRead> reads) {
    // As Record, without the table.
    const auto runtime = StoredRuntime::From(info, set, loads);
    if (!runtime || texture_bank >= MaxCbufBanks) {
        return 0;
    }
    std::vector<EnvRead> kept;
    kept.reserve(reads.size());
    for (const EnvRead& read : reads) {
        if (ValidRead(read)) {
            kept.push_back(read);
        }
    }
    if (kept.size() > MaxReads) {
        kept.resize(MaxReads);
    }
    return VariantHash(*runtime, texture_bank, kept);
}

u64 TranslationAnswers::Record(size_t set, u64 native_key, const Shader::RuntimeInfo& info,
                               const Shader::VaryingState& loads, u32 texture_bank,
                               std::span<const EnvRead> reads, bool* added) {
    if (native_key == 0) {
        return 0;
    }
    const auto runtime = StoredRuntime::From(info, set, loads);
    std::vector<EnvRead> kept;
    kept.reserve(reads.size());
    u64 refused_reads{};
    for (const EnvRead& read : reads) {
        if (ValidRead(read)) {
            kept.push_back(read);
        } else {
            ++refused_reads;
        }
    }
    const size_t read_count = kept.size();
    if (read_count > MaxReads) {
        kept.resize(MaxReads);
    }
    std::scoped_lock lock{mutex};
    if (!loaded) {
        return 0;
    }
    refused += refused_reads;
    if (!runtime || texture_bank >= MaxCbufBanks) {
        ++refused;
        return 0;
    }
    const u64 hash = VariantHash(*runtime, texture_bank, kept);
    const u64 key = Key(set, native_key);
    auto [it, inserted] = entries.try_emplace(key);
    Entry& entry = it->second;
    if (inserted) {
        entry_keys.emplace(key, std::make_pair(static_cast<u8>(set), native_key));
        ++new_programs;
    }
    dirty = true;
    // The draw's pipeline uses the variant: it stays past MaxVariants.
    pinned.insert(PinKey(key, hash));
    if (const auto same = std::ranges::find(entry.variants, hash, &StoredVariant::hash);
        same != entry.variants.end()) {
        if (const auto node = lacking.extract(PinKey(key, hash))) {
            lacked_drawn += node.mapped();
        }
        ++same->draws;
        Sort(entry);
        return hash;
    }
    // A variant whose boot build lacked reads gives way to the draw's when the draw's holds all
    // of its reads: the table keeps the reads instead of guessing them on every boot.
    u64 replaced_draws{};
    if (!lacking.empty() && std::ranges::is_sorted(kept)) {
        std::erase_if(entry.variants, [&](const StoredVariant& stored) {
            if (stored.runtime != *runtime || stored.texture_bank != texture_bank ||
                !(stored.packed ? std::ranges::includes(kept, ReadsOf(stored))
                                : std::ranges::includes(kept, stored.reads))) {
                return false;
            }
            const auto node = lacking.extract(PinKey(key, stored.hash));
            if (!node) {
                return false;
            }
            lacked_replaced += node.mapped();
            replaced_draws += stored.draws;
            ++replaced;
            return true;
        });
    }
    if (read_count > MaxReads) {
        ++cut;
        if (cut <= 8) {
            LOG_INFO(Render_Vulkan,
                     "Translation answers: {} {:016x} read {} values, kept the first {}",
                     SetName(set), native_key, read_count, MaxReads);
        }
    }
    if (!entry.variants.empty()) {
        ++entry.corrected;
        ++corrected;
    }
    if (evicted_variants.erase(PinKey(key, hash)) != 0) {
        ++evicted_needed;
    }
    ++new_variants;
    new_reads += kept.size();
    entry.variants.push_back(StoredVariant{
        .runtime = *runtime,
        .texture_bank = texture_bank,
        .reads = std::move(kept),
        .draws = 1 + replaced_draws,
        .hash = hash,
    });
    Sort(entry);
    if (!Trim(key, entry)) {
        ++full;
        if (std::ranges::find(entry.variants, hash, &StoredVariant::hash) ==
            entry.variants.end()) {
            return 0;
        }
    }
    if (added != nullptr) {
        *added = true;
    }
    return hash;
}

void TranslationAnswers::NoteMissingReads(size_t set, u64 native_key, u64 variant, Origin origin,
                                          std::span<const u32, 6> kinds) {
    u64 count{};
    for (const u32 kind : kinds) {
        count += kind;
    }
    if (count == 0) {
        return;
    }
    std::scoped_lock lock{mutex};
    if (!lacking.try_emplace(PinKey(Key(set, native_key), variant), count).second) {
        return;
    }
    missing_reads[static_cast<size_t>(origin)] += count;
    for (size_t kind = 0; kind < kinds.size(); ++kind) {
        missing_read_kinds[kind] += kinds[kind];
    }
}

void TranslationAnswers::NoteGuessCorrected(size_t set, u64 native_key) {
    std::scoped_lock lock{mutex};
    ++misses_guess;
    if (const auto found = entries.find(Key(set, native_key)); found != entries.end()) {
        ++found->second.corrected;
        ++corrected;
    }
}

void TranslationAnswers::NoteTableMiss(size_t set, u64 native_key,
                                       std::span<const u64> built_variants, u64 draw_variant) {
    std::string part;
    {
        std::scoped_lock lock{mutex};
        ++misses_table;
        if (misses_logged >= MaxMissesLogged) {
            return;
        }
        const auto found = entries.find(Key(set, native_key));
        const StoredVariant* draw = nullptr;
        const StoredVariant* built = nullptr;
        if (found != entries.end()) {
            for (const StoredVariant& variant : found->second.variants) {
                if (variant.hash == draw_variant) {
                    draw = &variant;
                }
                if (!built_variants.empty() && variant.hash == built_variants.front()) {
                    built = &variant;
                }
            }
        }
        if (draw_variant == 0 || draw == nullptr) {
            part = "the draw's answers weren't stored";
        } else if (std::ranges::find(built_variants, draw_variant) != built_variants.end()) {
            part = "same answers, other SPIR-V (the key lacks a part)";
        } else if (built == nullptr) {
            part = "the built variant left the table";
        } else if (built->texture_bank != draw->texture_bank) {
            part = fmt::format("texture bank {} vs {}", built->texture_bank, draw->texture_bank);
        } else if (auto runtime = RuntimeDiff(built->runtime, draw->runtime); !runtime.empty()) {
            part = "runtime info " + runtime;
        } else if (auto reads = built->packed || draw->packed
                                    ? ReadsDiff(ReadsOf(*built), ReadsOf(*draw))
                                    : ReadsDiff(built->reads, draw->reads);
                   !reads.empty()) {
            part = "read " + reads;
        } else {
            part = "address words only";
        }
        ++misses_logged;
    }
    LOG_INFO(Render_Vulkan, "Translation answers: table miss {} {:016x}: {} (built vs draw)",
             SetName(set), native_key, part);
}

std::vector<u8> TranslationAnswers::Serialize() const {
    Writer raw;
    raw.Put(static_cast<u32>(entries.size()));
    for (const auto& [key, entry] : entries) {
        const auto& [set, native_key] = entry_keys.at(key);
        raw.Put(set);
        raw.Put(native_key);
        raw.Put(entry.corrected);
        raw.Put(static_cast<u16>(entry.variants.size()));
        for (const StoredVariant& variant : entry.variants) {
            raw.Put(variant.draws);
            raw.Put(variant.texture_bank);
            PutRuntime(raw, variant.runtime);
            raw.Put(static_cast<u16>(ReadCount(variant)));
            const auto put = [&](const EnvRead& read) {
                raw.Put(static_cast<u8>(read.kind));
                raw.Put(read.key);
                raw.Put(read.value);
            };
            if (variant.packed) {
                ForEachPacked(variant.packed.get(), variant.packed_count, put);
                continue;
            }
            for (const EnvRead& read : variant.reads) {
                put(read);
            }
        }
    }
    const std::vector<u8> packed =
        Common::Compression::CompressDataZSTDDefault(raw.data.data(), raw.data.size());
    Writer file;
    file.Put(TableMagic);
    file.Put(TableVersion);
    file.Put(NormalizeVersion);
    file.Put(u32{});
    file.Put(static_cast<u64>(raw.data.size()));
    file.Put(Common::CityHash64(reinterpret_cast<const char*>(raw.data.data()), raw.data.size()));
    file.PutBytes(packed);
    return std::move(file.data);
}

std::vector<std::string> TranslationAnswers::ExportLines() const {
    std::vector<std::string> lines;
    for (const auto& [key, entry] : entries) {
        const auto& [set, native_key] = entry_keys.at(key);
        for (const StoredVariant& variant : entry.variants) {
            if (variant.builtin) {
                continue;
            }
            std::string reads;
            const auto text = [&](const EnvRead& read) {
                reads += reads.empty() ? "; reads: " : ", ";
                reads += ReadText(read);
            };
            if (variant.packed) {
                ForEachPacked(variant.packed.get(), variant.packed_count, text);
            } else {
                for (const EnvRead& read : variant.reads) {
                    text(read);
                }
            }
            lines.push_back(fmt::format("Answer {} {:016x} corrected={} draws={} bank={} runtime {}{}",
                                        SetName(set), native_key, entry.corrected, variant.draws,
                                        variant.texture_bank, RuntimeText(variant.runtime),
                                        reads));
        }
    }
    std::ranges::sort(lines);
    return lines;
}

void TranslationAnswers::Save(bool at_exit) {
    std::vector<u8> table;
    std::vector<std::string> lines;
    bool log_block{};
    {
        std::scoped_lock lock{mutex};
        if (!loaded || (!dirty && !at_exit)) {
            return;
        }
        dirty = false;
        table = Serialize();
        lines = ExportLines();
        const auto now = std::chrono::steady_clock::now();
        log_block = at_exit || now - last_log_export >= LogExportInterval;
        if (log_block) {
            last_log_export = now;
        }
    }
    const bool saved =
        WriteFile(dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Answers, false),
                  std::span{reinterpret_cast<const char*>(table.data()), table.size()});
    std::string joined;
    for (const std::string& line : lines) {
        joined += line;
        joined += '\n';
    }
    const u64 checksum = Common::CityHash64(joined.data(), joined.size());
    const std::string begin =
        fmt::format("{} {} {}", ExportBegin, header, lines.size());
    const std::string end = fmt::format("{} {} {:016x}", ExportEnd, lines.size(), checksum);
    const std::string text = begin + '\n' + joined + end + '\n';
    WriteFile(dir / "export.txt", text);
    if (!saved) {
        LOG_WARNING(Render_Vulkan, "Translation answers: saving {} failed",
                    (dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Answers, false)).string());
    }
    if (log_block) {
        LOG_INFO(Render_Vulkan, "{}", begin);
        for (const std::string& line : lines) {
            LOG_INFO(Render_Vulkan, "{}", line);
        }
        LOG_INFO(Render_Vulkan, "{}", end);
    }
}

std::string TranslationAnswers::Summary() const {
    std::scoped_lock lock{mutex};
    size_t variants{};
    size_t reads{};
    size_t largest{};
    size_t largest_program{};
    for (const auto& [key, entry] : entries) {
        variants += entry.variants.size();
        largest_program = std::max(largest_program, entry.variants.size());
        for (const StoredVariant& variant : entry.variants) {
            reads += ReadCount(variant);
            largest = std::max(largest, ReadCount(variant));
        }
    }
    const u64 lacked_new_program = missing_reads[static_cast<size_t>(Origin::NewProgram)];
    const u64 lacked_new_variant = missing_reads[static_cast<size_t>(Origin::NewVariant)];
    const u64 lacked_known = missing_reads[static_cast<size_t>(Origin::Known)];
    u64 lacked_kept{};
    for (const auto& [pin, count] : lacking) {
        lacked_kept += count;
    }
    const auto& kinds = missing_read_kinds;
    return fmt::format("Translation answers: {} programs (+{} new), {} variants (+{}), {} reads "
                       "(+{}, {} corrected); misses from the table {}, from guesses {}; reads "
                       "the table lacked {} ({} in new programs, {} in new variants, {} in known "
                       "variants; {} replaced by the draw's variant ({} variants), {} drawn with "
                       "the same reads, {} not drawn; by kind {} constant buffer values, {} "
                       "branch tables, {} storage pointers, {} indirect storage pointers, {} "
                       "texture types, {} texture formats); variants full {}, variants evicted {} "
                       "(evicted then needed {}), reads cut {}, refused {}; largest variant {} "
                       "reads, largest program {} variants",
                       entries.size(), new_programs, variants, new_variants, reads, new_reads,
                       corrected, misses_table, misses_guess,
                       lacked_new_program + lacked_new_variant + lacked_known, lacked_new_program,
                       lacked_new_variant, lacked_known, lacked_replaced, replaced, lacked_drawn,
                       lacked_kept, kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5],
                       full, evicted, evicted_needed, cut, refused, largest, largest_program) +
           (packed_reads ? fmt::format("; packed reads: {} variants, unpacked {} times",
                                       packed_variants, unpacked)
                         : std::string{});
}

} // namespace Vulkan
