// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <regex>
#include <thread>

#include <android/log.h>
#include <fcntl.h>
#include <unistd.h>

#include <boost/algorithm/string/replace.hpp>
#include <fmt/ranges.h>

#include "common/fs/file.h"
#include "common/fs/fs.h"
#include "common/fs/fs_paths.h"
#include "common/fs/path_util.h"
#include "common/literals.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"

#include "common/logging.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/bounded_threadsafe_queue.h"

namespace Common::Log {

/// @brief A log entry. Log entries are store in a structured format to permit more varied output
/// formatting on different frontends, as well as facilitating filtering and aggregation.
struct Entry {
    char const* message = nullptr;
    size_t message_len = 0;
    std::chrono::microseconds timestamp;
    Class log_class{};
    Level log_level{};
    const char* filename = nullptr;
    const char* function = nullptr;
    uint32_t line_num = 0;
};

namespace {

/// @brief Returns the name of the passed log class as a C-string. Subclasses are separated by periods
/// instead of underscores as in the enumeration.
/// @note GetClassName is a macro defined by Windows.h, grrr...
const char* GetLogClassName(Class log_class) {
    switch (log_class) {
#define CLS(x) case Class::x: return #x;
#define SUB(x, y) case Class::x##_##y: return #x "." #y;
#include "common/log_classes.inc"
#undef CLS
#undef SUB
    default: return "?";
    }
}

/// @brief Returns the name of the passed log level as a C-string.
const char* GetLevelName(Level log_level) {
    switch (log_level) {
#define LVL(x) case Level::x: return #x;
    LVL(Trace)
    LVL(Debug)
    LVL(Info)
    LVL(Warning)
    LVL(Error)
    LVL(Critical)
#undef LVL
    default: return "?";
    }
}

// Some IDEs prefer <file>:<line> instead, so let's just do that :)
std::string FormatLogMessage(const Entry& entry) noexcept {
    if (!entry.filename) return "";
    auto const time_seconds = uint32_t(entry.timestamp.count() / 1000000);
    auto const time_fractional = uint32_t(entry.timestamp.count() % 1000000);
    auto const class_name = GetLogClassName(entry.log_class);
    auto const level_name = GetLevelName(entry.log_level);
    return fmt::format("[{:4d}.{:06d}] {} <{}> {}:{}:{}: {}\n", time_seconds, time_fractional, class_name, level_name, entry.filename, entry.line_num, entry.function, entry.message);
}

template <typename It>
Level GetLevelByName(const It begin, const It end) {
    for (u32 i = 0; i < u32(Level::Count); ++i) {
        const char* level_name = GetLevelName(Level(i));
        if (Common::ComparePartialString(begin, end, level_name))
            return Level(i);
    }
    return Level::Count;
}

template <typename It>
Class GetClassByName(const It begin, const It end) {
    for (u32 i = 0; i < u32(Class::Count); ++i) {
        const char* level_name = GetLogClassName(Class(i));
        if (Common::ComparePartialString(begin, end, level_name))
            return Class(i);
    }
    return Class::Count;
}

template <typename Iterator>
bool ParseFilterRule(Filter& instance, Iterator begin, Iterator end) {
    auto level_separator = std::find(begin, end, ':');
    if (level_separator == end) {
        LOG_ERROR(Log, "Invalid log filter. Must specify a log level after `:`: {}", std::string(begin, end));
        return false;
    }
    const Level level = GetLevelByName(level_separator + 1, end);
    if (level == Level::Count) {
        LOG_ERROR(Log, "Unknown log level in filter: {}", std::string(begin, end));
        return false;
    }
    if (Common::ComparePartialString(begin, level_separator, "*")) {
        instance.class_levels.fill(level);
        return true;
    }
    const Class log_class = GetClassByName(begin, level_separator);
    if (log_class == Class::Count) {
        LOG_ERROR(Log, "Unknown log class in filter: {}", std::string(begin, end));
        return false;
    }
    instance.SetClassLevel(log_class, level);
    return true;
}

/// @brief Trims up to and including the last of ../, ..\, src/, src\ in a string
/// do not be fooled this isn't generating new strings on .rodata :)
constexpr const char* TrimSourcePath(std::string_view source) noexcept {
    const auto rfind = [source](const std::string_view match) {
        return source.rfind(match) == source.npos ? 0 : (source.rfind(match) + match.size());
    };
    auto idx = (std::max)({rfind("src/"), rfind("src\\"), rfind("../"), rfind("..\\")});
    return source.data() + idx;
}

/// @brief Interface for logging backends.
struct Backend {
    virtual ~Backend() noexcept = default;
    virtual void Write(const Entry& entry) noexcept = 0;
    virtual void Flush() noexcept = 0;
};

/// @brief Formatting specifier (to use with printf) of the equivalent fmt::format() expression
#define CCB_PRINTF_FMT "[%4d.%06d] %s <%s> %s:%u:%s: %s"

/// @brief Instead of using fmt::format() just use the system's formatting capabilities directly
struct DirectFormatArgs {
    const char *class_name;
    const char *level_name;
    uint32_t time_seconds;
    uint32_t time_fractional;
};
[[nodiscard]] inline DirectFormatArgs GetDirectFormatArgs(Entry const& entry) noexcept {
    return {
        .class_name = GetLogClassName(entry.log_class),
        .level_name = GetLevelName(entry.log_level),
        .time_seconds = uint32_t(entry.timestamp.count() / 1000000),
        .time_fractional = uint32_t(entry.timestamp.count() % 1000000),
    };
}

/// @brief Backend that writes to stdout and with color
struct ColorConsoleBackend final : public Backend {
    explicit ColorConsoleBackend() noexcept {}
    ~ColorConsoleBackend() noexcept override {}
    void Write(const Entry& entry) noexcept override {
        if (enabled) {
            auto const color_str = [&entry]() -> const char* {
                switch (entry.log_level) {
                case Level::Debug: return "[0;36m"; // Cyan
                case Level::Info: return "[0;37m"; // Bright gray
                case Level::Warning: return "[1;33m"; // Bright yellow
                case Level::Error: return "[1;31m"; // Bright red
                case Level::Critical: return "[1;35m"; // Bright magenta
                default: return "[1;30m"; // Grey
                }
            }();
            auto const df = GetDirectFormatArgs(entry);
            // more restrictive, because take for example this simple prelude:
            // [  50.872256] Config <Info> common/settings.cpp:142:LogSettings:
            char buffer[256];
            auto result = fmt::format_to_n(buffer, sizeof(buffer) - 1, "\x1b{}[{:4d}.{:06d}] {} <{}> {}:{}:{}: ", color_str, df.time_seconds, df.time_fractional, df.class_name, df.level_name, entry.filename, entry.line_num, entry.function, entry.message);
            std::fwrite(buffer, 1, (std::min)(sizeof(buffer) - 1, result.size), stdout);
            std::fwrite(entry.message, 1, entry.message_len, stdout);
            std::fwrite("\x1b[0m\n", 1, sizeof("\x1b[0m\n"), stdout);
        }
    }
    void Flush() noexcept override {
        std::fflush(stdout);
    }
    std::atomic_bool enabled = false;
};

/// @brief Backend that writes to a file passed into the constructor
struct FileBackend final : public Backend {
    explicit FileBackend(const std::filesystem::path filename) noexcept {
        // Keep three old logs: .old2 -> .old3, .old -> .old2, and current -> .old.
        // A failed rename is non-fatal: startup continues and logs a warning in the new session.
        const auto rotate_to = [&](const std::filesystem::path& from,
                                   const std::filesystem::path& to) {
            std::error_code ec;
            if (!std::filesystem::exists(from, ec)) {
                return !ec;
            }
            std::filesystem::rename(from, to, ec);
            if (ec) {
                if (!startup_warning.empty()) {
                    startup_warning += "; ";
                }
                startup_warning += fmt::format("cannot rotate {} -> {} ({})", from.string(),
                                               to.string(), ec.message());
            }
            return !ec;
        };
        const auto rotate_chain = [&](const std::filesystem::path& path) {
            auto old1 = path;
            old1 += ".old.txt";
            auto old2 = path;
            old2 += ".old2.txt";
            auto old3 = path;
            old3 += ".old3.txt";
            rotate_to(old2, old3);
            rotate_to(old1, old2);
            // The earlier part of a session that passed the size limit goes with its log.
            auto earlier = path;
            earlier += EarlierSuffix;
            auto old_earlier = path;
            old_earlier += ".old.earlier.txt";
            rotate_to(earlier, old_earlier);
            return rotate_to(path, old1);
        };
        // If the log can't be moved, write this session to a second log (a second log file) so that
        // the previous session is kept and this one still gets the full size limit. If that one
        // can't be moved either, append to it.
        auto path = filename;
        auto mode = FS::FileAccessMode::Write;
        if (!rotate_chain(path)) {
            path = filename.parent_path() / filename.stem();
            path += "_2";
            path += filename.extension();
            if (!rotate_chain(path)) {
                mode = FS::FileAccessMode::Append;
            }
        }
        current_path = path;
        file.emplace(path, mode, FS::FileType::TextFile);
        // Count what is already there so the size limit still applies when appending.
        if (mode == FS::FileAccessMode::Append)
            bytes_written = file->GetSize();
    }
    ~FileBackend() noexcept override = default;

    void Write(const Entry& entry) noexcept override {
        if (!enabled)
            return;

        if (!startup_warning.empty()) {
            const std::string warning_line = fmt::format(
                "[0.000000] Frontend <Warning> common/logging.cpp:0:FileBackend: Log rotation warning: {}\n",
                startup_warning);
            bytes_written += file->WriteSpan(
                std::span<const char>{warning_line.begin(), warning_line.end()});
            startup_warning.clear();
        }

        auto message = FormatLogMessage(entry);
        bytes_written += file->WriteSpan(std::span<const char>{message.begin(), message.end()});

        // Option to log each line rather than 4k buffers
        if (Settings::values.log_flush_line.GetValue())
            file->Flush();

        using namespace Common::Literals;
        // Prevent logs from exceeding a set maximum size in the event that log entries are spammed.
        const auto write_limit = Settings::values.extended_logging.GetValue() ? 1_GiB : 250_MiB;
        const bool write_limit_exceeded = bytes_written > write_limit;
        if (write_limit_exceeded) {
            // A long session keeps its newest part: the full file becomes <log>.earlier.txt
            // (replacing the one before it) and the log starts again, so the session's last
            // one to two limits' worth of lines are on disk. Writing stops, as it always did,
            // only when the file cannot be moved or opened again.
            file->Flush();
            file->Close();
            auto earlier = current_path;
            earlier += EarlierSuffix;
            std::error_code ec;
            std::filesystem::rename(current_path, earlier, ec);
            file->Open(current_path,
                       ec ? FS::FileAccessMode::Append : FS::FileAccessMode::Write,
                       FS::FileType::TextFile);
            if (ec || !file->IsOpen()) {
                enabled = false;
                return;
            }
            bytes_written = 0;
            const std::string note = fmt::format(
                "[0.000000] Frontend <Info> common/logging.cpp:0:FileBackend: the log passed "
                "{} MiB and starts again here (part {} of this session); the lines before are in "
                "{}\n",
                write_limit >> 20, ++parts + 1, earlier.filename().string());
            bytes_written += file->WriteSpan(std::span<const char>{note.begin(), note.end()});
            file->Flush();
        } else if (entry.log_level >= Level::Error) {
            file->Flush();
        }
    }

    void Flush() noexcept override {
        if (file->IsOpen()) {
            file->Flush();
        }
    }
private:
    static constexpr const char* EarlierSuffix = ".earlier.txt";
    std::optional<FS::IOFile> file;
    std::filesystem::path current_path;
    std::string startup_warning;
    std::size_t bytes_written = 0;
    u32 parts = 0;
    bool enabled = true;
};
/// @brief Backend that keeps the last lines in memory, off unless the debug server turns it on
struct RingBackend final : public Backend {
    void Write(const Entry& entry) noexcept override {
        if (capacity.load(std::memory_order_relaxed) == 0) {
            return;
        }
        try {
            std::string text = FormatLogMessage(entry);
            if (!text.empty() && text.back() == '\n') {
                text.pop_back();
            }
            std::scoped_lock lock{mutex};
            lines.push_back({next_sequence++, std::move(text)});
            while (lines.size() > capacity.load(std::memory_order_relaxed)) {
                lines.pop_front();
            }
        } catch (const std::exception&) {
            // Out of memory: drop the line rather than the process.
        }
    }
    void Flush() noexcept override {}

    std::atomic<std::size_t> capacity{};
    std::mutex mutex;
    std::deque<RingLine> lines;
    u64 next_sequence = 1;
};
/// @brief Backend that writes to the Android logcat
struct LogcatBackend : public Backend {
    explicit LogcatBackend() noexcept = default;
    ~LogcatBackend() noexcept override = default;
    void Write(const Entry& entry) noexcept override {
        android_LogPriority android_log_priority = [&]() {
            switch (entry.log_level) {
            case Level::Debug: return ANDROID_LOG_DEBUG;
            case Level::Info: return ANDROID_LOG_INFO;
            case Level::Warning: return ANDROID_LOG_WARN;
            case Level::Error: return ANDROID_LOG_ERROR;
            case Level::Critical: return ANDROID_LOG_FATAL;
            case Level::Count:
            case Level::Trace: return ANDROID_LOG_VERBOSE;
            }
        }();
        auto const df = GetDirectFormatArgs(entry);
        __android_log_print(android_log_priority, "YuzuNative", "%s %s:%u:%s: %s", df.class_name, entry.filename, entry.line_num, entry.function, entry.message);
    }
    void Flush() noexcept override {}
};

/// @brief Static state as a singleton.
struct Impl {
    // Well, I mean it's the default constructor!
    explicit Impl() noexcept : filter(Level::Trace) {}

    template<typename F>
    void ForEachBackend(F&& lambda) noexcept {
        lambda(static_cast<Backend&>(color_console_backend));
        lambda(static_cast<Backend&>(ring_backend));
        if (file_backend)
            lambda(static_cast<Backend&>(*file_backend));
        lambda(static_cast<Backend&>(lc_backend));
    }

    Filter filter;
    ColorConsoleBackend color_console_backend{};
    RingBackend ring_backend{};
    std::optional<FileBackend> file_backend;
    std::mutex flush_mutex{};
    std::condition_variable_any flush_cv{};
    std::jthread flush_thread{};
    FileBackend* flush_target{};
    LogcatBackend lc_backend{};
    std::chrono::steady_clock::time_point time_origin{std::chrono::steady_clock::now()};
};
} // Anonymous namespace

void Filter::ParseFilterString(std::string_view filter_view) {
    auto clause_begin = filter_view.cbegin();
    while (clause_begin < filter_view.cend()) {
        auto clause_end = std::find(clause_begin, filter_view.cend(), ' ');
        // If clause isn't empty
        if (clause_end != clause_begin) {
            ParseFilterRule(*this, clause_begin, clause_end);
        }
        if (clause_end != filter_view.cend()) {
            // Skip over the whitespace
            ++clause_end;
        }
        clause_begin = clause_end;
    }
}

// Constructor shall NOT depend upon Settings() or whatever
// it's ran at global static ctor() time... so BE CAREFUL MFER!
static std::optional<Common::Log::Impl> logging_instance{};

void Initialize() {
    if (logging_instance) {
        LOG_WARNING(Log, "Reinitializing logging backend");
    } else {
        logging_instance.emplace();
        logging_instance->filter.ParseFilterString(Settings::values.log_filter.GetValue());
        using namespace Common::FS;
        const auto& log_dir = GetDufoliumPath(DufoliumPath::LogDir);
        void(CreateDir(log_dir));
        logging_instance->file_backend.emplace(log_dir / LOG_FILE);
        logging_instance->flush_target = &*logging_instance->file_backend;
        logging_instance->flush_thread = std::jthread([instance = &*logging_instance](
                                                          std::stop_token stop_token) {
            Common::SetCurrentThreadName("LogFlush");
            std::unique_lock lock{instance->flush_mutex};
            while (!stop_token.stop_requested()) {
                instance->flush_cv.wait_for(lock, stop_token, std::chrono::seconds(1),
                                            [] { return false; });
                if (stop_token.stop_requested()) {
                    break;
                }
                if (instance->flush_target) {
                    instance->flush_target->Flush();
                }
            }
        });
    }
}

void Start() {
}

void Flush() {
    if (logging_instance) {
        logging_instance->ForEachBackend([](Backend& backend) { backend.Flush(); });
    }
}

void Stop() {
    Flush();
}

void SetGlobalFilter(const Filter& filter) {
    if (logging_instance)
        logging_instance->filter = filter;
}

void SetColorConsoleBackendEnabled(bool enabled) {
    if (logging_instance)
        logging_instance->color_console_backend.enabled = enabled;
}

void SetRingCapacity(std::size_t capacity) {
    if (!logging_instance)
        return;
    auto& ring = logging_instance->ring_backend;
    std::scoped_lock lock{ring.mutex};
    ring.capacity.store(capacity, std::memory_order_relaxed);
    while (ring.lines.size() > capacity) {
        ring.lines.pop_front();
    }
}

std::vector<RingLine> ReadRing(u64 after) {
    std::vector<RingLine> result;
    if (!logging_instance)
        return result;
    auto& ring = logging_instance->ring_backend;
    std::scoped_lock lock{ring.mutex};
    for (const RingLine& line : ring.lines) {
        if (line.sequence > after) {
            result.push_back(line);
        }
    }
    return result;
}

bool IsLevelEnabled(Class log_class, Level log_level) {
    return logging_instance && logging_instance->filter.CheckMessage(log_class, log_level);
}

void FmtLogMessageImpl(Class log_class, Level log_level, const char* filename, unsigned int line_num, const char* function, fmt::string_view format, const fmt::format_args& args) {
    if (logging_instance && logging_instance->filter.CheckMessage(log_class, log_level)) {
        auto const flush = ::Settings::values.log_flush_line.GetValue();
        char buffer[BUFSIZ];
        auto result = fmt::vformat_to_n(buffer, sizeof(buffer) - 1, format, args);
        Entry e{
            .message = nullptr,
            .message_len = 0,
            .timestamp = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - logging_instance->time_origin),
            .log_class = log_class,
            .log_level = log_level,
            .filename = TrimSourcePath(filename),
            .function = function,
            .line_num = line_num,
        };
        if (result.size <= sizeof(buffer) - 1) {
            buffer[(std::min)(result.size, sizeof(buffer) - 1)] = '\0';
            e.message = buffer;
            e.message_len = (std::min)(result.size, sizeof(buffer) - 1);
            logging_instance->ForEachBackend([=](Backend& backend) {
                backend.Write(e);
                if (flush) backend.Flush();
            });
        } else {
            std::string s = fmt::vformat(format, args);
            e.message = s.c_str();
            e.message_len = s.size();
            logging_instance->ForEachBackend([=](Backend& backend) {
                backend.Write(e);
                if (flush) backend.Flush();
            });
        }
    }
}
} // namespace Common::Log
