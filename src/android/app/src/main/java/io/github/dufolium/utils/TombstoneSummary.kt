// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package io.github.dufolium.utils

import java.io.InputStream
import java.util.Locale

data class TombstoneSummary(
    val timestamp: String,
    val tid: Int,
    val processUptime: Int,
    val signal: SignalInfo?,
    val abortMessage: String,
    val threadName: String,
    val backtrace: List<BacktraceFrame>,
    val mappingCount: Int,
    val mappingGroups: List<Pair<Int, String>>
) {
    data class SignalInfo(
        val number: Int,
        val name: String,
        val code: Int,
        val codeName: String,
        val hasFaultAddress: Boolean,
        val faultAddress: Long
    )

    data class BacktraceFrame(
        val relPc: Long,
        val functionName: String,
        val functionOffset: Long,
        val fileName: String
    )

    fun toReport(exitLocalTime: String, maxMapCount: String): String {
        val lines = mutableListOf<String>()
        lines += "Time: $exitLocalTime"
        lines += "Crash record time: ${timestamp.ifBlank { "unknown" }}"
        lines += "Process uptime: $processUptime s"
        lines += "Thread: ${threadName.ifBlank { "unknown" }} (tid $tid)"

        val signalLine = if (signal == null) {
            "Signal: unknown"
        } else {
            buildString {
                append("Signal: ")
                append(signal.name.ifBlank { "unknown" })
                append(" (")
                append(signal.number)
                append("), code ")
                append(signal.codeName.ifBlank { "unknown" })
                append(" (")
                append(signal.code)
                append(")")
                if (signal.hasFaultAddress) {
                    append(", fault address 0x")
                    append(java.lang.Long.toUnsignedString(signal.faultAddress, 16))
                }
            }
        }
        lines += signalLine
        if (abortMessage.isNotBlank()) {
            lines += "Abort message: $abortMessage"
        }
        lines += "Backtrace:"

        if (backtrace.isEmpty()) {
            lines += "  (none)"
        } else {
            backtrace.take(40).forEachIndexed { index, frame ->
                val pc = String.format(Locale.ROOT, "%016x", frame.relPc)
                val file = frame.fileName.ifBlank { "(unknown)" }
                if (frame.functionName.isBlank()) {
                    lines += String.format(Locale.ROOT, "  #%02d pc %s  %s", index, pc, file)
                } else {
                    lines += String.format(
                        Locale.ROOT,
                        "  #%02d pc %s  %s (%s+%d)",
                        index,
                        pc,
                        file,
                        frame.functionName,
                        frame.functionOffset
                    )
                }
            }
        }

        lines += "Memory mappings: $mappingCount (this device's limit: $maxMapCount)"
        lines += "Most mappings by name:"
        if (mappingGroups.isEmpty()) {
            lines += "  0  (none)"
        } else {
            mappingGroups.forEach { (count, name) ->
                lines += "  $count  $name"
            }
        }
        return lines.joinToString(separator = "\n", postfix = "\n")
    }

    companion object {
        fun parse(input: InputStream): TombstoneSummary {
            val reader = ProtoReader(input.readBytes())
            var timestamp = ""
            var tid = 0
            var processUptime = 0
            var signal: SignalInfo? = null
            var abortMessage = ""
            val threads = mutableMapOf<Int, ThreadInfo>()
            val mappingNames = mutableListOf<String>()

            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                val field = tag ushr 3
                when (field) {
                    4 -> timestamp = reader.readString()
                    6 -> tid = reader.readVarint64().toInt()
                    10 -> signal = parseSignal(reader.readSubReader())
                    14 -> abortMessage = reader.readString()
                    16 -> {
                        val entry = parseThreadEntry(reader.readSubReader())
                        val thread = entry.second
                        if (thread != null) {
                            threads[entry.first] = thread
                        }
                    }
                    17 -> {
                        val name = parseMemoryMapping(reader.readSubReader())
                        mappingNames += name
                    }
                    20 -> processUptime = reader.readVarint64().toInt()
                    else -> reader.skip(tag and 7)
                }
            }

            val threadName = threads[tid]?.name ?: "unknown"
            val backtrace = threads[tid]?.backtrace ?: emptyList()
            val groups = summarizeMappings(mappingNames)
            return TombstoneSummary(
                timestamp = timestamp,
                tid = tid,
                processUptime = processUptime,
                signal = signal,
                abortMessage = abortMessage,
                threadName = threadName,
                backtrace = backtrace,
                mappingCount = mappingNames.size,
                mappingGroups = groups
            )
        }

        private data class ThreadInfo(
            val name: String,
            val backtrace: List<BacktraceFrame>
        )

        private fun parseThreadEntry(reader: ProtoReader): Pair<Int, ThreadInfo?> {
            var key = 0
            var value: ThreadInfo? = null
            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                when (tag ushr 3) {
                    1 -> key = reader.readVarint64().toInt()
                    2 -> value = parseThread(reader.readSubReader())
                    else -> reader.skip(tag and 7)
                }
            }
            return key to value
        }

        private fun parseThread(reader: ProtoReader): ThreadInfo {
            var id = 0
            var name = ""
            val backtrace = mutableListOf<BacktraceFrame>()
            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                when (tag ushr 3) {
                    1 -> id = reader.readVarint64().toInt()
                    2 -> name = reader.readString()
                    4 -> backtrace += parseBacktraceFrame(reader.readSubReader())
                    else -> reader.skip(tag and 7)
                }
            }
            val threadName = if (name.isBlank() && id != 0) "tid-$id" else name
            return ThreadInfo(threadName, backtrace)
        }

        private fun parseSignal(reader: ProtoReader): SignalInfo {
            var number = 0
            var name = ""
            var code = 0
            var codeName = ""
            var hasFaultAddress = false
            var faultAddress = 0L
            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                when (tag ushr 3) {
                    1 -> number = reader.readVarint64().toInt()
                    2 -> name = reader.readString()
                    3 -> code = reader.readVarint64().toInt()
                    4 -> codeName = reader.readString()
                    8 -> hasFaultAddress = reader.readVarint64() != 0L
                    9 -> faultAddress = reader.readVarint64()
                    else -> reader.skip(tag and 7)
                }
            }
            return SignalInfo(number, name, code, codeName, hasFaultAddress, faultAddress)
        }

        private fun parseBacktraceFrame(reader: ProtoReader): BacktraceFrame {
            var relPc = 0L
            var functionName = ""
            var functionOffset = 0L
            var fileName = ""
            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                when (tag ushr 3) {
                    1 -> relPc = reader.readVarint64()
                    4 -> functionName = reader.readString()
                    5 -> functionOffset = reader.readVarint64()
                    6 -> fileName = reader.readString()
                    else -> reader.skip(tag and 7)
                }
            }
            return BacktraceFrame(relPc, functionName, functionOffset, fileName)
        }

        private fun parseMemoryMapping(reader: ProtoReader): String {
            var mappingName = ""
            while (!reader.isAtEnd()) {
                val tag = reader.readTag()
                if (tag ushr 3 == 7) {
                    mappingName = reader.readString()
                } else {
                    reader.skip(tag and 7)
                }
            }
            return mappingName
        }

        private fun summarizeMappings(names: List<String>): List<Pair<Int, String>> {
            val groups = mutableMapOf<String, Int>()
            for (name in names) {
                val normalized = normalizeMappingName(name)
                groups[normalized] = (groups[normalized] ?: 0) + 1
            }
            return groups
                .map { (name, count) -> count to name }
                .sortedWith(compareByDescending<Pair<Int, String>> { it.first }.thenBy { it.second })
                .take(15)
        }

        private fun normalizeMappingName(original: String): String {
            var name = original
            if (name.endsWith(" (deleted)")) {
                name = name.removeSuffix(" (deleted)")
            }
            if (name.startsWith("[anon:")) {
                name = DIGITS.replace(name, "#")
            }
            if (name.isBlank()) {
                name = "(no name)"
            }
            return if (name.length > 100) {
                name.take(100)
            } else {
                name
            }
        }

        private val DIGITS = Regex("\\d+")
    }
}

private class ProtoReader(private val data: ByteArray) {
    private var pos = 0

    fun isAtEnd(): Boolean = pos >= data.size

    fun readTag(): Int {
        return readVarint64().toInt()
    }

    fun readVarint64(): Long {
        var result = 0L
        var shift = 0
        while (shift < 64) {
            val b = readByte().toInt() and 0xFF
            result = result or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) {
                return result
            }
            shift += 7
        }
        throw IllegalStateException("Malformed varint")
    }

    fun readString(): String {
        val length = readVarint64().toInt()
        val bytes = readBytes(length)
        return bytes.toString(Charsets.UTF_8)
    }

    fun readSubReader(): ProtoReader {
        val length = readVarint64().toInt()
        return ProtoReader(readBytes(length))
    }

    fun skip(wireType: Int) {
        when (wireType) {
            0 -> readVarint64()
            1 -> skipBytes(8)
            2 -> skipBytes(readVarint64().toInt())
            5 -> skipBytes(4)
            else -> throw IllegalStateException("Unsupported wire type $wireType")
        }
    }

    private fun readByte(): Byte {
        if (pos >= data.size) {
            throw IllegalStateException("Unexpected end of protobuf")
        }
        return data[pos++]
    }

    private fun readBytes(length: Int): ByteArray {
        if (length < 0 || pos + length > data.size) {
            throw IllegalStateException("Invalid length-delimited field")
        }
        val out = data.copyOfRange(pos, pos + length)
        pos += length
        return out
    }

    private fun skipBytes(length: Int) {
        if (length < 0 || pos + length > data.size) {
            throw IllegalStateException("Invalid skip length")
        }
        pos += length
    }
}
