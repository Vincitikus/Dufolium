// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package io.github.dufolium.utils

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import android.provider.DocumentsContract
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import io.github.dufolium.BuildConfig
import io.github.dufolium.NativeLibrary
import io.github.dufolium.features.DocumentProvider
import io.github.dufolium.features.settings.model.StringSetting
import io.github.dufolium.getPublicFilesDir

object ReportBundle {
    private const val REPORT_FILE_NAME = "dufolium-report.txt"
    private const val OLD_REPORT_FILE_NAME = "dufolium-report.zip"
    private const val EMULATOR_LOG_CAP_BYTES = 8L * 1024L * 1024L
    private const val EMULATOR_LOG_HEAD_BYTES = 1L * 1024L * 1024L
    private const val EMULATOR_LOG_TAIL_BYTES = 7L * 1024L * 1024L
    private const val GPU_LOG_CAP_BYTES = 1L * 1024L * 1024L
    private const val GPU_LOG_HEAD_BYTES = 256L * 1024L
    private const val GPU_LOG_TAIL_BYTES = 768L * 1024L
    private val REPORT_LOG_FILES = listOf(
        "eden_log.txt",
        "eden_log.txt.earlier.txt",
        "eden_log.txt.old.txt",
        "eden_log.txt.old.earlier.txt",
        "eden_gpu.log",
        "eden_gpu.log.old.txt"
    )
    private val localTimeFormat: DateTimeFormatter =
        DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss z", Locale.ROOT)

    fun build(context: Context): android.net.Uri? {
        return runCatching {
            runCatching { NativeLibrary.flushLog() }

            val logDir = File(context.getPublicFilesDir(), "log")
            if (!logDir.exists()) {
                logDir.mkdirs()
            }

            val oldReportZip = File(logDir, OLD_REPORT_FILE_NAME)
            if (oldReportZip.exists()) {
                runCatching { oldReportZip.delete() }
            }

            val reportFile = File(logDir, REPORT_FILE_NAME)
            val recentExits = recentExits(context)
            val maxMapCount = readMemoryMappingLimit()

            BufferedOutputStream(FileOutputStream(reportFile)).use { out ->
                writeLine(out, "Dufolium report")
                writeLine(
                    out,
                    "Made by Settings > Share debug logs. It holds no keys, firmware, or game files."
                )
                writeLine(out)

                writeSection(out, "Device", buildDeviceInfo(context, maxMapCount))
                writeSection(out, "Recent exits", buildExitInfo(recentExits))
                writeSection(out, "Last native crash", buildLastNativeCrashInfo(recentExits, maxMapCount))

                for ((name, heading) in logSectionHeadings()) {
                    val file = File(logDir, name)
                    if (!file.exists() || !file.isFile) {
                        continue
                    }
                    writeLogSection(out, heading, file)
                }

                writeLine(out, "==== End of report ====")
            }

            DocumentsContract.buildDocumentUri(
                DocumentProvider.AUTHORITY,
                "${DocumentProvider.ROOT_ID}/log/$REPORT_FILE_NAME"
            )
        }.getOrNull()
    }

    private fun logSectionHeadings(): List<Pair<String, String>> {
        return listOf(
            "eden_log.txt" to "Current log",
            "eden_log.txt.earlier.txt" to "Current log, the part before it passed the size limit",
            "eden_log.txt.old.txt" to "Previous log",
            "eden_log.txt.old.earlier.txt" to
                "Previous log, the part before it passed the size limit",
            "eden_gpu.log" to "GPU log",
            "eden_gpu.log.old.txt" to "Previous GPU log"
        )
    }

    private fun writeSection(out: BufferedOutputStream, title: String, body: String) {
        writeLine(out, "==== $title ====")
        if (body.isEmpty()) {
            writeLine(out)
        } else {
            out.write(body.toByteArray(Charsets.UTF_8))
            if (!body.endsWith('\n')) {
                writeLine(out)
            }
        }
        writeLine(out)
    }

    private fun writeLogSection(out: BufferedOutputStream, heading: String, file: File) {
        writeLine(out, "==== $heading: ${file.name} (${file.length()} bytes) ====")
        val (capBytes, headBytes, tailBytes) = if (file.name.startsWith("eden_gpu.")) {
            Triple(GPU_LOG_CAP_BYTES, GPU_LOG_HEAD_BYTES, GPU_LOG_TAIL_BYTES)
        } else {
            Triple(EMULATOR_LOG_CAP_BYTES, EMULATOR_LOG_HEAD_BYTES, EMULATOR_LOG_TAIL_BYTES)
        }
        copyWithCap(out, file, capBytes, headBytes, tailBytes)
        writeLine(out)
        writeLine(out)
    }

    private fun copyWithCap(
        out: BufferedOutputStream,
        file: File,
        capBytes: Long,
        headBytes: Long,
        tailBytes: Long
    ) {
        val total = file.length()
        if (total <= capBytes) {
            file.inputStream().use { input ->
                input.copyTo(out)
            }
            return
        }

        val dropped = total - (headBytes + tailBytes)
        RandomAccessFile(file, "r").use { raf ->
            copyRange(raf, out, 0L, headBytes)
            writeLine(out)
            writeLine(out, "[... $dropped bytes left out ...]")
            copyRange(raf, out, total - tailBytes, tailBytes)
        }
    }

    private fun copyRange(
        raf: RandomAccessFile,
        out: BufferedOutputStream,
        start: Long,
        length: Long
    ) {
        if (length <= 0L) {
            return
        }
        raf.seek(start)
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        var left = length
        while (left > 0L) {
            val read = raf.read(buffer, 0, minOf(buffer.size.toLong(), left).toInt())
            if (read <= 0) {
                break
            }
            out.write(buffer, 0, read)
            left -= read
        }
    }

    private fun writeLine(out: BufferedOutputStream, line: String = "") {
        out.write(line.toByteArray(Charsets.UTF_8))
        out.write('\n'.code)
    }

    internal fun readMemoryMappingLimit(): String {
        val value = runCatching {
            File("/proc/sys/vm/max_map_count").readText(Charsets.UTF_8).trim()
        }.getOrNull()
        return if (value.isNullOrBlank()) "unknown" else value
    }

    internal fun buildDeviceInfo(context: Context, maxMapCount: String): String {
        val manager =
            context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        runCatching { manager?.getMemoryInfo(memInfo) }

        val totalMemBytes = memInfo.totalMem
        val advertisedMemBytes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            memInfo.advertisedMem
        } else {
            0L
        }
        val availableMemBytes = memInfo.availMem

        val selectedDriver = GpuDriverHelper.customDriverSettingData
        val selectedDriverPath = StringSetting.DRIVER_PATH.getString()
        val systemDriverInfo = runCatching { GpuDriverHelper.getSystemDriverInfo() }.getOrNull()
        val gpuDriverInUse = if (selectedDriverPath.isBlank() || selectedDriver.name == null) {
            val version = systemDriverInfo?.firstOrNull { !it.isNullOrBlank() } ?: "unknown"
            "System driver, version $version"
        } else {
            val name = selectedDriver.name ?: "unknown"
            val version = selectedDriver.version ?: "unknown"
            val author = selectedDriver.author ?: "unknown"
            "$name, version $version, author $author"
        }

        val chipset = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val socManufacturer = Build.SOC_MANUFACTURER.takeIf { it.isNotBlank() } ?: "unknown"
            val socModel = Build.SOC_MODEL.takeIf { it.isNotBlank() } ?: "unknown"
            "$socManufacturer $socModel"
        } else {
            Build.HARDWARE.takeIf { it.isNotBlank() } ?: "unknown"
        }

        val gpu = runCatching {
            val hookPath = GpuDriverHelper.hookLibPath
            if (hookPath.isNullOrBlank()) {
                null
            } else {
                GpuDriverHelper.getGpuModel(hookLibPath = hookPath)
            }
        }.getOrNull()?.takeIf { it.isNotBlank() } ?: "unknown"

        val androidVersion = Build.VERSION.RELEASE.takeIf { it.isNotBlank() } ?: "unknown"
        val securityPatch = Build.VERSION.SECURITY_PATCH.takeIf { it.isNotBlank() } ?: "unknown"
        val manufacturer = Build.MANUFACTURER.takeIf { it.isNotBlank() } ?: "unknown"
        val model = Build.MODEL.takeIf { it.isNotBlank() } ?: "unknown"
        val localTime = localTimeFormat.format(java.time.ZonedDateTime.now())

        val lines = mutableListOf(
            "Dufolium version: ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})",
            "Manufacturer and model: $manufacturer $model",
            "Chipset: $chipset",
            "GPU: $gpu",
            "GPU driver in use: $gpuDriverInUse",
            "Android: $androidVersion, API ${Build.VERSION.SDK_INT}, security patch $securityPatch",
            "Total RAM MB: ${bytesToMegabytes(totalMemBytes)}",
            "Available RAM MB: ${bytesToMegabytes(availableMemBytes)}",
            "Memory mapping limit: $maxMapCount",
            "Report local time: $localTime"
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && advertisedMemBytes > 0L) {
            lines.add(7, "Advertised RAM MB: ${bytesToMegabytes(advertisedMemBytes)}")
        }
        return lines.joinToString(separator = "\n", postfix = "\n")
    }

    internal fun recentExits(context: Context): List<ApplicationExitInfo>? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return null
        }
        val manager =
            context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                ?: return null

        return runCatching {
            manager.getHistoricalProcessExitReasons(
                context.packageName,
                0,
                5
            )
        }.getOrNull()
    }

    internal fun buildExitInfo(reasons: List<ApplicationExitInfo>?): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            return "Exit history needs Android 11 or newer.\n"
        }
        if (reasons == null) {
            return "Exit history unavailable: unknown\n"
        }

        if (reasons.isEmpty()) {
            return "No recent process exits were reported.\n"
        }

        val builder = StringBuilder()
        reasons.sortedByDescending { it.timestamp }.forEach { info ->
            val localTime = if (info.timestamp > 0L) {
                localTimeFormat.format(
                    Instant.ofEpochMilli(info.timestamp).atZone(ZoneId.systemDefault())
                )
            } else {
                "unknown"
            }
            val reasonText = reasonName(info.reason)
            val description = info.description?.takeIf { it.isNotBlank() } ?: "unknown"
            builder.append("Time: ").append(localTime).append('\n')
            builder.append("Reason: ").append(reasonText).append('\n')
            builder.append("Status: ").append(info.status).append('\n')
            builder.append("Importance: ").append(importanceName(info.importance))
                .append(" (").append(info.importance).append(")\n")
            builder.append("PSS MB: ").append(kilobytesToMegabytes(info.pss)).append('\n')
            builder.append("RSS MB: ").append(kilobytesToMegabytes(info.rss)).append('\n')
            builder.append("Description: ").append(description).append("\n\n")
        }
        return builder.toString()
    }

    internal fun buildLastNativeCrashInfo(reasons: List<ApplicationExitInfo>?, maxMapCount: String): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S || reasons == null) {
            return "No native crash record from Android.\n"
        }
        val nativeCrash = reasons
            .asSequence()
            .filter { it.reason == ApplicationExitInfo.REASON_CRASH_NATIVE }
            .maxByOrNull { it.timestamp }
            ?: return "No native crash record from Android.\n"
        val traceStream = runCatching { nativeCrash.getTraceInputStream() }.getOrNull()
            ?: return "No native crash record from Android.\n"

        return runCatching {
            traceStream.use { input ->
                val summary = TombstoneSummary.parse(input)
                val localTime = if (nativeCrash.timestamp > 0L) {
                    localTimeFormat.format(
                        Instant.ofEpochMilli(nativeCrash.timestamp).atZone(ZoneId.systemDefault())
                    )
                } else {
                    "unknown"
                }
                summary.toReport(localTime, maxMapCount)
            }
        }.getOrElse { error ->
            "Crash record unreadable: ${error::class.java.name}\n"
        }
    }

    private fun bytesToMegabytes(value: Long): String {
        if (value <= 0L) {
            return "unknown"
        }
        return String.format(Locale.ROOT, "%.1f", value / (1024.0 * 1024.0))
    }

    private fun kilobytesToMegabytes(value: Long): String {
        if (value <= 0L) {
            return "0.0"
        }
        return String.format(Locale.ROOT, "%.1f", value / 1024.0)
    }

    private fun reasonName(reason: Int): String {
        return when (reason) {
            ApplicationExitInfo.REASON_ANR -> "ANR (app not responding)"
            ApplicationExitInfo.REASON_CRASH -> "crash"
            ApplicationExitInfo.REASON_CRASH_NATIVE -> "native crash"
            ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "dependency died"
            ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE ->
                "excessive resource usage"
            ApplicationExitInfo.REASON_EXIT_SELF -> "app exited itself"
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "initialization failure"
            ApplicationExitInfo.REASON_LOW_MEMORY ->
                "low memory: Android closed Dufolium to free memory"
            ApplicationExitInfo.REASON_OTHER -> "other"
            ApplicationExitInfo.REASON_FREEZER ->
                "killed while frozen in the background"
            ApplicationExitInfo.REASON_PACKAGE_STATE_CHANGE ->
                "the app was disabled or changed"
            ApplicationExitInfo.REASON_PACKAGE_UPDATED ->
                "the app was updated"
            ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "permission change"
            ApplicationExitInfo.REASON_SIGNALED -> "killed by signal"
            ApplicationExitInfo.REASON_USER_REQUESTED -> "user requested"
            ApplicationExitInfo.REASON_USER_STOPPED -> "user stopped"
            else -> reason.toString()
        }
    }

    private fun importanceName(importance: Int): String {
        return when (importance) {
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND ->
                "foreground"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND_SERVICE ->
                "foreground service"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_VISIBLE ->
                "visible"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_PERCEPTIBLE ->
                "perceptible"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_SERVICE ->
                "service"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_CACHED ->
                "cached"
            ActivityManager.RunningAppProcessInfo.IMPORTANCE_GONE ->
                "gone"
            else -> "unknown"
        }
    }
}
