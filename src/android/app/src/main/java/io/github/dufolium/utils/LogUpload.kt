// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package io.github.dufolium.utils

import android.app.ActivityManager
import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.os.Process
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.security.SecureRandom
import java.util.zip.GZIPOutputStream
import io.github.dufolium.BuildConfig
import io.github.dufolium.NativeLibrary
import io.github.dufolium.getPublicFilesDir

/**
 * Opt-in automatic log uploads.
 *
 * The unit of upload is one app process's emulator log (LOG_FILE_NAME). The native logger
 * rotates that file every time the app process starts, so the part of a log that has not been
 * sent yet is copied into a private outbox first ("snapshot"), and only the outbox is uploaded.
 * That keeps uploads independent of rotation and of the process that sends them.
 *
 * A snapshot is taken:
 *  - when the player leaves a game (EmulationActivity finishing),
 *  - when the app is swiped away from the recents screen (ForegroundService.onTaskRemoved),
 *  - on the next app start, for any part of the previous process's log that was never copied
 *    (crash, low-memory kill, force stop, or a swipe that did not get to run).
 *
 * Each snapshot holds only the bytes added since the last one for that log, so a log is never
 * sent twice. LogUploadJobService sends the outbox when the device has a network, in its own
 * process, and retries with back-off until the server accepts each file.
 *
 * Nothing is copied or sent unless the player said yes to the prompt (or the Settings switch)
 * and this build has an upload address (BuildConfig.LOG_UPLOAD_URL).
 */
object LogUpload {
    const val UPLOAD_PROCESS_SUFFIX = ":logupload"

    private const val PREFS_NAME = "log_upload"
    private const val KEY_ENABLED = "enabled"
    private const val KEY_CONSENT_ASKED = "consent_asked"
    private const val KEY_INSTALL_ID = "install_id"
    private const val KEY_LOG_ID = "log_id"
    private const val KEY_LOG_GAME = "log_game_started"
    private const val KEY_LOG_OFFSET = "log_sent_offset"
    private const val KEY_LAST_SNAPSHOT_MS = "last_snapshot_ms"

    // Written only by the :logupload process. SharedPreferences is not multi-process safe (a
    // process writes back its whole cached map), so that process never writes PREFS_NAME.
    private const val SENT_PREFS_NAME = "log_upload_sent"
    private const val KEY_LAST_SENT_MS = "last_sent_ms"

    private const val LOG_FILE_NAME = "eden_log.txt"
    private const val OUTBOX_DIR = "log-outbox"
    private const val JOB_ID = 0x4C4F47 // fixed id: one pending upload job at a time

    // Per snapshot: first 1 MiB and last 7 MiB of the new bytes (same cap as the report bundle).
    private const val HEAD_BYTES = 1L * 1024L * 1024L
    private const val TAIL_BYTES = 7L * 1024L * 1024L

    // Outbox limits: a device that stays offline keeps its newest snapshots only.
    private const val OUTBOX_MAX_FILES = 20
    private const val OUTBOX_MAX_BYTES = 48L * 1024L * 1024L

    private val lock = Any()

    /** This build has somewhere to send logs. Without it the prompt and switch are hidden. */
    val isConfigured: Boolean
        get() = BuildConfig.LOG_UPLOAD_URL.isNotBlank()

    private fun prefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun isEnabled(context: Context): Boolean =
        isConfigured && prefs(context).getBoolean(KEY_ENABLED, false)

    fun setEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit()
            .putBoolean(KEY_ENABLED, enabled)
            .putBoolean(KEY_CONSENT_ASKED, true)
            .apply()
        if (enabled) {
            installId(context)
        }
        if (!enabled) {
            // Turning it off also drops anything that was waiting to be sent.
            clearOutbox(context)
            cancelJob(context)
        } else {
            scheduleIfPending(context)
        }
    }

    /** True until the player has answered the prompt (or used the Settings switch). */
    fun shouldAskForConsent(context: Context): Boolean =
        isConfigured && !prefs(context).getBoolean(KEY_CONSENT_ASKED, false)

    /** Random id of this install, 32 hex chars. Holds nothing about the device or the player. */
    fun installId(context: Context): String {
        val p = prefs(context)
        p.getString(KEY_INSTALL_ID, null)?.let { return it }
        val bytes = ByteArray(16)
        SecureRandom().nextBytes(bytes)
        val id = bytes.joinToString("") { "%02x".format(it) }
        p.edit().putString(KEY_INSTALL_ID, id).apply()
        return id
    }

    /** Read-only lookup for the upload process (it must not create the id: see SENT_PREFS_NAME). */
    internal fun existingInstallId(context: Context): String? =
        prefs(context).getString(KEY_INSTALL_ID, null)

    private fun sentPrefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(SENT_PREFS_NAME, Context.MODE_PRIVATE)

    fun lastSentMillis(context: Context): Long = sentPrefs(context).getLong(KEY_LAST_SENT_MS, 0L)

    internal fun markSent(context: Context) {
        sentPrefs(context).edit().putLong(KEY_LAST_SENT_MS, System.currentTimeMillis()).apply()
    }

    fun isUploadProcess(context: Context): Boolean {
        val name = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            android.app.Application.getProcessName()
        } else {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            am?.runningAppProcesses?.firstOrNull { it.pid == Process.myPid() }?.processName
        }
        return name?.endsWith(UPLOAD_PROCESS_SUFFIX) == true
    }

    /**
     * Call from Application.onCreate in the main process, BEFORE the native logger starts (it
     * rotates the log file). Copies whatever the previous process logged after its last snapshot,
     * then starts tracking this process's log.
     */
    fun onProcessStart(context: Context) {
        // The upload process only reads the install id, so make sure it exists (main process).
        if (isEnabled(context)) {
            runCatching { installId(context) }
        }
        runCatching {
            var catchUp: Triple<String, RandomAccessFile, Long>? = null
            synchronized(lock) {
                val p = prefs(context)
                val previousId = p.getString(KEY_LOG_ID, null)
                val previousHadGame = p.getBoolean(KEY_LOG_GAME, false)
                val logFile = logFile(context)
                if (isEnabled(context) && previousId != null && previousHadGame && logFile.isFile) {
                    // Open it now: the logger renames the file right after this, and an open
                    // file keeps reading the same data. The copy itself runs off the main thread.
                    val raf = RandomAccessFile(logFile, "r")
                    val offset = p.getLong(KEY_LOG_OFFSET, 0L)
                    if (raf.length() != offset) {
                        catchUp = Triple(previousId, raf, offset)
                    } else {
                        raf.close()
                    }
                }
                p.edit()
                    .putString(KEY_LOG_ID, "${System.currentTimeMillis()}-${Process.myPid()}")
                    .putBoolean(KEY_LOG_GAME, false)
                    .putLong(KEY_LOG_OFFSET, 0L)
                    .commit()
            }
            val pending = catchUp
            if (pending == null) {
                scheduleIfPending(context)
                return
            }
            Thread({
                runCatching {
                    pending.second.use { raf ->
                        writeSnapshot(context, pending.first, "next-launch", false, raf, pending.third)
                    }
                    trimOutbox(context)
                    scheduleIfPending(context)
                }.onFailure { android.util.Log.w("Dufolium", "log upload: catch-up failed: $it") }
            }, "LogUploadCatchUp").start()
        }.onFailure { android.util.Log.w("Dufolium", "log upload: start check failed: $it") }
    }

    private fun logFile(context: Context): File =
        File(File(context.getPublicFilesDir(), "log"), LOG_FILE_NAME)

    /** A game started in this process, so its log is worth sending. */
    fun onGameStarted(context: Context) {
        prefs(context).edit().putBoolean(KEY_LOG_GAME, true).apply()
    }

    /** The player left the game or swiped the app away: copy the new log lines and send them. */
    fun onSessionEnd(context: Context, reason: String) {
        if (!isEnabled(context)) {
            return
        }
        runCatching {
            runCatching { NativeLibrary.flushLog() }
            synchronized(lock) {
                val p = prefs(context)
                val id = p.getString(KEY_LOG_ID, null) ?: return
                if (!p.getBoolean(KEY_LOG_GAME, false)) {
                    return
                }
                val logFile = logFile(context)
                if (!logFile.isFile) {
                    return
                }
                val written = RandomAccessFile(logFile, "r").use { raf ->
                    writeSnapshot(context, id, reason, true, raf, p.getLong(KEY_LOG_OFFSET, 0L))
                }
                if (written != null) {
                    p.edit()
                        .putLong(KEY_LOG_OFFSET, written)
                        .putLong(KEY_LAST_SNAPSHOT_MS, System.currentTimeMillis())
                        .commit()
                }
            }
            trimOutbox(context)
            scheduleIfPending(context)
        }.onFailure { android.util.Log.w("Dufolium", "log upload: snapshot failed: $it") }
    }

    fun outboxDir(context: Context): File = File(context.applicationContext.filesDir, OUTBOX_DIR)

    /**
     * Copies bytes [startOffset, end of file) of an open log into a new outbox file.
     * @return the end offset that was copied, or null if there was nothing new.
     */
    private fun writeSnapshot(
        context: Context,
        logId: String,
        reason: String,
        nativeReady: Boolean,
        raf: RandomAccessFile,
        startOffset: Long
    ): Long? {
        run {
            val size = raf.length()
            var offset = startOffset
            // The logger restarts the file when it passes its size limit (the old part becomes
            // <log name>.earlier.txt); then everything in the new file is unsent.
            if (offset > size) {
                offset = 0L
            }
            if (size <= offset) {
                return null
            }
            val dir = outboxDir(context)
            dir.mkdirs()
            val now = System.currentTimeMillis()
            val out = File(dir, "$logId-$now.txt.gz")
            val tmp = File(dir, out.name + ".part")
            GZIPOutputStream(BufferedOutputStream(FileOutputStream(tmp))).use { gz ->
                fun line(text: String = "") {
                    gz.write(text.toByteArray(Charsets.UTF_8))
                    gz.write('\n'.code)
                }
                line("Dufolium log upload")
                line("Reason: $reason")
                line("Log id: $logId")
                line("Bytes: $offset-$size of $LOG_FILE_NAME")
                line("Dufolium version: ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})")
                line("Device: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    line("Chipset: ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}")
                }
                line()
                // Why the previous process ended (swipe, crash, low-memory kill...), from Android.
                val exits = ReportBundle.recentExits(context)
                line("==== Recent exits ====")
                gz.write(ReportBundle.buildExitInfo(exits).toByteArray(Charsets.UTF_8))
                line()
                line("==== Last native crash ====")
                gz.write(
                    ReportBundle.buildLastNativeCrashInfo(exits, ReportBundle.readMemoryMappingLimit())
                        .toByteArray(Charsets.UTF_8)
                )
                line()
                if (nativeReady) {
                    line("==== Device ====")
                    runCatching {
                        ReportBundle.buildDeviceInfo(context, ReportBundle.readMemoryMappingLimit())
                    }.getOrNull()?.let { gz.write(it.toByteArray(Charsets.UTF_8)) }
                    line()
                }
                line("==== Log ====")
                copyCapped(raf, gz, offset, size)
                line()
                line("==== End of upload ====")
            }
            if (!tmp.renameTo(out)) {
                tmp.delete()
                return null
            }
            return size
        }
    }

    private fun copyCapped(raf: RandomAccessFile, out: java.io.OutputStream, start: Long, end: Long) {
        val total = end - start
        if (total <= HEAD_BYTES + TAIL_BYTES) {
            copyRange(raf, out, start, total)
            return
        }
        copyRange(raf, out, start, HEAD_BYTES)
        val dropped = total - HEAD_BYTES - TAIL_BYTES
        out.write("\n[... $dropped bytes left out ...]\n".toByteArray(Charsets.UTF_8))
        copyRange(raf, out, end - TAIL_BYTES, TAIL_BYTES)
    }

    private fun copyRange(raf: RandomAccessFile, out: java.io.OutputStream, start: Long, length: Long) {
        raf.seek(start)
        val buffer = ByteArray(64 * 1024)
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

    /** Outbox files, oldest first. */
    fun pendingFiles(context: Context): List<File> =
        outboxDir(context).listFiles { f -> f.isFile && f.name.endsWith(".txt.gz") }
            ?.sortedBy { it.name.substringAfterLast('-').removeSuffix(".txt.gz").toLongOrNull() ?: 0L }
            ?: emptyList()

    private fun trimOutbox(context: Context) {
        val files = pendingFiles(context).toMutableList()
        var bytes = files.sumOf { it.length() }
        while (files.isNotEmpty() && (files.size > OUTBOX_MAX_FILES || bytes > OUTBOX_MAX_BYTES)) {
            val oldest = files.removeAt(0)
            bytes -= oldest.length()
            oldest.delete()
        }
    }

    private fun clearOutbox(context: Context) {
        outboxDir(context).listFiles()?.forEach { it.delete() }
    }

    fun scheduleIfPending(context: Context) {
        if (!isEnabled(context) || pendingFiles(context).isEmpty()) {
            return
        }
        val scheduler = context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler
            ?: return
        if (scheduler.getPendingJob(JOB_ID) != null) {
            return
        }
        val job = JobInfo.Builder(
            JOB_ID,
            ComponentName(context, LogUploadJobService::class.java)
        )
            .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY)
            .setPersisted(true)
            .setBackoffCriteria(30_000L, JobInfo.BACKOFF_POLICY_EXPONENTIAL)
            .build()
        runCatching { scheduler.schedule(job) }
            .onFailure { android.util.Log.w("Dufolium", "log upload: schedule failed: $it") }
    }

    private fun cancelJob(context: Context) {
        (context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler)?.cancel(JOB_ID)
    }
}
