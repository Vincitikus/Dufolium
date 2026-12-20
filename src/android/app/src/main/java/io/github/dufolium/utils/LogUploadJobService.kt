// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package io.github.dufolium.utils

import android.app.job.JobParameters
import android.app.job.JobService
import java.io.IOException
import java.util.concurrent.TimeUnit
import io.github.dufolium.BuildConfig
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody

/**
 * Sends the log outbox (see LogUpload). Runs in its own ":logupload" process, which skips the
 * emulator start-up in DufoliumApplication, so a background upload never loads the native
 * library or rotates the emulator log.
 *
 * Server replies: 2xx = stored, file deleted. 400/413 = the server will never take this file,
 * deleted. Anything else (no network, 404, 429, 5xx) = kept, and the job is retried with
 * exponential back-off by JobScheduler.
 */
class LogUploadJobService : JobService() {
    @Volatile
    private var worker: Thread? = null

    override fun onStartJob(params: JobParameters): Boolean {
        val thread = Thread({
            val retry = runCatching { sendAll() }.getOrElse { true }
            jobFinished(params, retry)
        }, "LogUpload")
        worker = thread
        thread.start()
        return true
    }

    override fun onStopJob(params: JobParameters): Boolean {
        worker?.interrupt()
        return true // the system stopped us (network lost etc.): try again later
    }

    /** @return true if some files are still waiting and the job should run again. */
    private fun sendAll(): Boolean {
        if (!LogUpload.isEnabled(this)) {
            return false
        }
        val url = BuildConfig.LOG_UPLOAD_URL
        val client = OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .writeTimeout(60, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .build()
        // Read only: this process never writes the main "log_upload" prefs file.
        val installId = LogUpload.existingInstallId(this) ?: return true
        val gzipType = "application/gzip".toMediaType()

        for (file in LogUpload.pendingFiles(this)) {
            if (Thread.currentThread().isInterrupted) {
                return true
            }
            val request = Request.Builder()
                .url(url)
                .header("X-Upload-Key", BuildConfig.LOG_UPLOAD_KEY)
                .header("X-Install-Id", installId)
                .header("X-App-Version", BuildConfig.VERSION_NAME)
                .header("X-Log-Name", file.name)
                .post(file.asRequestBody(gzipType))
                .build()
            val code = try {
                client.newCall(request).execute().use { it.code }
            } catch (e: IOException) {
                return true
            }
            when {
                code in 200..299 -> {
                    file.delete()
                    LogUpload.markSent(this)
                }
                code == 400 || code == 413 -> file.delete()
                else -> return true
            }
        }
        return false
    }
}
