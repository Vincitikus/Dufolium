// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package io.github.dufolium.disk_shader_cache

import android.os.SystemClock
import androidx.annotation.Keep
import androidx.lifecycle.ViewModelProvider
import io.github.dufolium.NativeLibrary
import io.github.dufolium.R
import io.github.dufolium.model.EmulationViewModel
import io.github.dufolium.utils.Log
import java.text.NumberFormat

@Keep
object DiskShaderCacheProgress {
    private var emulationViewModel: EmulationViewModel? = null

    private var stepStage = -1
    private var stepStartMs = 0L
    private var stepStartDone = 0
    private var lastDone = 0

    @JvmStatic
    fun loadProgress(stage: Int, progress: Int, max: Int) {
        val emulationActivity = NativeLibrary.sEmulationActivity.get()
        if (emulationActivity == null) {
            Log.error("[DiskShaderCacheProgress] EmulationActivity not present")
            return
        }

        emulationActivity.runOnUiThread {
            // Leaving the game can close the activity before this runs (the weak reference is
            // empty by then, which crashed the app): use the activity captured above, if alive.
            if (emulationActivity.isFinishing || emulationActivity.isDestroyed) {
                return@runOnUiThread
            }
            val callbackStage = LoadCallbackStage.values()[stage]
            // The precache's first step reports before Prepare.
            if (callbackStage == LoadCallbackStage.Prepare || emulationViewModel == null) {
                emulationViewModel =
                    ViewModelProvider(emulationActivity)[EmulationViewModel::class.java]
            }
            when (callbackStage) {
                LoadCallbackStage.Prepare -> {}
                LoadCallbackStage.Build, LoadCallbackStage.Warm -> emulationViewModel?.updateProgress(
                    emulationActivity.getString(R.string.building_shaders),
                    progress,
                    max
                )

                LoadCallbackStage.ReadFiles,
                LoadCallbackStage.Compute,
                LoadCallbackStage.Graphics,
                LoadCallbackStage.Pipelines -> {
                    val (step, name) = when (callbackStage) {
                        LoadCallbackStage.ReadFiles -> 1 to R.string.precache_step_read_files
                        LoadCallbackStage.Compute -> 2 to R.string.precache_step_compute
                        LoadCallbackStage.Graphics -> 3 to R.string.precache_step_graphics
                        else -> 4 to R.string.precache_step_pipelines
                    }
                    val detail = emulationActivity.getString(
                        R.string.precache_step,
                        step,
                        emulationActivity.getString(name),
                        NumberFormat.getIntegerInstance().format(progress),
                        NumberFormat.getIntegerInstance().format(max)
                    ) + timeLeft(emulationActivity, stage, progress, max)
                    emulationViewModel?.setPrecacheActive(true)
                    emulationViewModel?.setPrecacheDetail(detail)
                    // One message for the whole precache: a new text restarts its scroll.
                    emulationViewModel?.updateProgress(
                        emulationActivity.getString(R.string.precache_title),
                        progress,
                        max
                    )
                }

                LoadCallbackStage.Complete -> {
                    stepStage = -1
                    emulationViewModel?.setPrecacheActive(false)
                }
            }
        }
    }

    /// The time left in the current step, from its rate so far; empty until the rate settles.
    private fun timeLeft(context: android.content.Context, stage: Int, done: Int, max: Int): String {
        val now = SystemClock.elapsedRealtime()
        if (stage != stepStage || done < lastDone) {
            stepStage = stage
            stepStartMs = now
            stepStartDone = done
        }
        lastDone = done
        val elapsedMs = now - stepStartMs
        val doneInStep = done - stepStartDone
        if (max <= 0 || done >= max || elapsedMs < 10_000 || doneInStep * 100L < max) {
            return ""
        }
        val leftMs = elapsedMs * (max - done) / doneInStep
        val minutes = ((leftMs + 59_999) / 60_000).toInt()
        return if (minutes <= 1) {
            context.getString(R.string.precache_under_a_minute)
        } else {
            context.getString(R.string.precache_minutes_left, minutes)
        }
    }

    // Equivalent to VideoCore::LoadCallbackStage
    enum class LoadCallbackStage {
        Prepare, Build, Complete, Warm, ReadFiles, Compute, Graphics, Pipelines
    }
}
