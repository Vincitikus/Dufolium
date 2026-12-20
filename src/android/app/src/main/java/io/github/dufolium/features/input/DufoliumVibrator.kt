// SPDX-FileCopyrightText: 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package io.github.dufolium.features.input

import android.content.Context
import android.os.Build
import android.os.CombinedVibration
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.InputDevice
import androidx.annotation.Keep
import androidx.annotation.RequiresApi
import io.github.dufolium.DufoliumApplication

@Keep
@Suppress("DEPRECATION")
interface DufoliumVibrator {
    fun supportsVibration(): Boolean

    fun vibrate(intensity: Float)

    companion object {
        fun getControllerVibrator(device: InputDevice): DufoliumVibrator =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                DufoliumVibratorManager(device.vibratorManager)
            } else {
                DufoliumVibratorManagerCompat(device.vibrator)
            }

        fun getSystemVibrator(): DufoliumVibrator =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vibratorManager = DufoliumApplication.appContext
                    .getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                DufoliumVibratorManager(vibratorManager)
            } else {
                val vibrator = DufoliumApplication.appContext
                    .getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
                DufoliumVibratorManagerCompat(vibrator)
            }

        fun getVibrationEffect(intensity: Float): VibrationEffect? {
            if (intensity > 0f) {
                return VibrationEffect.createOneShot(
                    50,
                    (255.0 * intensity).toInt().coerceIn(1, 255)
                )
            }
            return null
        }
    }
}

@RequiresApi(Build.VERSION_CODES.S)
class DufoliumVibratorManager(private val vibratorManager: VibratorManager) : DufoliumVibrator {
    override fun supportsVibration(): Boolean {
        return vibratorManager.vibratorIds.isNotEmpty()
    }

    override fun vibrate(intensity: Float) {
        val vibration = DufoliumVibrator.getVibrationEffect(intensity) ?: return
        vibratorManager.vibrate(CombinedVibration.createParallel(vibration))
    }
}

class DufoliumVibratorManagerCompat(private val vibrator: Vibrator) : DufoliumVibrator {
    override fun supportsVibration(): Boolean {
        return vibrator.hasVibrator()
    }

    override fun vibrate(intensity: Float) {
        val vibration = DufoliumVibrator.getVibrationEffect(intensity) ?: return
        vibrator.vibrate(vibration)
    }
}
