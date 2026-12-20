// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package io.github.dufolium.model

import android.content.Intent
import android.net.Uri
import android.os.Parcelable
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.util.HashSet
import kotlinx.parcelize.Parcelize
import kotlinx.serialization.Serializable
import io.github.dufolium.NativeLibrary
import io.github.dufolium.R
import io.github.dufolium.DufoliumApplication
import io.github.dufolium.activities.EmulationActivity
import io.github.dufolium.fragments.EmulationFragment
import io.github.dufolium.utils.DirectoryInitialization
import io.github.dufolium.utils.FileUtil
import io.github.dufolium.utils.NativeConfig
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter

@Parcelize
@Serializable
class Game(
    val title: String = "",
    val path: String,
    val programId: String = "",
    val developer: String = "",
    var version: String = "",
    val isHomebrew: Boolean = false
) : Parcelable {
    val keyAddedToLibraryTime get() = "${path}_AddedToLibraryTime"
    val keyLastPlayedTime get() = "${path}_LastPlayed"

    // Loose ExeFS (Switch 2) entries hold the real exefs/main path instead of a content URI.
    val isLooseExeFS get() = path.startsWith("/")

    val fileExists: Boolean
        get() = if (isLooseExeFS) {
            File(path).isFile
        } else {
            val uri = Uri.parse(path)
            DocumentFile.fromSingleUri(DufoliumApplication.appContext, uri)?.exists() == true
        }

    val settingsName: String
        get() {
            val programIdLong = programId.toLongOrNull() ?: 0L
            return if (programIdLong == 0L) {
                FileUtil.getFilename(Uri.parse(path))
            } else {
                "0" + programIdLong.toString(16).uppercase()
            }
        }

    val programIdHex: String
        get() {
            val programIdLong = programId.toLongOrNull() ?: 0L
            return if (programIdLong == 0L) {
                "0"
            } else {
                "0" + programIdLong.toString(16).uppercase()
            }
        }

    val saveZipName: String
        get() = "$title ${DufoliumApplication.appContext.getString(R.string.save_data).lowercase()} - ${
        LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm"))
        }.zip"

    val saveDir: String
        get() = NativeConfig.getSaveDir() + NativeLibrary.getSavePath(programId)

    val addonDir: String
        get() = DirectoryInitialization.userDirectory + "/load/" + programIdHex + "/"

    val launchIntent: Intent
        get() = Intent(DufoliumApplication.appContext, EmulationActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            if (isLooseExeFS) {
                putExtra(EmulationFragment.EXTRA_EXEFS_PATH, File(path).parent)
            } else {
                data = Uri.parse(path)
            }
        }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as Game

        if (title != other.title) return false
        if (path != other.path) return false
        if (programId != other.programId) return false
        if (developer != other.developer) return false
        if (version != other.version) return false
        if (isHomebrew != other.isHomebrew) return false

        return true
    }

    override fun hashCode(): Int {
        var result = title.hashCode()
        result = 31 * result + path.hashCode()
        result = 31 * result + programId.hashCode()
        result = 31 * result + developer.hashCode()
        result = 31 * result + version.hashCode()
        result = 31 * result + isHomebrew.hashCode()
        return result
    }

    companion object {
        val extensions: Set<String> = HashSet(
            listOf("xci", "nsp", "nca", "nro", "nsz", "xcz", "nup")
        )
    }
}
