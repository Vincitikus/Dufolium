// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright yuzu/Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// import android.annotation.SuppressLint
import com.android.build.gradle.api.ApplicationVariant
import kotlin.collections.setOf
import org.jlleitschuh.gradle.ktlint.reporter.ReporterType
import com.github.triplet.gradle.androidpublisher.ReleaseStatus
import org.gradle.api.tasks.Copy

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("kotlin-parcelize")
    kotlin("plugin.serialization") version "1.9.20"
    id("androidx.navigation.safeargs.kotlin")
    id("org.jlleitschuh.gradle.ktlint") version "11.4.0"
    id("com.github.triplet.play") version "3.8.6"
    id("idea")
}

/**
 * Use the number of seconds/10 since Jan 1 2016 as the versionCode.
 * This lets us upload a new build at most every 10 seconds for the
 * next 680 years.
 */
val autoVersion = System.getenv("DUFOLIUM_VERSION_CODE")?.toIntOrNull()
    ?: (((System.currentTimeMillis() / 1000) - 1451606400) / 10).toInt() // PC-local test override, never pushed

val dufoliumDir = project(":Dufolium").projectDir
val mainlineApplicationId =
    providers.gradleProperty("dufoliumApplicationId").orElse("io.github.dufolium").get()
val mainlineAppName = providers.gradleProperty("dufoliumAppName").orElse("Dufolium").get()

@Suppress("UnstableApiUsage")
android {
    namespace = "io.github.dufolium"

    compileSdkVersion = "android-36"
    ndkVersion = "28.2.13676358"

    // -PDUFOLIUM_PUBLIC=1: a public release build. The flash-watch debug tool is left out, the
    // app is not profileable from the shell, and env.txt is not read (DUFOLIUM_RELEASE_BUILD).
    // Test builds keep all three.
    val isPublicBuild = project.findProperty("DUFOLIUM_PUBLIC")?.toString() == "1"

    val isNightly =
        providers.gradleProperty("nightly").orNull?.toBooleanStrictOrNull() ?: false

    buildFeatures {
        viewBinding = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        // This is necessary for libadrenotools custom driver loading
        jniLibs.useLegacyPackaging = true
        // Public releases ship without the Vulkan validation layer (a debug tool the
        // DUFOLIUM_DOWNLOAD_ANDROID_VVL build copies into jniLibs).
        if (isPublicBuild) {
            jniLibs.excludes += "**/libVkLayer_khronos_validation.so"
        }
    }

    // Public release builds merge src/public/AndroidManifest.xml (drops the APK-install
    // permission the nightly-only updater needs).
    if (isPublicBuild) {
        sourceSets.getByName("release").manifest.srcFile("src/public/AndroidManifest.xml")
    }

    androidResources {
        generateLocaleConfig = true
    }

    defaultConfig {
        applicationId = "io.github.dufolium"
        minSdk = 24
        targetSdk = 36
        versionName = getGitVersion()
        versionCode = autoVersion
        manifestPlaceholders += mapOf("profileableShell" to (!isPublicBuild).toString())

        // Opt-in log uploads (utils/LogUpload.kt). Empty URL = feature hidden and off.
        // Set on the build machine: -PDUFOLIUM_LOG_UPLOAD_URL=... -PDUFOLIUM_LOG_UPLOAD_KEY=...
        // or the same names as environment variables. Never commit the real values.
        val logUploadUrl = (project.findProperty("DUFOLIUM_LOG_UPLOAD_URL") as String?)
            ?: System.getenv("DUFOLIUM_LOG_UPLOAD_URL") ?: ""
        val logUploadKey = (project.findProperty("DUFOLIUM_LOG_UPLOAD_KEY") as String?)
            ?: System.getenv("DUFOLIUM_LOG_UPLOAD_KEY") ?: ""
        buildConfigField("String", "LOG_UPLOAD_URL", "\"${logUploadUrl.trim()}\"")
        buildConfigField("String", "LOG_UPLOAD_KEY", "\"${logUploadKey.trim()}\"")

        externalNativeBuild {
            cmake {
                val extraCMakeArgs =
                    (project.findProperty("DUFOLIUM_ANDROID_ARGS") as String?)?.split("\\s+".toRegex())
                        ?: emptyList()

                arguments.addAll(
                    listOf(
                        "-DENABLE_QT=0", // Don't use QT
                        "-DENABLE_WEB_SERVICE=1", // Enable web service
                        "-DANDROID_ARM_NEON=true", // cryptopp requires Neon to work
                        "-DDUFOLIUM_USE_CPM=ON",
                        "-DCPMUTIL_FORCE_BUNDLED=ON",
                        "-DDUFOLIUM_USE_BUNDLED_FFMPEG=ON",
                        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                        "-DBUILD_TESTING=OFF",
                        "-DDUFOLIUM_TESTS=OFF",
                        "-DDYNARMIC_TESTS=OFF",
                        *extraCMakeArgs.toTypedArray()
                    )
                )

                if (isPublicBuild) {
                    arguments.add("-DDUFOLIUM_FLASH_WATCH=OFF")
                    // Public releases read no env.txt: only the built-in defaults apply.
                    arguments.add("-DDUFOLIUM_RELEASE_BUILD=ON")
                }

                if (isNightly) {
                    arguments.addAll(listOf(
                        "-DENABLE_UPDATE_CHECKER=ON",
                        "-DNIGHTLY_BUILD=ON",
                    ))
                }

                abiFilters("arm64-v8a")
            }
        }
    }

    val keystoreFile = System.getenv("ANDROID_KEYSTORE_FILE")
    // A public build is never signed with the debug key: a silent fallback would change the
    // signing key under users, and Android then refuses the update. Fail instead.
    if (isPublicBuild) {
        val alias = System.getenv("ANDROID_KEY_ALIAS")
        val problem = when {
            keystoreFile.isNullOrBlank() -> "ANDROID_KEYSTORE_FILE is not set"
            !file(keystoreFile).isFile -> "the keystore file $keystoreFile does not exist"
            file(keystoreFile).name == "debug.keystore" -> "the keystore is a debug keystore"
            alias.isNullOrBlank() -> "ANDROID_KEY_ALIAS is not set"
            alias == "androiddebugkey" -> "the key alias is the debug alias"
            System.getenv("ANDROID_KEYSTORE_PASS").isNullOrEmpty() -> "ANDROID_KEYSTORE_PASS is not set"
            else -> null
        }
        if (problem != null) {
            throw GradleException(
                "-PDUFOLIUM_PUBLIC=1 needs the release key: $problem. " +
                    "Use tools/build-android-dufolium.ps1 -Public with DUFOLIUM_RELEASE_KEYSTORE " +
                    "and DUFOLIUM_RELEASE_KEY_ALIAS set."
            )
        }
    }
    signingConfigs {
        if (keystoreFile != null) {
            create("release") {
                storeFile = file(keystoreFile)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASS")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("ANDROID_KEYSTORE_PASS")
            }
        }
        create("default") {
            storeFile = file("$projectDir/debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    // The app name is constructed with the appNameSuffix and appNameBase manifest placeholders
    // suffix is used for build type--remember to include a space beforehand

    // Define build types, which are orthogonal to product flavors.
    buildTypes {
        // Signed by release key, allowing for upload to Play Store.
        release {
            signingConfig = if (keystoreFile != null) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("default")
            }

            if (isNightly) {
                applicationIdSuffix = ".nightly"
                manifestPlaceholders += mapOf("appNameSuffix" to " Nightly")
            } else {
                manifestPlaceholders += mapOf("appNameSuffix" to "")
            }

            isMinifyEnabled = true
            isDebuggable = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }

        // builds a release build that doesn't need signing
        // Attaches 'debug' suffix to version and package name, allowing installation alongside the release build.
        register("relWithDebInfo") {
            isDefault = true
            signingConfig = signingConfigs.getByName("default")
            isDebuggable = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )

            manifestPlaceholders += mapOf("appNameSuffix" to " Debug Release")

            versionNameSuffix = "-relWithDebInfo"
            applicationIdSuffix = ".relWithDebInfo"
            isJniDebuggable = true
        }

        // Signed by debug key disallowing distribution on Play Store.
        // Attaches 'debug' suffix to version and package name, allowing installation alongside the release build.
        debug {
            signingConfig = signingConfigs.getByName("default")
            isDebuggable = true
            isJniDebuggable = true
            versionNameSuffix = "-debug"
            applicationIdSuffix = ".debug"

            manifestPlaceholders += mapOf("appNameSuffix" to " Debug")
        }
    }

    // appNameBase is used for the primary identifier
    // this should be "Dufolium <flavorName>"
    flavorDimensions.add("version")
    productFlavors {
        create("mainline") {
            applicationId = mainlineApplicationId
            dimension = "version"
            isDefault = true
            minSdk = 33

            manifestPlaceholders += mapOf("appNameBase" to mainlineAppName)
            resValue("string", "app_name_suffixed", mainlineAppName)

            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }

        create("genshinSpoof") {
            dimension = "version"
            minSdk = 35
            manifestPlaceholders += mapOf("appNameBase" to "Dufolium Optimized")
            resValue("string", "app_name_suffixed", "Dufolium Optimized")
            applicationId = "com.miHoYo.Yuanshen"

            externalNativeBuild {
                cmake {
                    arguments.add("-DGENSHIN_SPOOF=ON")
                }
            }

            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }

        create("legacy") {
            dimension = "version"
            minSdk = 29
            manifestPlaceholders += mapOf("appNameBase" to "Dufolium Legacy")
            resValue("string", "app_name_suffixed", "Dufolium Legacy")
            applicationId = "io.github.dufolium.legacy"

            externalNativeBuild {
                cmake {
                    arguments.add("-DDUFOLIUM_LEGACY=ON")
                }
            }

            sourceSets {
                getByName("legacy") {
                    res.srcDirs("src/main/legacy")
                }
            }

            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }

        create("chromeOS") {
            dimension = "version"
            manifestPlaceholders += mapOf("appNameBase" to "Dufolium ChromeOS")
            resValue("string", "app_name_suffixed", "Dufolium ChromeOS")

            ndk {
                abiFilters += listOf("x86_64")
            }

            externalNativeBuild {
                cmake {
                    abiFilters("x86_64")
                }
            }
        }
    }

    externalNativeBuild {
        cmake {
            version = "3.31.5"
            path = file("${dufoliumDir}/CMakeLists.txt")
        }
    }

    productFlavors.all {
        val currentName = manifestPlaceholders["appNameBase"] as? String ?: "Dufolium"
        val suffix = if (isNightly) " Nightly" else ""

        // apply nightly suffix I/A
        resValue("string", "app_name_suffixed", "$currentName$suffix")
        val resourceName = if (name == "mainline") {
            providers.gradleProperty("dufoliumAppName").orElse("Dufolium").get()
        } else {
            "Dufolium"
        }
        resValue("string", "app_name", "$resourceName$suffix")
    }

    sourceSets {
        named("main") {
            java.srcDir("${dufoliumDir}/externals/generated/sdl/java")
            kotlin.srcDir("${dufoliumDir}/externals/generated/sdl/java")
        }
    }
}

idea {
    module {
        // Inclusion to exclude build/ dir from non-Android
        excludeDirs.add(file("${dufoliumDir}/build"))

        // also exclude CPM cache from automatic indexing
        excludeDirs.add(file("${dufoliumDir}/.cache"))
    }
}

tasks.register<Delete>("ktlintReset", fun Delete.() {
    delete(File(layout.buildDirectory.toString() + File.separator + "intermediates/ktLint"))
})

val showFormatHelp = {
    logger.lifecycle(
        "If this check fails, please try running \"gradlew ktlintFormat\" for automatic " +
                "codestyle fixes"
    )
}
tasks.getByPath("ktlintKotlinScriptCheck").doFirst { showFormatHelp.invoke() }
tasks.getByPath("ktlintMainSourceSetCheck").doFirst { showFormatHelp.invoke() }
tasks.getByPath("loadKtlintReporters").dependsOn("ktlintReset")

ktlint {
    version.set("0.47.1")
    android.set(true)
    ignoreFailures.set(false)
    disabledRules.set(
        setOf(
            "no-wildcard-imports",
            "package-name",
            "import-ordering"
        )
    )
    reporters {
        reporter(ReporterType.CHECKSTYLE)
    }
}

play {
    val keyPath = System.getenv("SERVICE_ACCOUNT_KEY_PATH")
    if (keyPath != null) {
        serviceAccountCredentials.set(File(keyPath))
    }
    track.set(System.getenv("STORE_TRACK") ?: "internal")
    releaseStatus.set(ReleaseStatus.COMPLETED)
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.recyclerview:recyclerview:1.4.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.1")
    implementation("androidx.fragment:fragment-ktx:1.8.6")
    implementation("androidx.documentfile:documentfile:1.0.1")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.preference:preference-ktx:1.2.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("io.coil-kt:coil:2.2.2")
    implementation("androidx.core:core-splashscreen:1.0.1")
    implementation("com.fasterxml.jackson.module:jackson-module-kotlin:2.17.2")
    implementation("androidx.window:window:1.3.0")
    implementation("androidx.swiperefreshlayout:swiperefreshlayout:1.1.0")
    implementation("org.commonmark:commonmark:0.22.0")
    implementation("androidx.navigation:navigation-fragment-ktx:2.8.9")
    implementation("androidx.navigation:navigation-ui-ktx:2.8.9")
    implementation("info.debatty:java-string-similarity:2.0.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.6.3")
    implementation("androidx.compose.ui:ui-graphics-android:1.7.8")
    implementation("androidx.compose.ui:ui-text-android:1.7.8")
    implementation("net.swiftzer.semver:semver:2.0.0")
}

fun runGitCommand(command: List<String>): String {
    return try {
        ProcessBuilder(command)
            .directory(project.rootDir)
            .redirectOutput(ProcessBuilder.Redirect.PIPE)
            .redirectError(ProcessBuilder.Redirect.PIPE)
            .start()
            .inputStream.bufferedReader()
            .use { it.readText() }
            .trim()
    } catch (e: Exception) {
        logger.error("Cannot find git")
        ""
    }
}

fun getGitVersion(): String {
    val gitVersion = runGitCommand(
        listOf(
            "git",
            "describe",
            "--always",
            "--long"
        )
    ).replace(Regex("(-0)?-[^-]+$"), "")
    val versionName = if (System.getenv("GITHUB_ACTIONS") != null) {
        System.getenv("GIT_TAG_NAME") ?: gitVersion
    } else {
        gitVersion
    }
    return versionName.ifEmpty { "0.0" }
}

afterEvaluate {
    val artifactsDir = layout.projectDirectory.dir("${dufoliumDir}/artifacts")
    val outputsDir = layout.buildDirectory.dir("outputs").get()

    android.applicationVariants.forEach { variant ->
        val variantName = variant.name
        val variantTask = variantName.replaceFirstChar { it.uppercaseChar() }

        val flavor = variant.flavorName
        val type = variant.buildType.name

        val baseName = "app-$flavor-$type"

        val apkFile = outputsDir.file("apk/$flavor/$type/$baseName.apk")
        val aabFile = outputsDir.file("bundle/$variantName/$baseName.aab")

        val taskName = "copy${variantTask}Outputs"

        tasks.register<Copy>(taskName) {
            group = "publishing"
            description = "Copy APK and AAB for $variantName to $artifactsDir"

            from(apkFile)
            from(aabFile)
            into(artifactsDir)

            dependsOn("assemble${variantTask}")
            dependsOn("bundle${variantTask}")
        }
    }
}
