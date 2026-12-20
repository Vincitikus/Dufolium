# SPDX-FileCopyrightText: 2026 Dufolium contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Default (no -Pgo): the release build. ThinLTO on, and the pinned PGO profile applied to
# $DefaultPgoScope when the profile exists: -PgoProfile, else $env:DUFOLIUM_PGO_PROFILE, else
# <repo>\..\pgo\dufolium-current.profdata. Without a profile it builds plain (ThinLTO only) and
# says so with a loud WARNING (at the start and again at the end); it never fails for a missing
# profile. The profile's md5 is printed for the ledger, its first 8 hex go into the build as
# DUFOLIUM_PGO_PROFILE_ID (the app logs "PGO profile <id>" or "PGO profile none" at start), and a
# PGO build ends with the count of mismatched (out-of-date) functions and unprofiled files.
# -Pgo off: the plain build exactly as before (no profile; ThinLTO only with -ThinLto).
# -Pgo generate|use: explicit profile-guided build (see DUFOLIUM_PGO in CMakeLists.txt); use
# needs -PgoProfile. The CMake arguments differ per kind, so the native build lands in its own
# .cxx directory per kind.
# -ThinLto: DUFOLIUM_THIN_LTO=ON for -Pgo off/generate/use; -NoThinLto turns it off by default.
# -SymbolOrder <file>: DUFOLIUM_SYMBOL_ORDER (hot functions first, one mangled name a line).
# -PgoScope <targets>: DUFOLIUM_PGO_SCOPE (profile only these targets, comma separated).
# -PgoCorePlain <regex>: DUFOLIUM_PGO_CORE_PLAIN (core sources kept plain; no spaces).
# -Public: a public release build. Passes -PDUFOLIUM_PUBLIC=1 (no flash-watch debug tool, not
# profileable from the shell), signs with the release key instead of the debug key, and writes
# <apk>.sha256 plus the signing certificate's SHA-256 next to the APK for the release page.
# The release key is read from $env:DUFOLIUM_RELEASE_KEYSTORE and $env:DUFOLIUM_RELEASE_KEY_ALIAS;
# The password comes from the Windows Credential Manager (generic credential
# "dufolium-release-key", stored once with: cmdkey /generic:dufolium-release-key /user:dufolium /pass
# which prompts for it); if that credential is missing it is asked for at the prompt. It is never
# written to a file or the log, and reaches Gradle only through this process's environment (not
# its command line), cleared after the build. Keep the keystore off git.
# -Public also refuses unless DUFOLIUM_LOG_UPLOAD_URL and DUFOLIUM_LOG_UPLOAD_KEY are set, each as a
# Gradle property (user or project gradle.properties) or an environment variable (the opt-in log
# upload is hidden in a build without them).
# $env:DUFOLIUM_CCACHE: path to ccache (no spaces) turns the compile cache on; unset builds without
# it. CCACHE_DIR and the other ccache settings come from the environment.
param(
    [ValidateSet("", "off", "generate", "use")] [string]$Pgo = "",
    [string]$PgoProfile = "",
    [switch]$ThinLto,
    [switch]$NoThinLto,
    [string]$SymbolOrder = "",
    [string]$PgoScope = "",
    [string]$PgoCorePlain = "",
    [switch]$Public
)

# The scope the default build profiles (widened only after an ABBA shows a gain).
$DefaultPgoScope = "video_core"

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($env:ANDROID_HOME)) {
    $env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA "Android\Sdk"
}
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME

# Privacy check: kept outside the repository; $env:DUFOLIUM_PRIVACY_CHECK names the script, which
# gets this checkout's root as -RepoRoot.
# Unset: normal builds skip it, -Public builds refuse. Before anything builds, -Public refuses any
# commit whose author or committer is not the no-reply identity or whose message holds a private
# word; test builds warn on HEAD.
$privacyCheck = $null
if (-not [string]::IsNullOrWhiteSpace($env:DUFOLIUM_PRIVACY_CHECK) -and (Test-Path $env:DUFOLIUM_PRIVACY_CHECK)) {
    $privacyCheck = (Resolve-Path $env:DUFOLIUM_PRIVACY_CHECK).Path
} elseif ($Public) {
    throw "-Public needs `$env:DUFOLIUM_PRIVACY_CHECK set to the privacy check script"
} else {
    Write-Host "Privacy check: skipped (DUFOLIUM_PRIVACY_CHECK not set)"
}
if ($privacyCheck) {
    & $privacyCheck -Authors -Public:$Public -RepoRoot (Split-Path -Parent $PSScriptRoot)
    if ($LASTEXITCODE -ne 0) {
        throw "Privacy check refused this checkout (see the lines above)"
    }
}

# The password of a generic credential in the Windows Credential Manager, or $null when there is
# none (or it is empty). Read with CredReadW; the blob is UTF-16 as cmdkey stores it. Nothing is
# printed or logged.
function Read-ReleaseKeyCredential([string]$Target) {
    if (-not ("DufoliumCredRead" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class DufoliumCredRead {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct CREDENTIAL {
        public int Flags; public int Type; public string TargetName; public string Comment;
        public long LastWritten; public int CredentialBlobSize; public IntPtr CredentialBlob;
        public int Persist; public int AttributeCount; public IntPtr Attributes;
        public string TargetAlias; public string UserName;
    }
    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool CredReadW(string target, int type, int flags, out IntPtr credential);
    [DllImport("advapi32.dll")]
    private static extern void CredFree(IntPtr buffer);
    public static string Read(string target) {
        IntPtr pointer;
        if (!CredReadW(target, 1 /* CRED_TYPE_GENERIC */, 0, out pointer)) {
            return null;
        }
        try {
            CREDENTIAL credential = (CREDENTIAL)Marshal.PtrToStructure(pointer, typeof(CREDENTIAL));
            if (credential.CredentialBlobSize <= 0 || credential.CredentialBlob == IntPtr.Zero) {
                return null;
            }
            return Marshal.PtrToStringUni(credential.CredentialBlob, credential.CredentialBlobSize / 2);
        } finally {
            CredFree(pointer);
        }
    }
}
"@
    }
    $value = [DufoliumCredRead]::Read($Target)
    if ([string]::IsNullOrEmpty($value)) {
        return $null
    }
    return $value
}

if ($Public) {
    # Opt-in log uploads: Gradle takes each value from a Gradle property (user or project
    # gradle.properties) first, then the environment; empty builds the app with the feature hidden,
    # so a public build refuses. Only presence is checked; the values are never printed.
    $gradleUserHome = $env:GRADLE_USER_HOME
    if ([string]::IsNullOrWhiteSpace($gradleUserHome)) {
        $gradleUserHome = Join-Path $env:USERPROFILE ".gradle"
    }
    $propertyFiles = @(
        (Join-Path $gradleUserHome "gradle.properties"),
        (Join-Path (Split-Path -Parent $PSScriptRoot) "src\android\gradle.properties")
    )
    foreach ($name in @("DUFOLIUM_LOG_UPLOAD_URL", "DUFOLIUM_LOG_UPLOAD_KEY")) {
        $found = -not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))
        foreach ($file in $propertyFiles) {
            if ($found) { break }
            if (Test-Path $file) {
                $pattern = "^\s*" + [regex]::Escape($name) + "\s*[=:]\s*\S"
                if (Select-String -Path $file -Pattern $pattern -Quiet) {
                    $found = $true
                }
            }
        }
        if (-not $found) {
            throw "-Public needs $name (Gradle property in gradle.properties, or environment variable): the log upload is hidden without it"
        }
    }
    if ([string]::IsNullOrWhiteSpace($env:DUFOLIUM_RELEASE_KEYSTORE) -or -not (Test-Path $env:DUFOLIUM_RELEASE_KEYSTORE)) {
        throw "-Public needs `$env:DUFOLIUM_RELEASE_KEYSTORE set to the release keystore file"
    }
    if ([string]::IsNullOrWhiteSpace($env:DUFOLIUM_RELEASE_KEY_ALIAS)) {
        throw "-Public needs `$env:DUFOLIUM_RELEASE_KEY_ALIAS set to the release key alias"
    }
    if ((Split-Path -Leaf $env:DUFOLIUM_RELEASE_KEYSTORE) -eq "debug.keystore" -or $env:DUFOLIUM_RELEASE_KEY_ALIAS -eq "androiddebugkey") {
        throw "-Public refuses the debug key: point DUFOLIUM_RELEASE_KEYSTORE and DUFOLIUM_RELEASE_KEY_ALIAS at the release key"
    }
    $releasePass = Read-ReleaseKeyCredential "dufolium-release-key"
    if ($null -ne $releasePass) {
        Write-Host "Release keystore password: from Windows Credential Manager (dufolium-release-key)"
    } else {
        $securePass = Read-Host -AsSecureString "Release keystore password (not in Windows Credential Manager)"
        if ($securePass.Length -eq 0) {
            throw "-Public needs the release keystore password"
        }
        $releasePass = [System.Net.NetworkCredential]::new("", $securePass).Password
        $securePass.Dispose()
    }
    $env:ANDROID_KEYSTORE_FILE = (Resolve-Path $env:DUFOLIUM_RELEASE_KEYSTORE).Path
    $env:ANDROID_KEYSTORE_PASS = $releasePass
    $releasePass = $null
    $env:ANDROID_KEY_ALIAS = $env:DUFOLIUM_RELEASE_KEY_ALIAS
} else {
    $env:ANDROID_KEYSTORE_FILE = Join-Path $env:USERPROFILE ".android\debug.keystore"
    $env:ANDROID_KEYSTORE_PASS = "android"
    $env:ANDROID_KEY_ALIAS = "androiddebugkey"
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$androidDir = Join-Path $repoRoot "src\android"
$apkPath = "src\android\app\build\outputs\apk\mainline\release\app-mainline-release.apk"
# Every build starts with one fixed language setting, so the compile cache keeps what is already
# compiled. LC_ALL stays unset.
$env:LANG = "en_US.UTF-8"
$androidArgs = "-DUSE_CCACHE=OFF"
if (-not [string]::IsNullOrWhiteSpace($env:DUFOLIUM_CCACHE)) {
    if (-not (Test-Path $env:DUFOLIUM_CCACHE) -or $env:DUFOLIUM_CCACHE -match "\s") {
        throw "DUFOLIUM_CCACHE must be the path of an existing ccache, without spaces"
    }
    $androidArgs = "-DUSE_CCACHE=ON -DCCACHE_PATH=" + ($env:DUFOLIUM_CCACHE -replace "\\", "/")
    Write-Host "Compile cache: $env:DUFOLIUM_CCACHE"
}
if ($Pgo -eq "") {
    # The default release build: ThinLTO, and the pinned profile when there is one.
    if (-not $NoThinLto) {
        $ThinLto = $true
    }
    $pinned = $PgoProfile
    if ([string]::IsNullOrWhiteSpace($pinned)) {
        $pinned = $env:DUFOLIUM_PGO_PROFILE
    }
    if ([string]::IsNullOrWhiteSpace($pinned)) {
        $pinned = Join-Path (Split-Path -Parent $repoRoot) "pgo\dufolium-current.profdata"
    }
    if (Test-Path $pinned) {
        $Pgo = "use"
        $PgoProfile = $pinned
        if ([string]::IsNullOrWhiteSpace($PgoScope)) {
            $PgoScope = $DefaultPgoScope
        }
    } else {
        $noProfileWarning = "WARNING: NO PGO PROFILE at $pinned. This release build is ThinLTO only, WITHOUT the profile (slower than a profiled release). Pin a profile there, or pass -PgoProfile, to get the PGO build."
        Write-Host ""
        Write-Host ("!" * 100) -ForegroundColor Red
        Write-Host $noProfileWarning -ForegroundColor Red
        Write-Host ("!" * 100) -ForegroundColor Red
        Write-Host ""
    }
}
if ($Pgo -eq "use" -and (Test-Path $PgoProfile)) {
    $md5 = (Get-FileHash -Algorithm MD5 $PgoProfile).Hash.ToLower()
    Write-Host "PGO profile: $((Resolve-Path $PgoProfile).Path) md5 $md5 scope '$PgoScope'"
    # The app logs "PGO profile <id>" once at start; a build without a profile logs "PGO profile none".
    $androidArgs += " -DDUFOLIUM_PGO_PROFILE_ID=" + $md5.Substring(0, 8)
}
if ($ThinLto) {
    $androidArgs += " -DDUFOLIUM_THIN_LTO=ON"
}
if (-not [string]::IsNullOrWhiteSpace($SymbolOrder)) {
    if (-not (Test-Path $SymbolOrder)) {
        throw "-SymbolOrder needs an existing order file"
    }
    $androidArgs += " -DDUFOLIUM_SYMBOL_ORDER=" + ((Resolve-Path $SymbolOrder).Path -replace "\\", "/")
}
if ($Pgo -eq "generate") {
    $androidArgs += " -DDUFOLIUM_PGO=generate"
} elseif ($Pgo -eq "use") {
    if (-not (Test-Path $PgoProfile)) {
        throw "-Pgo use needs -PgoProfile, an existing .profdata file"
    }
    $androidArgs += " -DDUFOLIUM_PGO=use -DDUFOLIUM_PGO_PROFILE=" + ((Resolve-Path $PgoProfile).Path -replace "\\", "/")
    if (-not [string]::IsNullOrWhiteSpace($PgoScope)) {
        $androidArgs += " -DDUFOLIUM_PGO_SCOPE=$PgoScope"
    }
    if (-not [string]::IsNullOrWhiteSpace($PgoCorePlain)) {
        $androidArgs += " -DDUFOLIUM_PGO_CORE_PLAIN=$PgoCorePlain"
    }
}

$publicArg = "-PDUFOLIUM_PUBLIC=0"
if ($Public) {
    $publicArg = "-PDUFOLIUM_PUBLIC=1"
}
# Application id: io.github.dufolium unless $env:DUFOLIUM_APP_ID sets another one (test builds
# set it so they update an installed test app and keep its saves). -Public always builds
# io.github.dufolium.
$appId = "io.github.dufolium"
if (-not [string]::IsNullOrWhiteSpace($env:DUFOLIUM_APP_ID)) {
    if ($env:DUFOLIUM_APP_ID -notmatch '^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$') {
        throw "DUFOLIUM_APP_ID must be an Android application id (lower-case dotted segments)"
    }
    $appId = $env:DUFOLIUM_APP_ID
}
if ($Public) {
    $appId = "io.github.dufolium"
}
Write-Host "Application id: $appId"

Push-Location $androidDir
try {
    & ".\gradlew.bat" `
        "assembleMainlineRelease" `
        "--offline" `
        "--no-daemon" `
        "--console=plain" `
        "-Dorg.gradle.jvmargs=-Xms512m -Xmx4g -XX:MaxMetaspaceSize=1g -Dfile.encoding=UTF-8" `
        "-PdufoliumApplicationId=$appId" `
        "-PdufoliumAppName=Dufolium" `
        "$publicArg" `
        "-PDUFOLIUM_ANDROID_ARGS=$androidArgs" | Tee-Object -Variable buildOutput
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
    if ($Public) {
        $env:ANDROID_KEYSTORE_PASS = $null
    }
}

if ($Pgo -eq "use") {
    # clang: one out-of-date line per file ("of N functions, M have mismatched data"), one
    # unprofiled line per file with no profile data. Counted from the build output above.
    $mismatched = 0
    $outOfDateFiles = 0
    $unprofiledFiles = 0
    foreach ($line in $buildOutput) {
        $text = "$line"
        if ($text -match "have mismatched data") {
            $outOfDateFiles++
            if ($text -match "of (\d+) functions?, (\d+) ha") {
                $mismatched += [int]$Matches[2]
            }
        }
        if ($text -match "no profile data available for file") {
            $unprofiledFiles++
        }
    }
    Write-Host "PGO profile check: $mismatched functions with mismatched (out-of-date) data in $outOfDateFiles files; $unprofiledFiles files with no profile data (unprofiled)"
}
if ($noProfileWarning) {
    Write-Host ("!" * 100) -ForegroundColor Red
    Write-Host $noProfileWarning -ForegroundColor Red
    Write-Host ("!" * 100) -ForegroundColor Red
}

if ($exitCode -eq 0 -and $privacyCheck) {
    # Privacy, after the build: no home-folder path, numbered noreply address or private word in
    # any file of the APK (.so, .dex, resources, assets). -Public refuses; test builds warn.
    & $privacyCheck -Apk (Join-Path $repoRoot $apkPath) -Public:$Public -RepoRoot $repoRoot
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Privacy check refused the APK: do not publish it" -ForegroundColor Red
        exit 1
    }
}

if ($exitCode -eq 0 -and $Public) {
    # Checksums for the release page: the APK's SHA-256 (sha256sum format) and the signing
    # certificate's SHA-256, so testers can check the download and that the key never changed.
    # The release asset is Dufolium-<tag>.apk (the name README's checksum table lists), copied
    # next to the build output; both checksum files are written for that copy.
    $builtApk = Join-Path $repoRoot $apkPath
    $releaseVersion = ((& git -C $repoRoot describe --always --long) -replace "(-0)?-[^-]+$", "")
    $apkFull = Join-Path (Split-Path -Parent $builtApk) "Dufolium-$releaseVersion.apk"
    Copy-Item -Force $builtApk $apkFull
    $apkHash = (Get-FileHash -Algorithm SHA256 $apkFull).Hash.ToLower()
    $apkName = Split-Path -Leaf $apkFull
    Set-Content -NoNewline -Encoding ascii -Path "$apkFull.sha256" -Value "$apkHash  $apkName`n"
    Write-Host "APK SHA-256: $apkHash"
    $buildTools = Get-ChildItem (Join-Path $env:ANDROID_HOME "build-tools") -Directory | Sort-Object Name | Select-Object -Last 1
    $apksigner = Join-Path $buildTools.FullName "apksigner.bat"
    $certLines = & $apksigner verify --print-certs $apkFull | Select-String "certificate SHA-256 digest"
    if (-not $certLines) {
        Write-Host "apksigner did not verify the APK" -ForegroundColor Red
        exit 1
    }
    Write-Host "Signing $certLines"
    Set-Content -Encoding ascii -Path "$apkFull.cert-sha256.txt" -Value "$certLines"
}

if ($exitCode -eq 0) {
    Write-Output $apkPath
}

exit $exitCode
