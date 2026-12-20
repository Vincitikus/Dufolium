<!--
SPDX-FileCopyrightText: 2026 Dufolium contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Dufolium testing guide

This guide is for testers who have never filed a bug report before.

## 1) Where Dufolium has been tested

So far, Dufolium has been tested on one device: AYN Odin 3 (Snapdragon 8 Elite, Adreno 830 GPU, 16 GB RAM, Android 15).
The GPU driver used is Turnip v27.0.0-R3, from <https://github.com/StevenMXZ/Adreno-Tools-Drivers/releases>.
Older Turnip builds, such as purple-turnip T30 "toasted", make foliage flicker on Adreno 8xx GPUs.
Everything else is untested, so reports from other devices are the most useful.
Turnip drivers work only on Adreno GPUs, which Snapdragon chips have.

## 2) What you need

1. Android 13 or newer on a 64-bit ARM device.
2. A Snapdragon device with an Adreno GPU is recommended.
3. 16 GB of RAM is recommended. With less RAM, Android may close large games to free memory.
4. Your own Nintendo Switch 2 and your own games.

## 3) Keys, firmware, and games

Dufolium does not include keys, firmware, or games.
Dufolium will never provide them or tell you where to get them.
Dump them from your own Nintendo Switch 2 and games you own.

From Dufolium's setup/import screens:

- Keys file: `prod.keys` (label: `Install prod.keys`).
- Firmware: use a `.zip` archive with the firmware `.nca` files directly at the zip root (label:
  `Install firmware`).
- Game formats accepted by scan: `.nup`, `.xci`, `.nsp`, `.nsz`, `.xcz`, `.nca`, `.nro`, or a
  decrypted folder with an `exefs` folder inside.

Never post, upload, or link keys, firmware, or game files in issues or comments.
Never ask for them.
Posts that do this are removed, and that issue is closed and locked.
The logs and report file are safe to share because they do not contain keys, firmware, or game files.

## 4) Setting up, step by step

1. Install the APK from the Releases page.
   If Android asks, allow installs from your browser or file manager.
2. Follow first-run setup in this order (from the setup screen): `Keys`, `Firmware`, optional
   `Lossless scaling` (you can skip it), then `Games`.
3. If you skipped setup, open `Settings` -> `Manage Dufolium data` and tap `Install prod.keys`,
   then `Install firmware`.
4. Add your game folder:
   - Open `Settings` -> `Manage game folders`.
   - Tap `Add game folder`.
5. Optional, Adreno only: open `Settings` -> `GPU driver manager`.
   Download a driver zip, keep it zipped, then install and select it there.
   Testing in this guide used Turnip v27.0.0-R3 from the releases page linked in section 1.
   Your choice is saved when you leave the GPU driver manager screen.
6. For decrypted game folders, Android needs All files access (full storage access for this app),
   and Dufolium does not ask for it when you add a game folder, so turn it on first.
   In Android Settings, go to Apps -> Special app access -> All files access -> Dufolium, then
   allow it. Names can differ a little by phone, so searching Settings for "All files access" also
   finds it.
   With access on, a folder added with `Add game folder` lists decrypted folders like other games.
   To launch one folder directly, open the Games screen and tap the bottom-right `Folder` button,
   then tap `Launch ExeFS game folder`, and pick the game's folder.
   If access is still off, Dufolium shows "Grant all files access, then select the folder again"
   and opens Android's settings page.
7. The first minutes can stutter while Dufolium prepares graphics.
   Later runs are usually smoother.

## 5) When something goes wrong: sending a report

1. Note what you were doing right before the problem.
2. In Dufolium, open `Settings` and tap `Share debug logs`.
   Save `dufolium-report.txt` (for example, to Downloads). If the GitHub app is installed, you
   can pick it in the share list instead and attach the report to your issue directly.
   If the app closed by itself, reopen Dufolium and do this before launching a game again.
   Dufolium keeps only the last two sessions of logs.
3. On GitHub (free account), open <https://github.com/Vincitikus/Dufolium/issues/new/choose>.
   Pick `Problem report` for bugs, or `Game report` for compatibility/performance.
4. Fill every field.
   On a computer, drag `dufolium-report.txt` into the Report file box.
   On a phone, tap the attach-files line under the box and pick `dufolium-report.txt`.
5. Submit the issue and watch for follow-up questions.

Also:

- Report one problem per issue.
- Search existing issues first.
- Add screenshots or video if graphics look wrong.

## 6) Why we ask for all this

Different chipsets, GPU drivers, and Android versions can behave very differently.
The same game can fail on one device and run on another.
The report file shows device details (chipset, RAM, Android version, GPU driver) and recent app exits, including low-memory kills where Android closes Dufolium to free memory. After a native crash, it also includes Android's crash record of where Dufolium crashed.
Without that context, it is hard to tell whether a problem comes from the emulator, GPU driver, or device behavior.

## 7) What the report file contains

`dufolium-report.txt` contains these sections, in this order:

1. Device: Dufolium version, device model, chipset, GPU, GPU driver, Android version, RAM, memory mapping limit, and report time.
2. Recent exits: recent app exit reasons from Android (when available).
3. Last native crash: where Dufolium crashed (thread, signal, backtrace) and how many memory mappings were in use.
4. Current log and previous log.
5. GPU log and previous GPU log.

It never includes account names, serial numbers, phone numbers, location, or a list of other apps.
When logs are very large, each one is cut to its first and last part.
It's plain text, so you can open and read it before sending it.

## 8) Tips

Long sessions heat up the device.
When the device gets hot, performance can drop.
If performance got worse after playing for a while, include that in your report.
Play while plugged in.
