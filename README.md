<!--
SPDX-FileCopyrightText: 2026 Dufolium contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

<p align="center">
  <img src="src/android/app/src/main/res/drawable/ic_dufolium.png" width="350" alt="Dufolium">
</p>

# Dufolium

> [!WARNING]
> Dufolium is an experimental build developed and tested so far on one device: an AYN Odin 3 (Snapdragon 8 Elite, Adreno 830, 16 GB RAM, Android 15) with the Turnip v27.0.0-R3 driver ("V40") by StevenMXZ.
>
> Expect some bugs, possible crashes, graphics glitches, and low frame rates in heavier games. Like any other emulator, expect stutters on your first run when shaders build --the more you play the smoother your next sessions will be!
>
> Report as many issues as you can with logs attached to help improve Dufolium!


## Download

Releases are published at https://github.com/Vincitikus/Dufolium/releases.

Dufolium requires Android 13 or newer on 64-bit ARM (`arm64-v8a`).

Games, keys, and firmware are not included or provided and neither are guides. Do not ask. You must use your own legally obtained files from your own Nintendo Switch 2.

## GPU driver

On Adreno GPUs, the recommended driver is Turnip v27.0.0-R3, from https://github.com/StevenMXZ/Adreno-Tools-Drivers/releases. It is the driver all Dufolium benchmarks have used and they will give you the best performance. 

On other GPUs (non-Snapdragon chips), Dufolium uses your device's own driver so issues and lower performance are expected on those.

## Testing and reporting problems

Read [TESTING.md](TESTING.md) before you start testing.
Use the issue forms under [Issues](https://github.com/Vincitikus/Dufolium/issues/new/choose) when something goes wrong. The more reports the better!
Attach the report file from Settings -> Share debug logs (`dufolium-report.txt`) so I can see your device details and logs.
You can also let Dufolium send its emulator log by itself after you play: the app asks once, and the switch is Settings -> App Settings -> Send logs automatically (off unless you turn it on).
A sent log holds the app version, device model, GPU driver and what the emulator did, and can include the titles and file names of the games you play; it holds no keys, firmware, saves or game files.
Sent logs are tied only to a random id made for your install and are kept for 90 days.
Never ask for, post, upload, or link keys, firmware, or game files.

## Permissions

- All files access is requested for subfolder scanning when you launch a loose game folder or add a custom path in settings.
- After initial set up you will be asked if you would like to opt-in to the automatic logging upload feature. This will allow logs to be uploaded to our server for 90 days to improve the Dufolium experience on devices running the same hardware as you.
- Microphone: used only by games that need microphone input. The Microphone switch (Settings -> Audio) is off by default, and Android asks for the permission only when you turn it on or launch a game that uses it.

## License

Dufolium is licensed under the GNU General Public License, version 3 or later (`LICENSE.txt`). Individual files keep the licenses that `LICENSES/` and `.reuse/dep5` list for them.

This project builds upon the open-source work of the yuzu community and of the projects that came after it:
- Lichii
- Eglantine
- Yuzu
- Eden
- Sudachi
as well as everyone who continues to or has contributed to any of them. 

Dufolium is not affiliated with Nintendo.

## Checksum

Download Dufolium only from the [Releases](https://github.com/Vincitikus/Dufolium/releases) page and check that the APK's SHA-256 matches the one below.

| File | SHA-256 |
| --- | --- |
| `Dufolium-v0.1.0.apk` | `0d7b03132bb56a93a1bc5aa8e74e14a2002fa60187ccbe4bb1bcabd82d344a15` |
| Signing certificate | `699c09ccd0317c2d6c47f870a9ed8192a4897c5bb931b61a51df65b0d47cdc10` |
