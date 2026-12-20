// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <common/android/android_common.h>
#include <common/logging.h>
#include <jni.h>

extern "C" {

void Java_io_github_dufolium_utils_Log_debug(JNIEnv* env, jobject obj, jstring jmessage) {
    LOG_DEBUG(Frontend, "{}", Common::Android::GetJString(env, jmessage));
}

void Java_io_github_dufolium_utils_Log_warning(JNIEnv* env, jobject obj, jstring jmessage) {
    LOG_WARNING(Frontend, "{}", Common::Android::GetJString(env, jmessage));
}

void Java_io_github_dufolium_utils_Log_info(JNIEnv* env, jobject obj, jstring jmessage) {
    LOG_INFO(Frontend, "{}", Common::Android::GetJString(env, jmessage));
}

void Java_io_github_dufolium_utils_Log_error(JNIEnv* env, jobject obj, jstring jmessage) {
    LOG_ERROR(Frontend, "{}", Common::Android::GetJString(env, jmessage));
}

void Java_io_github_dufolium_utils_Log_critical(JNIEnv* env, jobject obj, jstring jmessage) {
    LOG_CRITICAL(Frontend, "{}", Common::Android::GetJString(env, jmessage));
}

void Java_io_github_dufolium_utils_Log_logUploadInputs(JNIEnv* env, jobject obj, jboolean has_url,
                                                       jboolean has_key) {
    LOG_INFO(Frontend,
             "Log upload: address built in: {} (DUFOLIUM_LOG_UPLOAD_URL), key built in: {} "
             "(DUFOLIUM_LOG_UPLOAD_KEY); both are read when the app is built",
             has_url != JNI_FALSE, has_key != JNI_FALSE);
}

} // extern "C"
