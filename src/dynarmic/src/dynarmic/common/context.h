// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <signal.h>
#include <ucontext.h>
#include <sys/syscall.h>

#define CTX_DECLARE(raw_context) ucontext_t* ucontext = reinterpret_cast<ucontext_t*>(raw_context);  \
        [[maybe_unused]] auto& mctx = ucontext->uc_mcontext; \
        [[maybe_unused]] const auto fpctx = GetFloatingPointState(mctx);

// Some OSes define generic helper macros for all architectures

#define CTX_PC (mctx.pc)
#define CTX_SP (mctx.sp)
#define CTX_LR (mctx.regs[30])
#define CTX_PSTATE (mctx.pstate)
#define CTX_X(i) (mctx.regs[i])
#define CTX_Q(i) (fpctx->vregs[i])
#define CTX_FPSR (fpctx->fpsr)
#define CTX_FPCR (fpctx->fpcr)

inline fpsimd_context* GetFloatingPointState(mcontext_t& host_ctx) {
    _aarch64_ctx* header = reinterpret_cast<_aarch64_ctx*>(&host_ctx.__reserved);
    while (header->magic != FPSIMD_MAGIC)
        header = reinterpret_cast<_aarch64_ctx*>(reinterpret_cast<char*>(header) + header->size);
    return reinterpret_cast<fpsimd_context*>(header);
}
