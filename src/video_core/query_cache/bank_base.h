// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <utility>

#include "common/assert.h"
#include "common/common_types.h"

namespace VideoCommon {

/// DUFOLIUM_TEST_QUERY_BANK_FENCE=1 (a test): a bank whose queries were dropped with no report is
/// reused only once the GPU finished the last submission that used it; until then the pool makes
/// a new bank (up to BankPool::FenceBankCap). Off: reused at once, as before.
[[nodiscard]] inline bool QueryBankFence() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_QUERY_BANK_FENCE");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

class BankBase {
protected:
    const size_t base_bank_size{};
    size_t bank_size{};
    // Queries take their slots' references where they are recorded (the GPU thread) and drop them
    // where their results land (the fencing thread): one counter each, on its own cache line, so
    // neither thread pulls the line from the other at every report.
    // The same count as one counter, for every setting.
    alignas(64) std::atomic<size_t> added{};
    alignas(64) std::atomic<size_t> dropped{};
    /// Keeps a derived bank's members off dropped's line.
    std::array<char, 64 - sizeof(std::atomic<size_t>)> dropped_padding{};
    size_t current_slot{};

public:
    explicit BankBase(size_t bank_size_) : base_bank_size{bank_size_}, bank_size(bank_size_) {}

    virtual ~BankBase() = default;

    virtual std::pair<bool, size_t> Reserve() {
        if (IsClosed()) {
            return {false, bank_size};
        }
        const size_t result = current_slot++;
        return {true, result};
    }

    virtual void Reset() {
        current_slot = 0;
        added = 0;
        dropped = 0;
        bank_size = base_bank_size;
    }

    size_t Size() const {
        return bank_size;
    }

    void AddReference(size_t how_many = 1) {
        added.fetch_add(how_many, std::memory_order_relaxed);
    }

    void CloseReference(size_t how_many = 1) {
        dropped.fetch_add(how_many, std::memory_order_relaxed);
    }

    /// The references taken and not dropped yet. Called where references are taken, so every
    /// reference dropped was taken before: more dropped than taken is a double free.
    size_t References() const {
        const size_t dropped_now = dropped.load(std::memory_order_acquire);
        const size_t added_now = added.load(std::memory_order_acquire);
        ASSERT(dropped_now <= added_now);
        return added_now - dropped_now;
    }

    void Close() {
        bank_size = current_slot;
    }

    bool IsClosed() const {
        return current_slot >= bank_size;
    }

    bool IsDead() const {
        return IsClosed() && References() == 0;
    }

    /// True while the GPU may still run commands that use this bank.
    virtual bool GpuBusy() const {
        return false;
    }
};

template <typename BankType>
class BankPool {
private:
    std::deque<BankType> bank_pool;
    std::deque<size_t> bank_indices;
    u64 early_reuses{}; ///< Dead banks reused while the GPU could still be using them.
    u64 fenced_new{};   ///< New banks made instead (DUFOLIUM_TEST_QUERY_BANK_FENCE).
    u64 cap_reuses{};   ///< Of early_reuses: with the switch on, at FenceBankCap banks.

public:
    static constexpr size_t FenceBankCap = 64;

    BankPool() = default;
    ~BankPool() = default;

    // Reserve a bank from the pool and return its index
    template <typename Func>
    size_t ReserveBank(Func&& builder) {
        bool reuse = !bank_indices.empty() && bank_pool[bank_indices.front()].IsDead();
        if (reuse && bank_pool[bank_indices.front()].GpuBusy()) {
            if (QueryBankFence() && bank_pool.size() < FenceBankCap) {
                ++fenced_new;
                reuse = false;
            } else {
                ++early_reuses;
                cap_reuses += QueryBankFence() ? 1 : 0;
            }
        }
        if (reuse) {
            size_t new_index = bank_indices.front();
            bank_indices.pop_front();
            bank_pool[new_index].Reset();
            bank_indices.push_back(new_index);
            return new_index;
        }
        size_t new_index = bank_pool.size();
        builder(bank_pool, new_index);
        bank_indices.push_back(new_index);
        return new_index;
    }

    // Get a reference to a bank using its index
    BankType& GetBank(size_t index) {
        return bank_pool[index];
    }

    // Get the total number of banks in the pool
    size_t BankCount() const {
        return bank_pool.size();
    }

    u64 EarlyReuses() const {
        return early_reuses;
    }
    u64 FencedNew() const {
        return fenced_new;
    }
    u64 CapReuses() const {
        return cap_reuses;
    }
};

} // namespace VideoCommon
