#pragma once

#include "engine/core/app_backend.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <utility>

namespace q4::engine::detail {

// The model worker owns generation. Only the caller may touch HTTP state,
// including the cancellation probe and the token callback.
struct GenerationDelivery {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<GenerationToken> token_queue;
    bool has_callback = false;
    bool awaiting_delivery = false;
    size_t delivered = 0;
    bool finished = false;
    bool cancelled = false;
    std::exception_ptr error;
    GenerationSummary summary{};
    // Written by the worker until it sets awaiting_delivery under mu.
    size_t emitted = 0;

    // Wake the worker after the last token is acknowledged, or immediately on
    // cancellation. Never invoke user code or take the backend lock under mu.
    template<class WakeWorker>
    GenerationSummary wait(const std::function<bool()>& is_cancelled,
                           const IEngineBackend::TokenCallback& on_token,
                           WakeWorker wake_worker) {
        using Clock = std::chrono::steady_clock;
        constexpr auto interval = std::chrono::milliseconds(10);
        auto next_probe = Clock::now() + interval;
        size_t accepted = 0;
        std::string accepted_text;
        bool stopped = false;
        std::exception_ptr callback_error;
        std::deque<GenerationToken> tokens;
        for (;;) {
            bool done;
            {
                std::unique_lock lock(mu);
                const auto ready = [&] { return !token_queue.empty() || finished; };
                if (is_cancelled && !stopped) {
                    // A long prefill or a queued request may not emit anything.
                    cv.wait_until(lock, next_probe, ready);
                } else {
                    cv.wait(lock, ready);
                }
                tokens.swap(token_queue);
                done = finished;
            }

            if (!stopped && (!done || !tokens.empty())) {
                try {
                    if (is_cancelled && (tokens.empty() || Clock::now() >= next_probe)) {
                        stopped = is_cancelled();
                        next_probe = Clock::now() + interval;
                    }
                    for (const auto& token : tokens) {
                        if (stopped) break;
                        const bool more = !on_token || on_token(token);
                        accepted_text += token.text;
                        ++accepted; // false stops delivery after this token
                        if (!more) stopped = true;
                    }
                } catch (...) {
                    callback_error = std::current_exception();
                    stopped = true;
                }
                if (stopped || !tokens.empty()) {
                    bool wake;
                    {
                        std::lock_guard lock(mu);
                        delivered = accepted;
                        if (stopped) cancelled = true;
                        wake = !finished &&
                               (stopped || (awaiting_delivery && delivered == emitted));
                    }
                    if (wake) wake_worker();
                }
            }
            tokens.clear();
            if (!done) continue;

            // Wait for worker cleanup before returning or rethrowing. A whole
            // speculative block can be available when the caller stops early.
            if (callback_error) std::rethrow_exception(callback_error);
            if (error) std::rethrow_exception(error);
            GenerationSummary out = summary;
            if (stopped) {
                if (out.output_ids.size() > accepted) {
                    out.output_ids.resize(accepted);
                    if (!out.text.empty()) {
                        out.text = std::move(accepted_text);
                    }
                }
                out.completion_tokens = out.output_ids.size();
                out.finish_reason = "cancelled";
            }
            return out;
        }
    }
};

} // namespace q4::engine::detail
