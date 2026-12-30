#include "engine/apps/bench_common.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <string>

int main(int argc, char** argv) {
    using namespace q4::engine;
    cli_common::install_signal_handlers();
    cli_common::register_builtin_backends();

    const bool pre_json = cli_common::argv_requests_json(argc, argv);
    bench::BenchOptions opts;
    std::string err;
    if (!bench::parse_bench_args(argc, argv, opts, err)) {
        bench::emit_bench_error(
            pre_json || opts.json, "invalid_argument", err, 2, /*show_usage=*/true);
        return 2;
    }
    if (opts.help) {
        bench::print_usage(std::cout);
        return 0;
    }
    if (opts.version) {
        if (opts.json) {
            std::cout << "{\"tool\":\"q4_bench\",\"version\":\"" << bench::kBenchVersion
                      << "\",\"cuda_linked\":"
#ifdef Q4_ENGINE_LINK_CUDA
                      << "true"
#else
                      << "false"
#endif
                      << ",\"max_mtp_depth\":" << kMaxMtpDepth << "}\n"
                      << std::flush;
        } else {
            std::cout << "q4_bench " << bench::kBenchVersion << " (cuda_linked="
#ifdef Q4_ENGINE_LINK_CUDA
                      << "yes"
#else
                      << "no"
#endif
                      << ", max_mtp_depth=" << kMaxMtpDepth << ")\n"
                      << std::flush;
        }
        return 0;
    }

    auto check_signal = [&]() -> int {
        const int sig = cli_common::received_signal();
        if (sig != 0) {
            bench::emit_bench_error(
                opts.json,
                "cancelled",
                "interrupted by signal " + std::to_string(sig),
                128 + sig);
            return 128 + sig;
        }
        return 0;
    };

    if (const int rc = check_signal(); rc != 0) {
        return rc;
    }

    auto run_mode_dispatch = [&](auto&& runner) -> int {
        std::string report;
        bool passed = true;
        if (!runner(opts, report, passed, err)) {
            if (const int rc = check_signal(); rc != 0) return rc;
            bench::emit_bench_error(opts.json, "bench_error", err, 1);
            return 1;
        }
        if (const int rc = check_signal(); rc != 0) return rc;
        std::cout << report << std::flush;
        return passed ? 0 : 1;
    };

    if (opts.mode == bench::BenchMode::Muse) {
        return run_mode_dispatch(bench::run_muse_mode);
    }
    if (opts.mode == bench::BenchMode::Hy41) {
        return run_mode_dispatch(bench::run_hy41_mode);
    }
    if (opts.mode == bench::BenchMode::GptOss) {
        return run_mode_dispatch(bench::run_gptoss_mode);
    }
    if (opts.mode == bench::BenchMode::MtpReal) {
        return run_mode_dispatch(bench::run_mtp_real_mode);
    }
    if (opts.mode == bench::BenchMode::HybridSpec) {
        return run_mode_dispatch(bench::run_hybrid_spec_mode);
    }
    if (opts.mode == bench::BenchMode::MultiConcurrencySoak) {
        return run_mode_dispatch(bench::run_multi_concurrency_soak_mode);
    }
    if (opts.mode == bench::BenchMode::MixedTemp) {
        return run_mode_dispatch(bench::run_mixed_temp_mode);
    }

    if (!opts.dry_run) {
        size_t max_batch = 1;
        for (size_t b : opts.batches) {
            if (b > max_batch) max_batch = b;
        }
        const size_t min_resident_states =
            max_batch <= std::numeric_limits<size_t>::max() - 2
                ? max_batch + 2
                : std::numeric_limits<size_t>::max();
        BackendConfig bcfg{};
        bench::apply_common_backend_config(bcfg, opts);
        bcfg.dry_run = false;
        bcfg.mtp_depth = opts.mtp_depth;
        bcfg.dflash_model_dir = opts.dflash_model_dir;
        bcfg.dflash_block_size = opts.dflash_block_size;
        bcfg.max_kv_pages = opts.max_kv_pages;
        bcfg.max_kv_pages_explicit = opts.max_kv_pages_explicit;
        bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
        bcfg.scratch_arena_bytes = opts.scratch_bytes;
        bcfg.max_batch_size = std::max<size_t>(32, max_batch);

        auto backend = create_engine_backend(bcfg, &err);
        if (!backend) {
            bench::emit_bench_error(opts.json, "backend_init_error", err, 1);
            return 1;
        }
        bench::BenchReport rep;
        try {
            rep = bench::run_live_bench(*backend, bcfg, opts);
        } catch (const std::exception& e) {
            if (const int rc = check_signal(); rc != 0) return rc;
            bench::emit_bench_error(opts.json, "bench_error", e.what(), 1);
            return 1;
        }
        if (const int rc = check_signal(); rc != 0) return rc;
        if (opts.json) {
            std::cout << bench::format_report_json(rep, opts) << std::flush;
        } else {
            std::cout << bench::format_report_text(rep) << std::flush;
        }
        return 0;
    }

    const bench::BenchReport rep = bench::run_dry_run_bench(opts);
    if (const int rc = check_signal(); rc != 0) return rc;
    if (opts.json) {
        std::cout << bench::format_report_json(rep, opts) << std::flush;
    } else {
        std::cout << bench::format_report_text(rep) << std::flush;
    }
    return 0;
}
