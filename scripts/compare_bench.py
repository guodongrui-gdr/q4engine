#!/usr/bin/env python3
"""Compare measured q4_bench JSON reports offline. See docs/BENCH_REGRESSION.md."""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

SHAPES = {
    "cold_prefill": ("name", "prompt_tokens", "recompute_tokens"),
    "incremental_prefill": ("name", "base_tokens", "append_tokens", "matched_tokens",
                            "recompute_tokens", "prefix_match_kind"),
    "decode_sweep": ("batch_size", "decode_steps"),
    "entries": ("batch_size", "decode_steps", "label"),
    "ar_decode_sweep": ("batch_size", "decode_steps"),
    "dflash_sweep": ("batch_size", "decode_steps", "sampling"),
}
SECTIONS = {
    "cold": ("cold_prefill",),
    "incremental": ("incremental_prefill",),
    "decode": ("decode_sweep",),
    "all": ("cold_prefill", "incremental_prefill", "decode_sweep"),
    "mtp-real": ("entries",),  # dflash-real emits mode=mtp-real too
    "muse": ("ar_decode_sweep", "dflash_sweep", "cold_prefill", "incremental_prefill"),
}
CONFIG = (
    "mode", "requested_mode", "model", "model_id", "kv_model_revision", "prompt_len", "prompt_preset",
    "mtp_depth", "dflash_model", "dflash_block_size", "kv_cache_dtype", "page_tokens",
    "max_kv_pages", "usable_kv_pages", "scratch_bytes", "inc_cases_configured",
    "decode_steps", "seed", "temperature", "top_p", "top_k",
    "mixed_temperature", "repeat", "warmup_steps", "warmup_waves_per_plan_per_phase",
    "timed_waves_per_plan_per_phase", "prompts", "skipped_prefill_cases",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive_int(value):
    return type(value) is int and value > 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def finite_float(text):
    value = float(text)
    require(math.isfinite(value), "non-finite JSON number")
    return value


def unique_fields(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate JSON field")
    return fields


def hashes(row, batch, field="output_ids_fnv1a64"):
    values = row[field]
    # The FNV offset basis is the digest of a lane that emitted no tokens.
    require(isinstance(values, list) and len(values) == batch and
            all(re.fullmatch("[0-9a-f]{16}", h) and h != "cbf29ce484222325" for h in values),
            f"missing, empty or invalid {field} digest")
    return tuple(values)


def normalize_skipped_incremental(report):
    raw = report.get("skipped_incremental_prefill")
    if raw is None:
        return []
    require(isinstance(raw, list), "invalid skipped_incremental_prefill")
    normalized = []
    seen = set()
    for item in raw:
        require(isinstance(item, dict), "invalid skipped_incremental_prefill entry")
        name = item["name"]
        base_tokens = item["base_tokens"]
        append_tokens = item["append_tokens"]
        required_pages = item["required_pages"]
        usable_pages = item["usable_pages"]
        reason = item["reason"]
        require(isinstance(name, str) and bool(name), "invalid skipped case name")
        require(positive_int(base_tokens) and positive_int(append_tokens),
                "invalid skipped case token lengths")
        require(type(required_pages) is int and required_pages >= 0,
                "invalid skipped case required_pages")
        require(type(usable_pages) is int and usable_pages >= 0,
                "invalid skipped case usable_pages")
        require(isinstance(reason, str) and bool(reason), "invalid skipped case reason")
        key = (name, base_tokens, append_tokens)
        require(key not in seen, f"duplicate skipped_incremental_prefill entry {name!r}")
        seen.add(key)
        normalized.append(dict(
            name=name,
            base_tokens=base_tokens,
            append_tokens=append_tokens,
            required_pages=required_pages,
            usable_pages=usable_pages,
            reason=reason,
        ))
    normalized.sort(key=lambda e: (e["name"], e["base_tokens"], e["append_tokens"]))
    return normalized


def measure(report, section, row):
    """Return the measured metrics and the per-lane greedy output signature."""
    require(row["simulated"] is False, "simulated sample")
    if section in ("cold_prefill", "incremental_prefill"):
        metrics = {key: row[key] for key in ("tokens_per_sec", "ttft_ms")}
        if section == "incremental_prefill":
            if "warm_ms" in row:
                require(number(row["warm_ms"]) and row["warm_ms"] >= 0, "invalid warm_ms")
            if "output_ids_fnv1a64" in row and report.get("temperature", 0) == 0:
                digest = row["output_ids_fnv1a64"]
                if isinstance(digest, str):
                    require(re.fullmatch("[0-9a-f]{16}", digest) and digest != "cbf29ce484222325",
                            "missing, empty or invalid output_ids_fnv1a64 digest")
                    return metrics, (digest,)
                return metrics, hashes(row, 1)
        return metrics, ()

    batch = row["batch_size"]
    steps = row["decode_steps"]
    require(report.get("decode_steps", steps) == steps, "inconsistent decode_steps")

    def token_count(field):
        count = row[field]
        require(positive_int(count) and batch <= count <= batch * steps, f"invalid {field}")
        return count

    if section in ("decode_sweep", "ar_decode_sweep"):
        metrics = {key: row[key] for key in ("tokens_per_sec", "ttft_ms")}
        count = token_count("total_decode_tokens")
        if count > batch:
            metrics["tpot_ms"] = row["tpot_ms"]
            if section == "decode_sweep":
                metrics["decode_tok_s"] = row["decode_tok_s"]
        return metrics, (count, hashes(row, batch))

    require(row["passed"] is True and row["total_seqs"] == batch, "failed or incomplete sample")
    if section == "dflash_sweep":
        count = token_count("dflash_tokens")
        greedy = row["sampling"] == "greedy"
        require(greedy or row["sampling"] == "stoch", "unknown Muse sampling")
        require(not greedy or row["exact_match_seqs"] == batch, "Muse greedy mismatch")
        outputs = hashes(row, batch)
        return {"dflash_tok_s": row["dflash_tok_s"]}, (count, outputs) if greedy else ()

    # MTP/DFlash compares two modes. Stochastic lanes need not match standard token-by-token generation.
    metrics = {"tok_s_mtp0": row["tok_s_mtp0"], "tok_s_mtp3": row["tok_s_mtp3"]}
    for phase, field in (("ar", "total_tokens_mtp0"), ("spec", "total_tokens_mtp3")):
        count = token_count(field)
        timing = row[phase]
        require(timing["decode_output_tokens"] == count - batch, f"inconsistent {phase} token count")
        metrics[f"{phase}.mean_ttft_ms"] = timing["mean_ttft_ms"]
        if count > batch:
            metrics[f"{phase}.decode_tok_s_per_request"] = timing["decode_tok_s_per_request"]
    ar, spec = hashes(row["ar"], batch), hashes(row["spec"], batch)
    if report["temperature"] == 0:
        require(row["exact_match"] is True and row["exact_match_seqs"] == batch and ar == spec
                and row["total_tokens_mtp0"] == row["total_tokens_mtp3"],
                "greedy AR/spec mismatch")
        return metrics, (row["total_tokens_mtp0"], ar)
    if report.get("mixed_temperature"):
        require(row["greedy_exact_match_seqs"] == row["greedy_total_seqs"] == (batch + 1) // 2
                and ar[::2] == spec[::2], "mixed-temperature greedy mismatch")
        return metrics, ar[::2]
    return metrics, ()


def extract(report):
    mode = report["mode"]
    require(mode in SECTIONS, f"unsupported q4_bench mode {mode!r}")
    require(report["dry_run"] is False, "dry_run is not a measurement")
    if mode != "muse":
        require(type(report["mtp_depth"]) is int and report["mtp_depth"] >= 0, "invalid mtp_depth")
    if mode in ("muse", "mtp-real"):
        require(report["passed"] is True, "benchmark failed")
        require(positive_int(report["decode_steps"]), "invalid decode_steps")
        require(number(report["temperature"]) and report["temperature"] >= 0, "invalid temperature")
        require(number(report["top_p"]) and 0 < report["top_p"] <= 1 and
                type(report["top_k"]) is int and report["top_k"] >= -1, "invalid sampling")
        require(type(report["dflash_model"]) is str and positive_int(report["dflash_block_size"]),
                "invalid DFlash configuration")
    if mode == "mtp-real":
        require(report["allow_tie_mismatch"] is False, "relaxed greedy checks")
        require(type(report.get("mixed_temperature", False)) is bool and
                (not report.get("mixed_temperature") or report["temperature"] > 0),
                "invalid mixed-temperature configuration")
        if report["temperature"] == 0:
            require(report["all_exact_match"] is True, "greedy parity failed")
        require(isinstance(report["prompts"], list) and report["prompts"] and
                all(isinstance(p, dict) and isinstance(p.get("name"), str) and p["name"] and
                    positive_int(p.get("prompt_tokens")) for p in report["prompts"]),
                "missing prompt metadata")
        if report.get("requested_mode") == "dflash-real":
            require(bool(report["dflash_model"]), "missing DFlash model")
    if mode == "muse":
        require(report["all_greedy_exact"] is True, "Muse greedy parity failed")
    if "warmup_steps" in report:
        require(type(report["warmup_steps"]) is int and report["warmup_steps"] >= 0,
                "invalid warmup_steps")
    if "kv_model_revision" in report:
        require(isinstance(report["kv_model_revision"], str) and report["kv_model_revision"],
                "invalid kv_model_revision")

    config = {key: report[key] for key in CONFIG if key in report}
    skipped_inc = normalize_skipped_incremental(report)
    if skipped_inc:
        config["skipped_incremental_prefill"] = skipped_inc
    skipped_inc_keys = {(e["name"], e["base_tokens"], e["append_tokens"]) for e in skipped_inc}
    config["profile_stages"] = "stage_profiles" in report
    budget = report.get("vram_budget", {})
    for key in ("max_kv_pages", "max_resident_states", "scratch_arena_bytes"):
        if key in budget:
            config["budget." + key] = budget[key]

    repeat = report.get("repeat", 1)
    require(positive_int(repeat) and report.get("timed_waves_per_plan_per_phase", repeat) == repeat,
            "invalid repeat count")
    samples = defaultdict(dict)
    muse_ar = {}
    muse_spec = set()
    for section in SECTIONS[mode]:
        rows = report[section]
        require(isinstance(rows, list) and (rows or mode == "muse" and section != "ar_decode_sweep"),
                f"missing samples in {section}")
        for row in rows:
            shape = {"section": section}
            for field in SHAPES[section]:
                value = row[field]
                if field in ("name", "prefix_match_kind", "sampling", "label"):
                    valid = isinstance(value, str) and value
                else:
                    valid = positive_int(value) or (field == "matched_tokens" and type(value) is int and value == 0)
                require(valid, f"invalid {field} in {section}")
                shape[field] = value
            key = tuple(shape.items())
            if section == "incremental_prefill":
                require((row["name"], row["base_tokens"], row["append_tokens"]) not in skipped_inc_keys,
                        f"case {row['name']!r} in both incremental_prefill and skipped_incremental_prefill")
            index = row["repeat_index"] if "repeat" in report else 0
            require(type(index) is int and 0 <= index < repeat and index not in samples[key],
                    f"duplicate or invalid repeat_index in {shape}")
            metrics, signature = measure(report, section, row)
            if section == "ar_decode_sweep":
                muse_ar[row["batch_size"]] = signature
                if "prompt_ids_fnv1a64" in row:
                    config.setdefault("prompt_ids_fnv1a64", {})[str(row["batch_size"])] = hashes(
                        row, row["batch_size"], "prompt_ids_fnv1a64")
            if section == "dflash_sweep":
                muse_spec.add((row["batch_size"], row["sampling"]))
                if signature:
                    require(muse_ar.get(row["batch_size"]) == signature, "Muse greedy AR/spec mismatch")
            for name, value in metrics.items():
                require(number(value) and value > 0, f"invalid {name} in {shape}")
            samples[key][index] = (metrics, signature)
    for key, group in samples.items():
        require(len(group) == repeat, f"missing repetitions in {dict(key)}")
    if mode == "muse":
        if "prompt_ids_fnv1a64" in config:
            require(len(config["prompt_ids_fnv1a64"]) == len(muse_ar), "missing Muse prompt digest")
        # run_muse_bench schedules speculative verification for B <= 8 only.
        samplers = ["greedy", "stoch"] if report["temperature"] > 0 else ["greedy"]
        expected = {(b, sampler) for b in muse_ar if report["dflash_model"] and b <= 8
                    for sampler in samplers}
        require(muse_spec == expected, "missing or unexpected Muse speculative samples")
    return config, samples


def load(path):
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    require(files, f"no JSON reports in {path}")
    config = None
    results = {}
    for filename in files:
        try:
            report = json.loads(filename.read_text(encoding="utf-8"), object_pairs_hook=unique_fields,
                                parse_float=finite_float, parse_constant=finite_float)
            current, samples = extract(report)
            if config is None:
                config = current
                results = {key: [] for key in samples}
            require(current == config and results.keys() == samples.keys(),
                    "repeated reports have different configurations or cases")
            for key, group in samples.items():
                results[key].extend(group.values())
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
    return config, results


def compare(args):
    baseline, before = load(args.baseline)
    candidate, after = load(args.candidate)
    if baseline != candidate:
        fields = [k for k in sorted(baseline.keys() | candidate.keys())
                  if k not in baseline or k not in candidate or baseline[k] != candidate[k]]
        raise ValueError("configuration mismatch: " + ", ".join(fields))
    for label, a, b in (("candidate", before, after), ("baseline", after, before)):
        for key in a.keys() - b.keys():
            raise ValueError(f"missing case in {label}: {dict(key)}")

    rows = []
    regressions = 0
    for key, left in before.items():
        right = after[key]
        shape = dict(key)
        require(len(left) == len(right) and len(left) >= args.min_samples,
                f"unequal or insufficient sample counts for {shape}")
        reference, outputs = left[0]
        for metrics, signature in left + right:
            require(metrics.keys() == reference.keys(), f"metric coverage changed for {shape}")
            require(outputs == signature, f"greedy output mismatch for {shape}")
        changes = {}
        for name in reference:
            old = median(m[name] for m, _ in left)
            new = median(m[name] for m, _ in right)
            pct = (new - old) * 100 / old
            require(math.isfinite(pct), f"invalid delta for {name}")
            if name.endswith("_ms"):
                loss, tolerance = pct, args.latency_rise_pct
            else:
                loss, tolerance = -pct, args.throughput_drop_pct
            regressed = loss > tolerance and not math.isclose(loss, tolerance, abs_tol=1e-10)
            changes[name] = dict(baseline=old, candidate=new, change_pct=pct, regressed=regressed)
            regressions += int(regressed)
        rows.append(dict(case=shape, samples=len(left), metrics=changes))
    return dict(status="regression" if regressions else "pass", configuration=baseline,
                throughput_drop_pct=args.throughput_drop_pct, latency_rise_pct=args.latency_rise_pct,
                regressions=regressions, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="one report or directory of repeated reports")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument("--throughput-drop-pct", type=float, default=0)
    parser.add_argument("--latency-rise-pct", type=float, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        require(args.min_samples > 0 and all(0 <= v < 100 for v in
                (args.throughput_drop_pct, args.latency_rise_pct)), "invalid comparison thresholds")
        result = compare(args)
        if args.json:
            print(json.dumps(result, allow_nan=False))
        else:
            print(result["status"], result["configuration"]["mode"])
            for row in result["rows"]:
                print(row["case"], f'n={row["samples"]}')
                for name, change in row["metrics"].items():
                    flag = " REGRESSION" if change["regressed"] else ""
                    print(f'  {name} {change["baseline"]:.3f} -> {change["candidate"]:.3f}'
                          f' ({change["change_pct"]:+.2f}%){flag}')
        return int(result["regressions"] > 0)
    except (OSError, ValueError, OverflowError) as exc:
        if args.json:
            print(json.dumps(dict(status="invalid", error=str(exc))))
        else:
            print(f"invalid: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
