import { describe, expect, it } from 'vitest';
import { initialFilter } from '../src/history';
import { extractEngineState, sameEngineState } from '../src/live';
import { historicalFilter, lastReading, minuteSamples, weightedMean } from '../src/performance';
import type { Rates, Sample, Snapshot } from '../src/types';

function point(ts: number, rates: Partial<Rates>, totals?: Sample['totals']): Sample {
  return {
    ts,
    model_id: 'Qwen4',
    run_id: 'one',
    metrics: {},
    gpu: null,
    rates: {
      prefill_tps: null,
      decode_tps: null,
      ttft_ms: null,
      tpot_ms: null,
      watermark_deferrals: null,
      errors: null,
      rejected: null,
      mtp_accept_rate: null,
      dflash_accept_rate: null,
      prefix_hit_rate: null,
      ...rates,
    },
    totals,
  };
}

describe('overview metrics', () => {
  it('weights throughput by time and each latency by its own observation count', () => {
    const samples = [
      point(
        1000,
        { decode_tps: 80, prefill_tps: 100, ttft_ms: 10, tpot_ms: 20 },
        { seconds: 1, ttft_seconds_count: 9, tpot_seconds_count: 1 },
      ),
      point(
        4000,
        { decode_tps: 0, prefill_tps: 300, ttft_ms: 30, tpot_ms: 0 },
        { seconds: 3, ttft_seconds_count: 1, tpot_seconds_count: 4 },
      ),
    ];
    expect(weightedMean(samples, 'decode_tps')).toBe(20);
    expect(weightedMean(samples, 'prefill_tps')).toBe(250);
    expect(weightedMean(samples, 'ttft_ms')).toBe(12);
    expect(weightedMean(samples, 'tpot_ms')).toBe(4);
  });

  it('does not count missing measurements or guess weights for old samples', () => {
    const invalid = [
      point(1000, { decode_tps: 90 }),
      point(2000, { decode_tps: 90 }, { seconds: 0 }),
      point(3000, { decode_tps: 90 }, { seconds: -1 }),
      point(4000, { decode_tps: 90 }, { seconds: Infinity }),
      point(5000, { decode_tps: NaN }, { seconds: 1 }),
      point(6000, { decode_tps: null }, { seconds: 10 }),
    ];
    expect(weightedMean(invalid, 'decode_tps')).toBeNull();
    expect(weightedMean([...invalid, point(7000, { decode_tps: 10 }, { seconds: 2 })], 'decode_tps')).toBe(
      10,
    );
    expect(weightedMean([point(1000, { ttft_ms: 20 }, { seconds: 2 })], 'ttft_ms')).toBeNull();
  });

  it('keeps the time of the last active throughput and accepts a measured zero latency', () => {
    const samples = [
      point(1000, { decode_tps: 50, prefill_tps: 400, ttft_ms: 120 }),
      point(2000, { decode_tps: 10, prefill_tps: 0, ttft_ms: 0 }),
      point(3000, { decode_tps: 0, ttft_ms: null }),
    ];
    expect(lastReading(samples, 'decode_tps')).toEqual({ value: 10, ts: 2000 });
    expect(lastReading(samples, 'prefill_tps')).toEqual({ value: 400, ts: 1000 });
    expect(lastReading(samples, 'ttft_ms')).toEqual({ value: 0, ts: 2000 });
    expect(lastReading(samples, 'tpot_ms')).toBeNull();
    expect(lastReading([point(1000, { decode_tps: 0 })], 'decode_tps')).toBeNull();
  });

  it('restricts one-minute readings to that window and excludes coarser buckets', () => {
    const samples = [
      point(10_000, {}),
      point(10_001, {}),
      point(30_000, {}, { seconds: 120 }),
      point(70_000, {}, { seconds: 60 }),
      point(70_001, {}),
    ];
    expect(minuteSamples(samples, 70_000)).toEqual([samples[1], samples[3]]);
  });

  it('keeps current-instance metrics out of filtered or remote history', () => {
    expect(historicalFilter(initialFilter)).toBe(false);
    expect(historicalFilter({ ...initialFilter, model_id: 'other' })).toBe(true);
    expect(historicalFilter({ ...initialFilter, run_id: 'older' })).toBe(true);
    expect(historicalFilter({ ...initialFilter, source: 'prometheus' })).toBe(true);
    expect(
      historicalFilter({ ...initialFilter, period: 'custom', range: { start_ms: 1000, end_ms: 2000 } }),
    ).toBe(true);
  });
});

describe('low-frequency engine state comparison', () => {
  const baseSnapshot: Snapshot = {
    ts: 1000,
    last_ok_ms: 1000,
    run_id: 'run-1',
    model_id: 'Qwen4',
    architecture: 'qwen4_moe',
    capabilities: {
      kv_cache_dtypes: ['fp8', 'bf16'],
      default_kv_cache_dtype: 'fp8',
      max_batch_size: 64,
      uses_resident_states: true,
      supports_mtp: true,
      supports_external_draft: true,
      supports_dflash_block_size: true,
      max_dflash_block_size: 16,
      reasoning_efforts: ['off', 'low', 'high', 'xhigh'],
    },
    metrics: { q4engine_scheduler_active_requests: 1 },
    rates: {
      prefill_tps: 100,
      decode_tps: 50,
      ttft_ms: 12,
      tpot_ms: 20,
      watermark_deferrals: 0,
      errors: 0,
      rejected: 0,
      cancelled: 0,
      mtp_accept_rate: null,
      dflash_accept_rate: null,
      prefix_hit_rate: null,
    },
    gpu: null,
    online: true,
    ready: true,
    dry_run: false,
    revision: 1,
    persistent: true,
    phase: 'idle',
    admin: true,
    api: true,
    tracking: true,
    prometheus: false,
    process: {
      managed: true,
      state: 'running',
      model_id: 'Qwen4',
      target_model_id: null,
      last_good_model_id: 'Qwen4',
      pid: 1234,
      dry_run: false,
      progress: null,
      elapsed_ms: 5000,
      error: null,
    },
    alerts: [],
    active: [],
    last_completed: [],
  };

  it('ignores high-frequency metric and elapsed_ms ticks', () => {
    const first = extractEngineState(baseSnapshot, true);
    const second = extractEngineState(
      {
        ...baseSnapshot,
        ts: 3000,
        last_ok_ms: 3000,
        metrics: { q4engine_scheduler_active_requests: 8 },
        rates: { ...baseSnapshot.rates, decode_tps: 120, cancelled: 2 },
        process: { ...baseSnapshot.process, elapsed_ms: 7000 },
      },
      true,
    );
    expect(sameEngineState(first, second)).toBe(true);
  });

  it('detects structural transitions including benchmarking phase and capabilities changes', () => {
    const base = extractEngineState(baseSnapshot, true);
    expect(sameEngineState(base, extractEngineState(baseSnapshot, false))).toBe(false);
    expect(
      sameEngineState(
        base,
        extractEngineState({ ...baseSnapshot, phase: 'benchmarking', ready: false }, true),
      ),
    ).toBe(false);
    expect(sameEngineState(base, extractEngineState({ ...baseSnapshot, alerts: ['stale'] }, true))).toBe(
      false,
    );
    expect(
      sameEngineState(
        base,
        extractEngineState(
          { ...baseSnapshot, process: { ...baseSnapshot.process, progress: 'loading' } },
          true,
        ),
      ),
    ).toBe(false);
    expect(
      sameEngineState(
        base,
        extractEngineState(
          {
            ...baseSnapshot,
            capabilities: { ...baseSnapshot.capabilities!, reasoning_efforts: ['low', 'high'] },
          },
          true,
        ),
      ),
    ).toBe(false);
  });
});
