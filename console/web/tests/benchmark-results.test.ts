import { describe, expect, it } from 'vitest';
import type { BenchJob } from '../src/benchmark';
import {
  benchmarkChange,
  buildSweepGroup,
  canCompareRuns,
  defaultSweepAxis,
  sameSweepFamily,
} from '../src/benchmarkResults';

const baseline: BenchJob = {
  id: 'previous',
  model_id: 'Qwen4',
  architecture: 'qwen4_moe',
  kv_cache_dtype: 'nvfp4',
  mode: 'decode',
  batch_size: 4,
  prompt_len: 4096,
  decode_steps: 32,
  draft_id: null,
  started_at_ms: 1000,
  ended_at_ms: 1500,
  status: 'completed',
  error: null,
  version: '1.0',
  binary_sha256: 'a'.repeat(64),
  gpu: 'RTX PRO 6000',
  driver: '580',
  metrics: { decode_tps: 100 },
};
const current: BenchJob = {
  ...baseline,
  id: 'latest',
  started_at_ms: 2000,
  ended_at_ms: 2420,
  version: '1.1',
  binary_sha256: 'b'.repeat(64),
  metrics: { decode_tps: 125 },
};

describe('benchmark history', () => {
  it('compares distinct builds when the workload and hardware match', () => {
    expect(canCompareRuns(current, baseline)).toBe(true);
    expect(canCompareRuns(current, current)).toBe(false);
    expect(canCompareRuns({ ...current, mtp_depth: null }, { ...baseline, mtp_depth: undefined })).toBe(true);
  });

  it('rejects an unfinished or unsuccessful job on either side', () => {
    for (const status of ['waiting', 'running', 'cancelling', 'failed', 'cancelled'] as const) {
      expect(canCompareRuns({ ...current, status }, baseline)).toBe(false);
      expect(canCompareRuns(current, { ...baseline, status })).toBe(false);
    }
  });

  it('rejects changes to any workload or hardware setting', () => {
    for (const change of [
      { model_id: 'other' },
      { architecture: 'muse_glimmer' },
      { kv_cache_dtype: 'bf16' },
      { mode: 'cold' },
      { batch_size: 8 },
      { prompt_len: 32768 },
      { decode_steps: 64 },
      { draft_id: 'draft' },
      { mtp_depth: 4 },
      { dflash_block_size: 16 },
      { gpu: 'other' },
      { driver: '581' },
    ] as const) {
      expect(canCompareRuns({ ...current, ...change }, baseline), JSON.stringify(change)).toBe(false);
    }
  });
});

describe('benchmark sweep grouping', () => {
  const mk = (id: string, overrides: Partial<BenchJob>): BenchJob => ({
    ...baseline,
    id,
    metrics: {
      decode_tps: 200,
      per_request_tps: 50,
      ttft_p95_ms: 42,
      tpot_p95_ms: 19,
      peak_vram_bytes: 32 * 2 ** 30,
    },
    ...overrides,
  });

  it('groups completed runs by batch size and keeps the newest run per point', () => {
    const history: BenchJob[] = [
      mk('b1-old', { batch_size: 1, started_at_ms: 1000, metrics: { decode_tps: 80, per_request_tps: 80 } }),
      mk('b1-new', { batch_size: 1, started_at_ms: 2000, metrics: { decode_tps: 90, per_request_tps: 90 } }),
      mk('b4', { batch_size: 4, started_at_ms: 3000, metrics: { decode_tps: 310, per_request_tps: 77.5 } }),
      mk('b16', { batch_size: 16, started_at_ms: 4000, metrics: { decode_tps: 900, per_request_tps: 56.2 } }),
      mk('b8-failed', { batch_size: 8, started_at_ms: 5000, status: 'failed', metrics: {} }),
      mk('b4-bf16', { batch_size: 4, kv_cache_dtype: 'bf16', started_at_ms: 6000 }),
      mk('b4-other-ctx', { batch_size: 4, prompt_len: 32768, started_at_ms: 7000 }),
    ];

    expect(sameSweepFamily(history[1], history[5])).toBe(false);
    expect(defaultSweepAxis(history, history[2])).toBe('batch_size');

    const group = buildSweepGroup(history, history[2], 'batch_size');
    expect(group.axis).toBe('batch_size');
    expect(group.fixedKey).toBe('prompt_len');
    expect(group.fixedValue).toBe(4096);
    expect(group.fixedChoices).toEqual([4096, 32768]);
    expect(group.points.map((p) => [p.axisValue, p.job.id, p.runCount])).toEqual([
      [1, 'b1-new', 2],
      [4, 'b4', 1],
      [16, 'b16', 1],
    ]);
    expect(group.availableMetrics).toEqual(['decode_tps', 'per_request_tps']);
  });

  it('groups runs by prompt_len and forces cold Prefill onto prompt_len axis', () => {
    const coldRuns: BenchJob[] = [
      mk('c-128', {
        mode: 'cold',
        batch_size: 1,
        prompt_len: 128,
        metrics: { prefill_tps: 10000, ttft_ms: 12.8 },
      }),
      mk('c-4096', {
        mode: 'cold',
        batch_size: 1,
        prompt_len: 4096,
        metrics: { prefill_tps: 18000, ttft_ms: 227.5 },
      }),
    ];

    expect(defaultSweepAxis(coldRuns, coldRuns[0])).toBe('prompt_len');
    const group = buildSweepGroup(coldRuns, coldRuns[0], 'batch_size');
    expect(group.axis).toBe('prompt_len');
    expect(group.points.map((p) => p.axisValue)).toEqual([128, 4096]);
    expect(group.availableMetrics).toEqual(['prefill_tps', 'ttft_ms']);
  });
});

describe('benchmark deltas', () => {
  it('reports signed percent changes and distinguishes improvements from regressions', () => {
    for (const metric of ['ttft_ms', 'tpot_ms', 'peak_vram_bytes']) {
      expect(benchmarkChange(metric, 75, 100)).toEqual({ value: -25, unit: '%', direction: 'better' });
      expect(benchmarkChange(metric, 125, 100)).toEqual({ value: 25, unit: '%', direction: 'worse' });
    }
    expect(benchmarkChange('decode_tps', 25, 20)).toEqual({ value: 25, unit: '%', direction: 'better' });
    expect(benchmarkChange('prefill_tps', 0, 50)).toEqual({ value: -100, unit: '%', direction: 'worse' });
    expect(benchmarkChange('decode_tps', 20, 20)).toEqual({ value: 0, unit: '%', direction: 'same' });
  });

  it('compares draft acceptance in percentage points even with a zero baseline', () => {
    expect(benchmarkChange('accept_rate', 0.75, 0.5)).toEqual({ value: 25, unit: 'pp', direction: 'better' });
    expect(benchmarkChange('accept_rate', 0.25, 0)).toEqual({ value: 25, unit: 'pp', direction: 'better' });
    expect(benchmarkChange('accept_rate', 0, 0.5)).toEqual({ value: -50, unit: 'pp', direction: 'worse' });
  });

  it('leaves missing, invalid and undefined relative changes blank', () => {
    for (const value of [undefined, NaN, Infinity, -Infinity, -1]) {
      expect(benchmarkChange('decode_tps', value, 100)).toBeNull();
      expect(benchmarkChange('decode_tps', 100, value)).toBeNull();
    }
    expect(benchmarkChange('decode_tps', 100, 0)).toBeNull();
    expect(benchmarkChange('ttft_ms', 0, 0)).toBeNull();
  });
});
