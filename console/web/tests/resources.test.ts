import { describe, expect, it } from 'vitest';
import { initialFilter, parseFilter } from '../src/history';
import { peakRequestHref, peakValue, summarizeResources } from '../src/resources';
import type { GPU, Sample } from '../src/types';

function point(ts: number, decode_tps: number | null, options: Partial<Sample> = {}): Sample {
  return {
    ts,
    model_id: 'Qwen4',
    run_id: 'first',
    metrics: {},
    gpu: null,
    rates: {
      decode_tps,
      prefill_tps: null,
      ttft_ms: null,
      tpot_ms: null,
      watermark_deferrals: null,
      errors: null,
      rejected: null,
      mtp_accept_rate: null,
      dflash_accept_rate: null,
      prefix_hit_rate: null,
    },
    ...options,
  };
}

function gpu(power_w: number | null, utilization: number | null, used_bytes = 1024): GPU {
  return {
    name: 'GPU',
    power_w,
    utilization,
    used_bytes,
    total_bytes: 8192,
    temperature_c: null,
    clock_mhz: null,
  };
}

describe('sampled resource history', () => {
  it('uses retained KV and resident state peaks with live counters as a fallback', () => {
    const sample = point(60_000, null, {
      metrics: { q4engine_kv_pages_reclaimable_idle: 2, q4engine_resident_states_used: 3 },
      peaks: { kv_pages_reclaimable_idle: 40 },
    });
    expect(peakValue(sample, 'kv_pages_reclaimable_idle')).toBe(40);
    expect(peakValue(sample, 'resident_states_used')).toBe(3);
  });

  it('opens overlapping requests around the peak and pins the individual run when known', () => {
    const filter = { ...initialFilter, model_id: 'Qwen + Muse', run_id: 'current' };
    const link = peakRequestHref(filter, { ts: 25_000, value: 7, run_id: 'previous' });
    expect(link.startsWith('#/requests?')).toBe(true);
    expect(new URLSearchParams(link.split('?')[1]).get('time_mode')).toBe('overlap');
    expect(parseFilter(link)).toMatchObject({
      model_id: filter.model_id,
      run_id: 'previous',
      range: { start_ms: 10_000, end_ms: 40_000 },
    });
    const early = peakRequestHref(filter, { ts: 12_000, value: 5, run_id: null });
    expect(parseFilter(early)).toMatchObject({
      run_id: filter.run_id,
      range: { start_ms: 1, end_ms: 27_000 },
    });
  });

  it('retains the time and run of each peak across rolled up and live samples', () => {
    const result = summarizeResources([
      point(60_000, 5, {
        metrics: { q4engine_scheduler_waiting_requests: 1 },
        gpu: gpu(120, 5),
        peaks: { scheduler_waiting_requests: 12, used_bytes: 7168 },
        peak_ts: { scheduler_waiting_requests: 14_000, used_bytes: 27_000 },
        partial: true,
      }),
      point(62_000, null, {
        run_id: 'second',
        metrics: {
          q4engine_scheduler_waiting_requests: 6,
          q4engine_admission_waiting_requests: 3,
          q4engine_kv_pages_used: 80,
        },
        gpu: gpu(300, 96, 4096),
      }),
    ]);
    expect(result.partial).toBe(true);
    expect(result.peaks).toMatchObject({
      scheduler_waiting_requests: { value: 12, ts: 14_000, run_id: 'first' },
      used_bytes: { value: 7168, ts: 27_000, run_id: 'first' },
      admission_waiting_requests: { value: 3, ts: 62_000, run_id: 'second' },
      kv_pages_used: { value: 80, ts: 62_000, run_id: 'second' },
      utilization: { value: 96, ts: 62_000, run_id: 'second' },
      power_w: { value: 300, ts: 62_000, run_id: 'second' },
    });
  });

  it('weights each counter by its own coverage and counts only paired Decode and energy samples', () => {
    const result = summarizeResources([
      point(60_000, 50, {
        totals: {
          power_seconds: 10,
          joules: 1000,
          utilization_seconds: 20,
          utilization_sum: 800,
          powered_tokens: 300,
          decode_joules: 600,
        },
      }),
      point(120_000, 25, {
        gpu: gpu(500, 90),
        totals: {
          power_seconds: 30,
          joules: 6000,
          utilization_seconds: 5,
          utilization_sum: 450,
          powered_tokens: 700,
          decode_joules: 3400,
        },
      }),
    ]);
    expect(result.powerSeconds).toBe(40);
    expect(result.averagePower).toBe(175);
    expect(result.averageUtilization).toBe(50);
    expect(result.tokensPerJoule).toBe(0.25);
  });

  it('uses actual live interval lengths without charging for downtime or a change of run', () => {
    const result = summarizeResources([
      point(1000, null, { gpu: gpu(500, 100) }),
      point(3000, 20, {
        gpu: gpu(100, 40),
        totals: {
          power_seconds: 2,
          joules: 200,
          utilization_seconds: 2,
          utilization_sum: 80,
          powered_tokens: 40,
          decode_joules: 200,
        },
      }),
      point(6000, 80, {
        gpu: gpu(200, 90),
        totals: {
          power_seconds: 3,
          joules: 600,
          utilization_seconds: 3,
          utilization_sum: 270,
          powered_tokens: 240,
          decode_joules: 600,
        },
      }),
      point(66_000, null, { gpu: gpu(500, 100) }),
      point(68_000, 700, { run_id: 'other', gpu: gpu(600, 100) }),
    ]);
    expect(result.powerSeconds).toBe(5);
    expect(result.averagePower).toBe(160);
    expect(result.averageUtilization).toBe(70);
    expect(result.tokensPerJoule).toBeCloseTo(280 / 800);
  });

  it('never infers Decode efficiency for simulations with unrelated board readings', () => {
    const simulated = summarizeResources([
      point(1000, 1234, { gpu: gpu(100, 10) }),
      point(3000, 1234, {
        gpu: gpu(100, 10),
        totals: {
          power_seconds: 2,
          joules: 200,
          backend_decode_tokens_total: 2468,
        },
      }),
    ]);
    expect(simulated.averagePower).toBe(100);
    expect(simulated.tokensPerJoule).toBeNull();
  });

  it('distinguishes idle Decode from missing power measurements', () => {
    const idle = summarizeResources([
      point(1000, null),
      point(3000, 0, {
        gpu: gpu(80, 0),
        metrics: { q4engine_kv_pages_used: 0 },
        totals: {
          power_seconds: 2,
          joules: 160,
          utilization_seconds: 2,
          utilization_sum: 0,
          powered_tokens: 0,
          decode_joules: 160,
        },
      }),
      point(5000, 70, { gpu: gpu(null, 0) }),
      point(7000, 90, { gpu: gpu(0, 0) }),
    ]);
    expect(idle.peaks.kv_pages_used?.value).toBe(0);
    expect(idle.averagePower).toBe(80);
    expect(idle.averageUtilization).toBe(0);
    expect(idle.tokensPerJoule).toBe(0);
    const invalid = point(3000, 80, {
      gpu: gpu(300, 90),
      totals: {
        power_seconds: 0,
        joules: 10,
        utilization_seconds: 0,
        utilization_sum: 40,
        powered_tokens: 80,
        decode_joules: 0,
      },
    });
    for (const points of [[], [point(1000, null), point(3000, 80)], [point(1000, null), invalid]]) {
      expect(summarizeResources(points)).toMatchObject({
        averagePower: null,
        averageUtilization: null,
        tokensPerJoule: null,
      });
    }
  });

  it('tracks GPU temperature and graphics clock peaks with live GPU fallback', () => {
    const rolled = point(60_000, 50, {
      gpu: { ...gpu(240, 80), temperature_c: 64, clock_mhz: 1800 },
      peaks: { temperature_c: 78, clock_mhz: 2520 },
      peak_ts: { temperature_c: 45_000, clock_mhz: 52_000 },
    });
    const live = point(62_000, 60, {
      run_id: 'second',
      gpu: { ...gpu(280, 90), temperature_c: 81, clock_mhz: 2400 },
    });
    expect(peakValue(rolled, 'temperature_c')).toBe(78);
    expect(peakValue(rolled, 'clock_mhz')).toBe(2520);
    expect(peakValue(live, 'temperature_c')).toBe(81);
    expect(peakValue(live, 'clock_mhz')).toBe(2400);

    const summary = summarizeResources([rolled, live]);
    expect(summary.peaks.temperature_c).toEqual({ value: 81, ts: 62_000, run_id: 'second' });
    expect(summary.peaks.clock_mhz).toEqual({ value: 2520, ts: 52_000, run_id: 'first' });
  });
});
