import { describe, expect, it } from 'vitest';
import { diagnose } from '../src/diagnosis';
import type { Stats } from '../src/requestStats';

function latency(p95: number | null, count = p95 === null ? 0 : 20) {
  return { count, p95, avg: p95, p50: p95, p99: p95 };
}

function interval(start: number, values: Partial<Stats> = {}): Stats {
  return {
    start_ms: start,
    end_ms: start + 999,
    total: 20,
    completed: 20,
    cancelled: 0,
    rejected: 0,
    timeout: 0,
    failed: 0,
    lost: 0,
    ttft_ms: latency(null),
    tpot_ms: latency(null),
    decode_tok_s: latency(null),
    queue_wait_ms: latency(null),
    prefill_wait_ms: latency(null),
    prefill_ms: latency(null),
    queue_ratio: null,
    queue_count: 0,
    ...values,
  };
}

describe('request diagnosis', () => {
  it.each([
    ['ttft_ms', 'ttft'],
    ['tpot_ms', 'tpot'],
    ['queue_wait_ms', 'queue'],
    ['prefill_wait_ms', 'prefillWait'],
    ['prefill_ms', 'prefill'],
  ])('checks %s independently at both alert thresholds', (key, kind) => {
    const previous = interval(1000, { [key]: latency(5) });
    const current = interval(2000, { [key]: { ...latency(5), p95: 6, p99: 6 } });
    expect(diagnose({ current, previous })).toEqual({
      comparison: 'available',
      findings: [{ kind, previous: 5, current: 6, increase: expect.closeTo(0.2) }],
    });
  });

  it.each([
    [1, 1.9],
    [100, 119],
    [100, 0],
  ])('ignores a change from %d ms to %d ms that fails either threshold', (before, after) => {
    const previous = interval(1000, { ttft_ms: latency(before) });
    const current = interval(2000, { ttft_ms: latency(after) });
    expect(diagnose({ current, previous })).toEqual({ comparison: 'available', findings: [] });
  });

  it('skips missing, sparse and zero baselines and requires comparable windows', () => {
    const previous = interval(1000, { ttft_ms: latency(5) });
    const current = interval(2000, { ttft_ms: latency(10) });
    for (const pair of [
      { current, previous: interval(1000) },
      { current, previous: { ...previous, ttft_ms: latency(0) } },
      { current, previous: { ...previous, ttft_ms: latency(5, 19) } },
      { current: { ...current, ttft_ms: latency(null, 20) }, previous },
      { current: { ...current, ttft_ms: latency(10, 19) }, previous },
      { current: { ...current, end_ms: 1999 }, previous },
      { current: { ...current, end_ms: 2998 }, previous },
      { current: interval(2001, { ttft_ms: latency(10) }), previous },
    ]) {
      expect(diagnose(pair)).toEqual({ comparison: 'insufficient', findings: [] });
    }
  });

  it('keeps a valid comparison even when another stage has too few samples', () => {
    const previous = interval(1000, { ttft_ms: latency(5), tpot_ms: latency(2) });
    const current = interval(2000, { ttft_ms: latency(10), tpot_ms: latency(4, 19) });
    expect(diagnose({ current, previous })).toEqual({
      comparison: 'available',
      findings: [{ kind: 'ttft', previous: 5, current: 10, increase: 1 }],
    });
  });

  it('includes a 20% change even when subtracting decimal milliseconds loses precision', () => {
    const previous = interval(1000, { ttft_ms: latency(17) });
    const current = interval(2000, { ttft_ms: latency(20.4) });
    expect(diagnose({ current, previous })).toEqual({
      comparison: 'available',
      findings: [{ kind: 'ttft', previous: 17, current: 20.4, increase: expect.closeTo(0.2) }],
    });
  });

  it.each([{ lost: 1 }, { unknown: 2 }, { retention_limited: true }])(
    'suppresses comparisons when either interval has incomplete history %j',
    (gap) => {
      const previous = interval(1000, { ttft_ms: latency(5) });
      const current = interval(2000, { ttft_ms: latency(10) });
      const incomplete = { comparison: 'incomplete', findings: [] };
      expect(diagnose({ current, previous: { ...previous, ...gap } })).toEqual(incomplete);
      expect(diagnose({ previous, current: { ...current, ...gap } })).toEqual(incomplete);
    },
  );

  it('keeps observed failures despite a gap in the current interval', () => {
    const previous = interval(1000, { ttft_ms: latency(5) });
    const current = interval(2000, {
      ttft_ms: latency(10),
      lost: 1,
      total: 27,
      rejected: 3,
      failed: 2,
      timeout: 1,
      cancelled: 1,
    });
    const result = diagnose({ current, previous });
    expect(result.comparison).toBe('incomplete');
    expect(result.findings).toHaveLength(3);
    expect(result.findings).toEqual(
      expect.arrayContaining([
        { kind: 'rejected', count: 3, total: 27 },
        { kind: 'failed', count: 2, total: 27 },
        { kind: 'timeout', count: 1, total: 27 },
      ]),
    );
  });

  it('reports only current outcomes even when there are no comparable latencies', () => {
    const previous = interval(1000, { total: 23, failed: 3 });
    const current = interval(2000, { total: 21, rejected: 1 });
    expect(diagnose({ current, previous })).toEqual({
      comparison: 'insufficient',
      findings: [{ kind: 'rejected', count: 1, total: 21 }],
    });
  });
});
