import { describe, expect, it } from 'vitest';
import { href, initialFilter, mergeSamples, parseFilter, rangeOf, visibleRange } from '../src/history';
import { chartPoints, gauge, rate } from '../src/components/Chart';
import { draftKind, pageStats, usesResidentStates } from '../src/components/Performance';
import { currentHistory, displayedTrace, finalTrace, matchesTrace } from '../src/components/TraceTable';
import { dash, num, ratio } from '../src/format';
import type { Sample, Trace } from '../src/types';

function point(ts: number, options: Partial<Sample> = {}): Sample {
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
    },
    ...options,
  };
}

function trace(phase: Trace['phase'], overrides: Partial<Trace> = {}): Trace {
  return {
    phase,
    request_id: 1,
    run_id: 'one',
    model_id: 'Qwen4',
    started_at_ms: 250_000,
    ended_at_ms: null,
    seq: null,
    stream: true,
    http_status: null,
    finish_reason: null,
    elapsed_ms: null,
    tokenize_ms: null,
    queue_wait_ms: null,
    prefill_wait_ms: null,
    prefill_ms: null,
    ttft_ms: null,
    decode_ms: null,
    tpot_ms: null,
    decode_tok_s: null,
    prompt_tokens: null,
    prefill_tokens: null,
    completion_tokens: null,
    prefix_matched_tokens: null,
    prefill_recompute_tokens: null,
    drafted_tokens: null,
    accepted_tokens: null,
    accept_rate: null,
    verify_steps: null,
    ...overrides,
  };
}

describe('request tracking', () => {
  it('uses the same inclusive start-time bounds for rolling and custom intervals', () => {
    const rolling = { ...initialFilter, period: 5 as const, run_id: 'one', model_id: 'Qwen4' };
    const range = rangeOf(rolling, 550_000);
    const custom = { ...rolling, period: 'custom' as const, range };
    const active = trace('decode');
    for (const filter of [rolling, custom]) {
      expect(matchesTrace(active, filter, range)).toBe(true);
      expect(matchesTrace({ ...active, started_at_ms: 550_000 }, filter, range)).toBe(true);
      expect(matchesTrace({ ...active, started_at_ms: 550_001 }, filter, range)).toBe(false);
      expect(matchesTrace({ ...active, run_id: 'two' }, filter, range)).toBe(false);
      expect(matchesTrace({ ...active, model_id: 'Muse' }, filter, range)).toBe(false);
    }
    expect(matchesTrace(active, rolling, rangeOf(rolling, 550_001))).toBe(false);
    expect(matchesTrace(active, custom, rangeOf(custom, 550_001))).toBe(true);
  });

  it('reconciles a cached unknown status with a resumed or finished request only in its own run', () => {
    const lost = trace('unknown');
    const otherRun = trace('unknown', { run_id: 'two' });
    const resumed = trace('decode', { completion_tokens: 3 });
    const finished = trace('completed', { completion_tokens: 12 });
    expect(currentHistory([lost, otherRun], [resumed], [])).toEqual([otherRun]);
    expect(currentHistory([lost, otherRun], [], [finished])).toEqual([otherRun]);
    expect(currentHistory([finished], [resumed], [])).toEqual([finished]);
    expect(currentHistory([lost], [], [])).toEqual([lost]);
  });

  it('keeps the drawer following provisional outcomes until a final record arrives', () => {
    const first = trace('prefill');
    const lost = trace('unknown');
    const resumed = trace('decode');
    const finished = trace('cancelled');
    expect(finalTrace(undefined)).toBe(false);
    expect(finalTrace(lost)).toBe(false);
    expect(finalTrace(resumed)).toBe(false);
    expect(finalTrace(finished)).toBe(true);
    expect(displayedTrace(first, undefined, undefined, lost)).toBe(lost);
    expect(displayedTrace(first, resumed, undefined, lost)).toBe(resumed);
    expect(displayedTrace(lost, resumed)).toBe(resumed);
    expect(displayedTrace(lost, resumed, finished, lost)).toBe(finished);
    expect(displayedTrace(first, resumed, undefined, finished)).toBe(finished);
    expect(displayedTrace(finished, resumed, undefined, lost)).toBe(finished);
  });
});

describe('history filters', () => {
  it('passes selected intervals and run ids to request history without Prometheus', () => {
    const f = { ...initialFilter, run_id: 'first', model_id: 'A + B', source: 'prometheus' as const };
    const range = { start_ms: 50_000, end_ms: 125_000 };
    expect(parseFilter(href('requests', f, range))).toEqual({
      ...f,
      source: 'sqlite',
      range,
      period: 'custom',
    });
    expect(parseFilter(href('monitor', f))).toEqual(f);
    expect(rangeOf(initialFilter, 900_000)).toEqual({ start_ms: 0, end_ms: 900_000 });
    expect(parseFilter('#/monitor?period=custom&start_ms=3&end_ms=2')).toEqual(initialFilter);
  });

  it('merges live and persisted samples once, respecting time, model and run filters', () => {
    const persistent = [point(1), point(2), point(3)];
    const current = point(3, { metrics: { q4engine_requests_total: 12 } });
    const live = [point(6), point(5, { run_id: 'two' }), point(4, { model_id: 'other' }), current];
    expect(
      mergeSamples(
        persistent,
        live,
        { ...initialFilter, model_id: 'Qwen4', run_id: 'one' },
        { start_ms: 2, end_ms: 5 },
      ),
    ).toEqual([persistent[1], current]);
  });

  it('retains aggregate weights and removes expired peaks without mutating the cached bucket', () => {
    const stored = point(100, {
      peaks: { power_w: 99, utilization: 60 },
      peak_ts: { power_w: 20, utilization: 90 },
      totals: { seconds: 10, joules: 720 },
    });
    const live = point(100, { totals: { seconds: 2, joules: 48 } });
    const [merged] = mergeSamples([stored], [live], initialFilter, { start_ms: 90, end_ms: 150 });
    expect(merged.totals).toEqual(stored.totals);
    expect(merged.peaks).toEqual({ utilization: 60 });
    expect(merged.peak_ts).toEqual({ utilization: 90 });
    expect(merged.partial).toBe(true);
    expect(stored.peaks?.power_w).toBe(99);
    expect(stored.peak_ts?.power_w).toBe(20);
  });

  it('fits sparse data while preserving a trailing outage or an explicit selection', () => {
    const range = { start_ms: 0, end_ms: 900_000 };
    const points = [point(810_000), point(820_000)];
    const fitted = visibleRange(range, points, false);
    expect(fitted.start_ms).toBeGreaterThan(0);
    expect(fitted.start_ms).toBeLessThan(points[0].ts);
    expect(fitted.end_ms).toBe(range.end_ms);
    expect(visibleRange(range, points, true)).toEqual(range);
    expect(visibleRange(range, [], false)).toEqual(range);
  });
});

describe('monitoring metrics', () => {
  it('breaks cumulative metrics on outages, run boundaries and counter resets', () => {
    const samples = [0, 1, 10, 11, 12, 13, 14].map((t, i) =>
      point(t * 1000, {
        run_id: t < 11 ? 'one' : 'two',
        metrics: { q4engine_total: [10, 14, 15, 0, 6, 2, 5][i] },
      }),
    );
    const [series] = chartPoints(samples, [gauge('total', 'Total', 'accent', true)]);
    expect(series.map(([, value]) => value)).toEqual([null, 4, null, null, null, null, 6, null, 3]);
    expect(chartPoints(samples.slice(0, 3), [gauge('total', 'Total', 'accent')])[0]).toContainEqual([
      5500,
      null,
    ]);
  });

  it('keeps missing values distinct from a measured zero', () => {
    const sample = point(0);
    sample.rates.decode_tps = 0;
    const [tokens, latency] = chartPoints(
      [sample],
      [rate('decode_tps', 'Tokens', 'accent'), rate('ttft_ms', 'TTFT', 'blue')],
    );
    expect(tokens).toEqual([[0, 0]]);
    expect(latency).toEqual([[0, null]]);
    expect(num(ratio(0, 0))).toBe(dash);
    expect(ratio(0, 1)).toBe(0);
  });

  it('limits resident state metrics to Qwen samples including historical ones', () => {
    expect(usesResidentStates(point(0, { architecture: 'qwen4_moe' }))).toBe(true);
    expect(usesResidentStates(point(0, { architecture: 'muse_glimmer' }))).toBe(false);
    expect(usesResidentStates(point(0, { architecture: 'hy_v4_flash' }))).toBe(false);
    expect(usesResidentStates(point(0, { architecture: 'gpt_oss' }))).toBe(false);
    expect(usesResidentStates(point(0, { model_id: 'dry-run-qwen4' }))).toBe(true);
    expect(usesResidentStates(point(0, { model_id: 'dry-run-gptoss' }))).toBe(false);
  });

  it('counts reclaimable pages only inside used pages', () => {
    expect(
      pageStats(
        point(0, {
          metrics: {
            q4engine_kv_pages_total: 100,
            q4engine_kv_pages_used: 60,
            q4engine_kv_pages_reclaimable_idle: 23,
          },
        }),
      ),
    ).toEqual({ total: 100, used: 60, reclaimable: 23, busy: 37, free: 40 });
    expect(pageStats(point(0)).busy).toBeNull();
  });

  it('displays DFlash once even when its counters are mirrored to aggregate MTP', () => {
    const metrics = { q4engine_mtp_accepted_tokens_total: 1, q4engine_mtp_rejected_tokens_total: 4 };
    expect(draftKind(point(0, { metrics }))).toBe('MTP');
    const both = { ...metrics, q4engine_dflash_drafted_tokens_total: 5 };
    expect(draftKind(point(0, { metrics: both }))).toBe('DFlash2');
    expect(draftKind(point(0, { metrics: both, architecture: 'hy_v4_flash' }))).toBe('DFly2.1');
    expect(draftKind(point(0, { metrics: both, model_id: 'Hy4.1' }))).toBe('DFly2.1');
    expect(draftKind(point(0))).toBeNull();
  });
});
