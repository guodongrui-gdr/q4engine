import { describe, expect, it } from 'vitest';
import { href, initialFilter, parseFilter } from '../src/history';
import { matchesTrace, parseRequestFilters, requestHref, timelineBreakdown } from '../src/requestFilters';
import type { Trace } from '../src/types';

describe('request links', () => {
  it('includes long-running requests by default when entering from a chart', () => {
    expect(parseRequestFilters(href('requests', initialFilter))).toEqual({
      mode: 'overlap',
      view: 'all',
      search: { request: '', min: '', phase: '' },
      sort: 'started_at_ms',
      order: 'desc',
    });
  });

  it('round-trips the selected time, run, request and ordering', () => {
    const scope = { ...initialFilter, run_id: 'run:8', model_id: 'A + B' };
    const range = { start_ms: 100, end_ms: 200 };
    const hash =
      href('requests', scope, range) +
      '&time_mode=end&view=completion&request_id=17&min_ms=2.5&phase=timeout&sort=ttft_ms&order=asc';
    const options = parseRequestFilters(hash);
    expect(options).toEqual({
      mode: 'end',
      view: 'completion',
      search: { request: '17', min: '2.5', phase: 'timeout' },
      sort: 'ttft_ms',
      order: 'asc',
    });
    for (const filter of [scope, { ...scope, period: 'custom' as const, range }]) {
      const link = requestHref(filter, options);
      expect(parseFilter(link)).toEqual(filter);
      expect(parseRequestFilters(link)).toEqual(options);
    }
  });

  it.each(['tpot_ms', 'queue_wait_ms', 'prefill_wait_ms', 'prefill_ms'])('keeps diagnosis sort %s', (key) => {
    const options = parseRequestFilters('#/requests?time_mode=end&sort=' + key);
    expect(options.sort).toBe(key);
    expect(parseRequestFilters(requestHref(initialFilter, options))).toEqual(options);
  });

  it('excludes ongoing and interrupted requests from end-time links', () => {
    for (const phase of ['decode', 'unknown']) {
      expect(parseRequestFilters('#/requests?time_mode=end&phase=' + phase).search.phase).toBe('');
    }
  });

  it('ignores unsupported modes, statuses and sort keys in a pasted link', () => {
    expect(parseRequestFilters('#/requests?time_mode=x&phase=x&sort=x&order=x&view=x')).toEqual(
      parseRequestFilters('#/requests'),
    );
  });
});

describe('request time ranges', () => {
  const filter = { ...initialFilter, run_id: 'run', model_id: 'model' };
  const range = { start_ms: 100, end_ms: 200 };
  const row: Trace = {
    run_id: 'run',
    model_id: 'model',
    phase: 'completed',
    request_id: 1,
    seq: 1,
    started_at_ms: 10,
    ended_at_ms: 100,
    elapsed_ms: 90,
    stream: true,
    http_status: 200,
    finish_reason: 'stop',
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
  };

  it('finds requests ending inside the selected latency interval, including each boundary', () => {
    expect(matchesTrace(row, filter, range, 'start')).toBe(false);
    for (const end of [99, 100, 200, 201]) {
      const request = { ...row, ended_at_ms: end, elapsed_ms: end - row.started_at_ms };
      expect(matchesTrace(request, filter, range, 'end')).toBe(end >= 100 && end <= 200);
      expect(matchesTrace(request, filter, range, 'overlap')).toBe(end >= 100);
    }
    expect(matchesTrace(row, { ...filter, run_id: 'other' }, range, 'end')).toBe(false);
    expect(matchesTrace(row, { ...filter, model_id: 'other' }, range, 'overlap')).toBe(false);
  });

  it('uses the sample time for active requests and the last observation for interrupted requests', () => {
    const active: Trace = { ...row, phase: 'decode', seq: null, ended_at_ms: null, finish_reason: null };
    expect(matchesTrace(active, filter, range, 'end')).toBe(false);
    expect(matchesTrace(active, filter, range, 'overlap', 99)).toBe(false);
    expect(matchesTrace(active, filter, range, 'overlap', 100)).toBe(true);
    expect(matchesTrace({ ...active, started_at_ms: 201 }, filter, range, 'overlap', 250)).toBe(false);
    const lost: Trace = { ...active, phase: 'unknown' };
    expect(matchesTrace(lost, filter, range, 'overlap', 250)).toBe(true);
    expect(matchesTrace({ ...lost, elapsed_ms: 89 }, filter, range, 'overlap', 250)).toBe(false);
    expect(matchesTrace(lost, filter, range, 'end')).toBe(false);
  });
});

describe('request timeline', () => {
  it('measures unclassified time against total request duration', () => {
    expect(timelineBreakdown(80, [12, null, 3, 40])).toEqual({ total: 80, other: 25, overlap: false });
    expect(timelineBreakdown(80, [80])).toEqual({ total: 80, other: 0, overlap: false });
    expect(timelineBreakdown(0.3, [0.1, 0.2])).toEqual({ total: 0.3, other: 0, overlap: false });
  });

  it('avoids inventing a total or a negative unclassified duration', () => {
    expect(timelineBreakdown(null, [10])).toEqual({ total: null, other: null, overlap: false });
    expect(timelineBreakdown(30, [10, 25])).toEqual({ total: 30, other: null, overlap: true });
  });
});
