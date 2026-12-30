import { query } from './api';
import { href, match, type Filter, type Range } from './history';
import type { Trace } from './types';

const activePhases = ['received', 'tokenize', 'admission', 'waiting_prefill', 'prefill', 'decode'] as const;
const issuePhases = ['cancelled', 'rejected', 'timeout', 'failed'] as const;
const terminalPhases = ['completed', ...issuePhases] as const;
const endPhases = ['issues', ...terminalPhases] as const;
const completedPhases = ['issues', ...terminalPhases, 'unknown'] as const;
const allPhases = ['issues', ...activePhases, ...terminalPhases, 'unknown'] as const;
export function phaseChoices(mode: TimeMode, view: View = 'all') {
  if (mode === 'end') return endPhases;
  if (view === 'activeOnly') return activePhases;
  if (view === 'completion') return completedPhases;
  return allPhases;
}
export const isActive = (phase: string) => activePhases.some((p) => p === phase);
export const isIssuePhase = (phase: string) => issuePhases.some((p) => p === phase);
const sortKeys = [
  'started_at_ms',
  'ttft_ms',
  'tpot_ms',
  'queue_wait_ms',
  'prefill_wait_ms',
  'prefill_ms',
  'elapsed_ms',
  'decode_tok_s',
] as const;
export type Sort = (typeof sortKeys)[number];
export type Order = 'asc' | 'desc';
export type TimeMode = 'start' | 'end' | 'overlap';
export type View = 'all' | 'activeOnly' | 'completion';

type RequestFilters = {
  mode: TimeMode;
  view: View;
  search: { request: string; min: string; phase: string };
  sort: Sort;
  order: Order;
};

export function validRequestId(value: string) {
  return /^\d+$/.test(value) && Number.isSafeInteger(Number(value));
}

export function parseRequestFilters(hash: string): RequestFilters {
  const q = new URLSearchParams(hash.split('?')[1]);
  const timeMode = q.get('time_mode');
  const selected = q.get('view');
  const mode = timeMode === 'start' || timeMode === 'end' ? timeMode : 'overlap';
  const view =
    mode === 'end' ? 'completion' : selected === 'activeOnly' || selected === 'completion' ? selected : 'all';
  const phase = q.get('phase') ?? '';
  const request = q.get('request_id') ?? '';
  const min = q.get('min_ms') ?? '';
  return {
    mode,
    view,
    search: {
      request: validRequestId(request) ? request : '',
      min: min && Number.isFinite(Number(min)) && Number(min) >= 0 ? String(Number(min)) : '',
      phase: phaseChoices(mode, view).find((p) => p === phase) ?? '',
    },
    sort: sortKeys.find((key) => key === q.get('sort')) ?? 'started_at_ms',
    order: q.get('order') === 'asc' ? 'asc' : 'desc',
  };
}

export function requestHref(filter: Filter, { mode, view, search, sort, order }: RequestFilters) {
  const url = href('requests', filter);
  const params = query({
    time_mode: mode,
    view: view === 'all' ? '' : view,
    phase: search.phase,
    request_id: search.request,
    min_ms: search.min,
    sort: sort === 'started_at_ms' ? '' : sort,
    order: order === 'desc' ? '' : order,
  });
  return url + (url.includes('?') ? '&' : '?') + params;
}

export function requestExportHref(
  filter: Filter,
  range: Range,
  { mode, search, sort, order }: Pick<RequestFilters, 'mode' | 'search' | 'sort' | 'order'>,
  format: 'csv' | 'json',
) {
  return (
    '/api/requests/export?' +
    query({
      ...range,
      time_mode: mode,
      model_id: filter.model_id,
      run_id: filter.run_id,
      request_id: search.request,
      min_ms: search.min,
      phase: search.phase,
      sort,
      order,
      format,
    })
  );
}

export function matchesTrace(
  r: Trace,
  filter: Filter,
  range: Range,
  mode: TimeMode = 'start',
  sampledAt = range.end_ms,
) {
  if (!match(r, filter) || r.started_at_ms > range.end_ms) return false;
  if (mode === 'start') return r.started_at_ms >= range.start_ms;
  if (mode === 'end') {
    return (
      r.phase !== 'unknown' &&
      !isActive(r.phase) &&
      r.ended_at_ms !== null &&
      r.ended_at_ms >= range.start_ms &&
      r.ended_at_ms <= range.end_ms
    );
  }
  const lastSeen = isActive(r.phase)
    ? sampledAt
    : r.phase === 'unknown'
      ? r.started_at_ms + (r.elapsed_ms ?? 0)
      : (r.ended_at_ms ?? r.started_at_ms);
  return lastSeen >= range.start_ms;
}

export function timelineBreakdown(total: number | null, parts: (number | null)[]) {
  const measured = parts.reduce<number>((sum, n) => sum + (n ?? 0), 0);
  // Ignore small rounding errors when adding stage durations.
  if (total === null) return { total, other: null, overlap: false };
  const epsilon = Number.EPSILON * total * parts.length;
  const difference = total - measured;
  const overlap = difference < -epsilon;
  return { total, other: overlap ? null : difference > epsilon ? difference : 0, overlap };
}
