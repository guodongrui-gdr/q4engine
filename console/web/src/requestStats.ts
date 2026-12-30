import { query } from './api';
import type { Filter, Range } from './history';
import { requestHref, type Sort } from './requestFilters';
import type { NumberValue } from './types';

export interface Dist {
  count: number;
  avg: NumberValue;
  p50: NumberValue;
  p95: NumberValue;
  p99: NumberValue;
}

export interface Stats extends Range {
  total: number;
  completed: number;
  cancelled: number;
  rejected: number;
  timeout: number;
  failed: number;
  lost: number;
  unknown?: number;
  retention_limited?: boolean;
  ttft_ms: Dist;
  tpot_ms: Dist;
  decode_tok_s: Dist;
  queue_wait_ms: Dist;
  prefill_wait_ms: Dist;
  prefill_ms: Dist;
  queue_ratio: NumberValue;
  queue_count: number;
}

export interface RequestStats {
  current: Stats;
  previous: Stats;
}

export type Outcome = 'completed' | 'cancelled' | 'rejected' | 'timeout' | 'failed';
export type Ranking = Exclude<Sort, 'started_at_ms'>;

export function statsPath({ model_id, run_id }: Filter, { start_ms, end_ms }: Range) {
  return 'requests/stats?' + query({ start_ms, end_ms, model_id, run_id });
}

export function statsRefetchInterval(rolling: boolean, range: Range): number | false {
  if (!rolling) return false;
  const span = range.end_ms - range.start_ms;
  if (span > 86_400_000) return 120_000;
  if (span > 3_600_000) return 60_000;
  return 15_000;
}

// Pin links to the interval that produced the displayed results, even on a rolling chart.
export function statsLink(filter: Filter, { start_ms, end_ms }: Range, phase?: Outcome, sort?: Ranking) {
  return requestHref(
    { ...filter, period: 'custom', range: { start_ms, end_ms } },
    {
      mode: 'end',
      view: 'completion',
      search: { phase: phase ?? '', min: '', request: '' },
      sort: sort ?? 'started_at_ms',
      order: sort === 'decode_tok_s' ? 'asc' : 'desc',
    },
  );
}
