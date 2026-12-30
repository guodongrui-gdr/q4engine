import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api, query } from './api';
import { useLive } from './live';
import type { HistorySeries, Sample, Source, Page } from './types';

export const periods = [5, 15, 60, 1440, 10080] as const;
type Period = (typeof periods)[number];
export type Range = { start_ms: number; end_ms: number };
export type Filter = {
  period: Period | 'custom';
  model_id: string;
  run_id: string;
  range: Range | null;
  source: Source;
};
export const initialFilter: Filter = { period: 15, model_id: '', run_id: '', range: null, source: 'sqlite' };

export function rangeOf(f: Filter, now: number): Range {
  if (f.period === 'custom' && f.range) return f.range;
  return { start_ms: now - (f.period === 'custom' ? 15 : f.period) * 60_000, end_ms: now };
}
export function parseFilter(hash: string): Filter {
  const q = new URLSearchParams(hash.split('?')[1]);
  const start_ms = Number(q.get('start_ms')),
    end_ms = Number(q.get('end_ms'));
  const range =
    Number.isSafeInteger(start_ms) &&
    Number.isSafeInteger(end_ms) &&
    start_ms > 0 &&
    start_ms < end_ms &&
    end_ms < 8.64e15
      ? { start_ms, end_ms }
      : null;
  return {
    period: range ? 'custom' : (periods.find((p) => p === Number(q.get('period'))) ?? 15),
    range,
    model_id: q.get('model_id') ?? '',
    run_id: q.get('run_id') ?? '',
    source: q.get('source') === 'prometheus' ? 'prometheus' : 'sqlite',
  };
}
export function href(page: Page, f: Filter, range?: Range) {
  const params = query({
    period: range || f.period === 'custom' ? null : f.period,
    ...(range || f.range),
    model_id: f.model_id,
    run_id: f.run_id,
    source: page === 'requests' ? null : f.source,
  });
  return '#/' + page + (params ? '?' + params : '');
}
export function useFilter(page: Page) {
  const [filter, set] = useState(() => parseFilter(location.hash));
  useEffect(() => {
    const update = () => set(parseFilter(location.hash));
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);
  function update(changes: Partial<Filter>) {
    const next = { ...filter, ...changes };
    history.replaceState(history.state, '', href(page, next));
    set(next);
  }
  return [filter, update] as const;
}

export function match(p: Pick<Sample, 'model_id' | 'run_id'>, f: Filter) {
  return (!f.model_id || f.model_id === p.model_id) && (!f.run_id || f.run_id === p.run_id);
}

// Fit a newly started collection without hiding a trailing outage.
export function visibleRange(range: Range, points: Sample[], custom: boolean): Range {
  if (custom || points.length < 2) return range;
  const first = points[0].ts;
  const span = range.end_ms - range.start_ms;
  const available = Math.max(range.end_ms - first, 60_000);
  const start_ms = Math.max(range.start_ms, range.end_ms - Math.round(available * 1.04));
  return available < span / 2 ? { ...range, start_ms } : range;
}

// A downsampled bucket can straddle the left edge as a rolling window advances.
// Never link to a peak that is already outside the selected interval.
function visiblePeaks(point: Sample, start: number) {
  if (!point.peak_ts || !point.peaks) return point;
  let clipped: Sample | undefined;
  for (const key in point.peak_ts) {
    const time = point.peak_ts[key];
    if (time === undefined || time >= start) continue;
    clipped ??= { ...point, peaks: { ...point.peaks }, peak_ts: { ...point.peak_ts }, partial: true };
    delete clipped.peaks?.[key];
    delete clipped.peak_ts?.[key];
  }
  return clipped ?? point;
}

export function mergeSamples(points: Sample[], live: Sample[], f: Filter, range: Range): Sample[] {
  const all = new Map<number, Sample>();
  for (const p of points)
    if (p.ts >= range.start_ms && p.ts <= range.end_ms) all.set(p.ts, visiblePeaks(p, range.start_ms));
  // Persisted buckets already include every raw sample up to their last timestamp.
  const liveStart = Math.max(range.start_ms, points.at(-1)?.ts ?? 0);
  for (const p of live) {
    if (p.ts < liveStart || p.ts > range.end_ms || !match(p, f)) continue;
    const bucket = all.get(p.ts);
    if (bucket?.run_id === p.run_id && (bucket.totals || bucket.peaks)) continue;
    all.set(p.ts, p);
  }
  return [...all.values()].sort((a, b) => a.ts - b.ts);
}
export function useHistory(page: Page) {
  const { snapshot: s, samples } = useLive();
  const [filter, setFilter] = useFilter(page);
  const source = s.prometheus ? filter.source : 'sqlite';
  const rolling = filter.period !== 'custom';
  const live = rolling && filter.period !== 1440 && filter.period !== 10080;
  const range = useMemo(() => rangeOf(filter, s.ts), [filter, s.ts]);
  const result = useQuery({
    queryKey: ['history', filter, source, rolling ? s.run_id : null],
    queryFn: ({ signal }) =>
      api<HistorySeries>(
        'history?' +
          query({
            ...range,
            source,
            run_id: filter.run_id,
            model_id: filter.model_id,
          }),
        undefined,
        signal,
      ),
    refetchInterval: !rolling ? false : source === 'prometheus' ? 15_000 : live ? 120_000 : 60_000,
  });
  const activeSource = result.data?.source ?? source;
  const points = useMemo(
    () =>
      mergeSamples(
        result.data?.points ?? [],
        live && activeSource === 'sqlite' ? samples : [],
        filter,
        range,
      ),
    [result.data, samples, filter, range, activeSource, live],
  );
  return { filter, setFilter, source, activeSource, points, result, range };
}
export type Historical = ReturnType<typeof useHistory>;
