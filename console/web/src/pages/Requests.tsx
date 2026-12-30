import { useState, useEffect, useMemo, useRef } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Inbox,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  TriangleAlert,
} from 'lucide-react';
import { api, query, errorText } from '../api';
import { useText } from '../i18n';
import { useLive, useRuns } from '../live';
import { clock, dash, managementHint, num, traceKey } from '../format';
import { initialFilter, parseFilter, rangeOf } from '../history';
import { historicalFilter } from '../performance';
import { RangePicker, RunSelectors } from '../components/Range';
import {
  phaseChoices,
  isActive,
  matchesTrace,
  parseRequestFilters,
  requestExportHref,
  requestHref,
  validRequestId,
  type Sort,
  type TimeMode,
  type View,
} from '../requestFilters';
import { TraceTable, currentHistory } from '../components/TraceTable';
import { Badge, Empty, Heading, IconButton, Notice, Panel, Segments, Spinner } from '../components/UI';
import type { Requests as RequestList, Snapshot } from '../types';
import '../components/charts.css';

const size = 50;
type PauseState = { snapshot: Snapshot; data?: RequestList };

// Snapshots contain at most 20 recent completions. Consecutive sequence numbers
// also count requests that left this list between samples.
function addedCount(before: Snapshot, live: Snapshot) {
  if (!before.tracking || !live.tracking) return dash;
  const first = before.last_completed[0]?.seq;
  const last = live.last_completed[0]?.seq;
  if (first != null && last != null) return num(Math.max(0, last - first));
  // The sampler may have reconnected to an existing engine with a saved cursor.
  const count = live.last_completed.filter((r) => (r.ended_at_ms ?? 0) > before.ts).length;
  const atLeast = count === live.last_completed.length && (last ?? 0) > count;
  return (atLeast ? '≥ ' : '') + num(count);
}

export default function Requests() {
  const t = useText();
  const { snapshot: live, connected } = useLive();
  const [paused, setPaused] = useState<PauseState | null>(null);
  const s = paused?.snapshot ?? live;
  const { data: runs } = useRuns();
  const [filter, setFilter] = useState(() => parseFilter(location.hash));
  const [options, setOptions] = useState(() => parseRequestFilters(location.hash));
  const { search, sort, order, mode, view } = options;
  const [fields, setFields] = useState(search);
  const [page, setPage] = useState(0);
  const range = useMemo(() => rangeOf(filter, s.ts), [filter, s.ts]);
  const activeVisible = view !== 'completion' && (!search.phase || isActive(search.phase));
  const endedVisible = view !== 'activeOnly' && !isActive(search.phase);
  const invalidRequest = !!fields.request && !validRequestId(fields.request);
  const invalidMin = !!fields.min && (!Number.isFinite(Number(fields.min)) || Number(fields.min) < 0);

  useEffect(() => {
    const resetFromLink = () => {
      const next = parseRequestFilters(location.hash);
      setFilter(parseFilter(location.hash));
      setOptions(next);
      setFields(next.search);
      setPage(0);
      setPaused(null);
    };
    window.addEventListener('hashchange', resetFromLink);
    return () => window.removeEventListener('hashchange', resetFromLink);
  }, []);
  useEffect(() => {
    if (location.hash.split('?')[0] !== '#/requests') return;
    const next = requestHref(filter, options);
    if (next !== location.hash) history.replaceState(history.state, '', next);
  }, [filter, options]);
  useEffect(() => {
    if (invalidRequest || invalidMin || fields === search) return;
    const id = setTimeout(() => {
      setPaused(null);
      setPage(0);
      setOptions((prev) => ({ ...prev, search: fields }));
    }, 240);
    return () => clearTimeout(id);
  }, [fields, search, invalidRequest, invalidMin]);

  const go = (next: number) => {
    setPaused(null);
    setPage(next);
  };
  const set = (changes: Partial<typeof filter>) => {
    go(0);
    setFilter({ ...filter, ...changes });
  };
  const sortBy = (key: Sort) => {
    go(0);
    setOptions({ ...options, sort: key, order: sort === key && order === 'desc' ? 'asc' : 'desc' });
  };
  function choose(nextMode: TimeMode, nextView: View, phase: string) {
    go(0);
    const next = phase === search.phase ? search : { ...search, phase };
    setFields(fields === search ? next : { ...fields, phase });
    setOptions({ ...options, mode: nextMode, view: nextView, search: next });
  }
  const active = useMemo(
    () =>
      s.active
        .filter(
          (r) =>
            matchesTrace(r, filter, range, mode, s.ts) &&
            (!search.phase || search.phase === r.phase) &&
            (!search.request || Number(search.request) === r.request_id) &&
            (!search.min || (r.elapsed_ms ?? -1) >= Number(search.min)),
        )
        .sort((a, b) => {
          const av = a[sort],
            bv = b[sort];
          if (av === null || bv === null) return av === bv ? 0 : av === null ? 1 : -1;
          return order === 'asc' ? av - bv : bv - av;
        }),
    [s.active, search, sort, order, filter, range, mode, s.ts],
  );
  const done = useQuery({
    queryKey: ['requests', filter, mode, search, sort, order, page],
    queryFn: ({ signal }) =>
      api<RequestList>(
        'requests?' +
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
            offset: page * size,
            limit: size,
          }),
        undefined,
        signal,
      ),
    enabled: endedVisible && !paused,
    staleTime: 0,
    refetchInterval: filter.range && filter.range.end_ms <= s.ts ? false : 30_000,
  });
  const { refetch } = done;
  // A long request may finish after a fixed window closes. Refresh that window
  // only for a matching completion, never on unrelated traffic.
  const closed = filter.range && filter.range.end_ms <= s.ts;
  const newest = closed
    ? s.last_completed.find((r) => matchesTrace(r, filter, range, mode, s.ts))
    : s.last_completed[0];
  const trigger = newest ? traceKey(newest) : closed ? null : s.run_id;
  // Under load, a matching completion can leave the 20-row snapshot before
  // the next update. Watch requests that were active inside the window too.
  const activeKeys = closed
    ? s.active
        .filter((r) => matchesTrace(r, filter, range, mode, s.ts))
        .map(traceKey)
        .sort()
        .join(',')
    : '';
  const previousKeys = useRef('');
  useEffect(() => {
    const changed = previousKeys.current !== activeKeys;
    previousKeys.current = activeKeys;
    if (!paused && endedVisible && !page && (trigger || changed)) void refetch({ cancelRefetch: false });
  }, [trigger, activeKeys, paused, endedVisible, page, refetch]);

  const data = paused ? paused.data : done.data;
  const saved = endedVisible ? (data?.items ?? []) : [];
  const completed = currentHistory(saved, s.active, s.last_completed);
  const terminalKeys = new Set(completed.map(traceKey));
  const current = activeVisible ? active.filter((r) => !terminalKeys.has(traceKey(r))) : [];
  const rows = [...current, ...completed];
  const total = (data?.total ?? 0) - (saved.length - completed.length);
  const pages = Math.max(1, Math.ceil(total / size));
  const gaps = (runs?.gaps ?? []).filter(
    (g) =>
      g.ts >= range.start_ms &&
      g.ts <= range.end_ms &&
      (!filter.run_id || filter.run_id === g.run_id) &&
      (!filter.model_id || runs?.runs.some((r) => r.run_id === g.run_id && r.model_id === filter.model_id)),
  );
  return (
    <>
      <Heading title={t('requests')}>
        <select
          className="trace-mode"
          aria-label={t('traceTimeMode')}
          value={mode}
          onChange={(e) => {
            const next = e.target.value as TimeMode;
            choose(
              next,
              next === 'end' ? 'completion' : mode === 'end' ? 'all' : view,
              phaseChoices(next).find((p) => p === fields.phase) ?? '',
            );
          }}
        >
          <option value="overlap">{t('traceOverlap')}</option>
          <option value="start">{t('traceStart')}</option>
          <option value="end">{t('traceEnd')}</option>
        </select>
        <RangePicker filter={filter} setFilter={set} />
        <div className="trace-export" role="group" aria-label={t('traceExport')}>
          <a
            className="button small"
            href={requestExportHref(filter, range, options, 'csv')}
            download="q4-requests.csv"
            title={t('traceExportCsv')}
          >
            <Download size={14} />
            CSV
          </a>
          <a
            className="button small"
            href={requestExportHref(filter, range, options, 'json')}
            download="q4-requests.json"
            title={t('traceExportJson')}
          >
            <Download size={14} />
            JSON
          </a>
        </div>
        <button
          type="button"
          className="button trace-pause"
          aria-pressed={!!paused}
          disabled={!paused && ((endedVisible && done.isPending) || fields !== search)}
          onClick={() => setPaused(paused ? null : { snapshot: live, data: done.data })}
        >
          {paused ? <Play size={15} /> : <Pause size={15} />}
          {t(paused ? 'traceResume' : 'tracePause')}
        </button>
        <IconButton
          icon={RefreshCw}
          label={t('refresh')}
          disabled={!!paused || done.isFetching || !endedVisible}
          onClick={() => void refetch()}
        />
      </Heading>
      <section className="panel trace-filters">
        <RunSelectors filter={filter} setFilter={set} />
        <select
          aria-label={t('status')}
          value={fields.phase}
          onChange={(e) => {
            choose(mode, mode === 'end' ? 'completion' : 'all', e.target.value);
          }}
        >
          <option value="">{t('allStatus')}</option>
          {phaseChoices(mode).map((phase) => (
            <option key={phase} value={phase}>
              {t(phase)}
            </option>
          ))}
        </select>
        <input
          type="text"
          inputMode="numeric"
          placeholder={t('requestId')}
          aria-label={t('requestId')}
          value={fields.request}
          aria-invalid={invalidRequest}
          onChange={(e) => setFields({ ...fields, request: e.target.value.trim().replace(/^#/, '') })}
        />
        <input
          type="number"
          min="0"
          step="any"
          placeholder={t('minTime')}
          aria-label={t('minTime')}
          value={fields.min}
          aria-invalid={invalidMin}
          onChange={(e) => setFields({ ...fields, min: e.target.value })}
        />
        <div className="trace-filter-actions">
          <button
            type="button"
            className="button small trace-issues"
            aria-pressed={fields.phase === 'issues'}
            onClick={() =>
              choose(mode, mode === 'end' ? 'completion' : 'all', fields.phase === 'issues' ? '' : 'issues')
            }
          >
            <TriangleAlert size={14} />
            {t('issues')}
          </button>
          <button
            type="button"
            className="button quiet"
            onClick={() => {
              set(initialFilter);
              const defaults = parseRequestFilters('');
              setFields(defaults.search);
              setOptions(defaults);
            }}
          >
            {t('reset')}
          </button>
        </div>
        {invalidRequest && <span className="caption red">{t('searchNumber')}</span>}
        {invalidMin && <span className="caption red">{t('traceInvalidTime')}</span>}
      </section>
      {paused && (
        <Notice tone="blue">
          <span className="trace-paused">
            {t(s.run_id === live.run_id ? 'tracePaused' : 'tracePausedChanged', {
              time: clock(s.ts, true),
              count: connected ? addedCount(s, live) : dash,
            })}
          </span>
        </Notice>
      )}
      {!!gaps.length && (
        <Notice>
          {gaps.map((g) => (
            <div key={g.run_id + g.ts}>
              {t('traceMissing', { when: clock(g.ts, true), n: g.lost })} · {g.run_id}
            </div>
          ))}
        </Notice>
      )}
      {!paused && done.error && <Notice tone="red">{errorText(done.error)}</Notice>}
      <Panel
        title={
          <>
            {t('runRequests')}
            {!paused && done.isFetching && <Spinner />}
          </>
        }
        className="trace-panel"
        action={
          <Segments
            value={view}
            onChange={(v) => choose(mode === 'end' && v !== 'completion' ? 'overlap' : mode, v, '')}
            label={t('status')}
            options={[
              ['all', t('all')],
              ['activeOnly', t('activeOnly')],
              ['completion', t('completion')],
            ]}
          />
        }
      >
        <div className="trace-counts">
          {activeVisible && (
            <Badge dot tone="blue">
              {t('activeRows', { n: s.tracking ? num(current.length) : dash })}
            </Badge>
          )}
          {endedVisible && <span>{t('finishedRows', { n: data ? num(total) : dash })}</span>}
          {runs && <span>{t('traceHistoryDays', { n: runs.retention.request_days })}</span>}
        </div>
        <TraceTable items={rows} sort={sort} order={order} onSort={sortBy} />
        {!rows.length && (
          <Empty
            icon={Inbox}
            title={
              !paused && done.isFetching
                ? t('loading')
                : activeVisible && !s.tracking && (!endedVisible || !historicalFilter(filter))
                  ? !s.admin
                    ? managementHint(s)
                    : t('alert_tracking_unavailable')
                  : !endedVisible && !search.phase && !search.request && !search.min
                    ? t('noActive')
                    : t('noMatches')
            }
          />
        )}
        <div className="trace-bottom">
          <span className="caption flex">
            <ShieldCheck size={15} />
            {t('traceBoundary')}
          </span>
          {endedVisible && (
            <div className="flex">
              <IconButton
                label={t('previousPage')}
                icon={ChevronLeft}
                disabled={!page || done.isFetching}
                onClick={() => go(page - 1)}
              />
              <span className="caption">{t('pageNumber', { page: page + 1, total: pages })}</span>
              <IconButton
                label={t('nextPage')}
                icon={ChevronRight}
                disabled={page + 1 >= pages || done.isFetching}
                onClick={() => go(page + 1)}
              />
            </div>
          )}
        </div>
      </Panel>
    </>
  );
}
