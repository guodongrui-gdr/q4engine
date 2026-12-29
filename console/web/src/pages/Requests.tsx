import { useState, useEffect, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ChevronLeft, ChevronRight, Inbox, RefreshCw, ShieldCheck } from 'lucide-react';
import { api, query, errorText } from '../api';
import { useText } from '../i18n';
import { useLive, useRuns } from '../live';
import { clock, dash, num, traceKey } from '../format';
import { initialFilter, rangeOf, useFilter } from '../history';
import { RangePicker, RunSelectors } from '../components/Range';
import {
  activePhases,
  completedPhases,
  currentHistory,
  isActive,
  matchesTrace,
  TraceTable,
  type Sort,
  type Order,
} from '../components/TraceTable';
import { Badge, Empty, Heading, IconButton, Notice, Panel, Segments, Spinner } from '../components/UI';
import type { Requests as RequestList } from '../types';
import '../components/charts.css';

const size = 50;
const defaults = { request: '', min: '', phase: '' };

export default function Requests() {
  const t = useText();
  const { snapshot: s } = useLive();
  const { data: runs } = useRuns();
  const [filter, setFilter] = useFilter('requests');
  const [fields, setFields] = useState(defaults);
  const [view, setView] = useState<'all' | 'activeOnly' | 'completion'>('all');
  const [sort, setSort] = useState<Sort>('started_at_ms');
  const [order, setOrder] = useState<Order>('desc');
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState(defaults);
  const range = useMemo(() => rangeOf(filter, s.ts), [filter, s.ts]);
  const activeVisible = view !== 'completion' && (!search.phase || isActive(search.phase));
  const endedVisible = view !== 'activeOnly' && !isActive(search.phase);
  const invalidRequest =
    !!fields.request && (!/^\d+$/.test(fields.request) || !Number.isSafeInteger(Number(fields.request)));
  const invalidMin = !!fields.min && Number(fields.min) < 0;
  useEffect(() => {
    if (invalidRequest || invalidMin) return;
    const id = setTimeout(() => {
      setPage(0);
      setSearch(fields);
    }, 240);
    return () => clearTimeout(id);
  }, [fields, invalidRequest, invalidMin]);

  const set = (changes: Partial<typeof filter>) => {
    setPage(0);
    setFilter(changes);
  };
  const sortBy = (key: Sort) => {
    setPage(0);
    setSort(key);
    setOrder(sort === key && order === 'desc' ? 'asc' : 'desc');
  };
  const active = useMemo(
    () =>
      s.active
        .filter(
          (r) =>
            matchesTrace(r, filter, range) &&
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
    [s.active, search, sort, order, filter, range],
  );
  const done = useQuery({
    queryKey: ['requests', filter, search, sort, order, page],
    queryFn: ({ signal }) =>
      api<RequestList>(
        'requests?' +
          query({
            ...range,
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
    enabled: endedVisible,
    refetchInterval: filter.range ? false : 30_000,
  });
  const { refetch } = done;
  const latest = s.last_completed.at(-1)?.seq;
  const first = s.last_completed[0]?.seq;
  useEffect(() => {
    if (endedVisible && !page) void refetch({ cancelRefetch: false });
  }, [s.run_id, s.tracking, first, latest, endedVisible, page, refetch]);

  const saved = endedVisible ? (done.data?.items ?? []) : [];
  const completed = currentHistory(saved, s.active, s.last_completed);
  const terminalKeys = new Set(completed.map(traceKey));
  const current = activeVisible ? active.filter((r) => !terminalKeys.has(traceKey(r))) : [];
  const rows = [...current, ...completed];
  const total = (done.data?.total ?? 0) - (saved.length - completed.length);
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
        <RangePicker filter={filter} setFilter={set} />
        <IconButton
          icon={RefreshCw}
          label={t('refresh')}
          disabled={done.isFetching || !endedVisible}
          onClick={() => void refetch()}
        />
      </Heading>
      <section className="panel trace-filters">
        <RunSelectors filter={filter} setFilter={set} />
        <select
          aria-label={t('status')}
          value={fields.phase}
          onChange={(e) => {
            setFields({ ...fields, phase: e.target.value });
            setView('all');
          }}
        >
          <option value="">{t('allStatus')}</option>
          {[...activePhases, ...completedPhases].map((phase) => (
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
        <button
          type="button"
          className="button quiet"
          onClick={() => {
            set(initialFilter);
            setFields(defaults);
            setSearch(defaults);
            setView('all');
          }}
        >
          {t('reset')}
        </button>
        {invalidRequest && <span className="caption red">{t('searchNumber')}</span>}
      </section>
      {!!gaps.length && (
        <Notice>
          {gaps.map((g) => (
            <div key={g.run_id + g.ts}>
              {t('traceMissing', { when: clock(g.ts, true), n: g.lost })} · {g.run_id}
            </div>
          ))}
        </Notice>
      )}
      {done.error && <Notice tone="red">{errorText(done.error)}</Notice>}
      <Panel
        title={
          <>
            {t('runRequests')}
            {done.isFetching && <Spinner />}
          </>
        }
        className="trace-panel"
        action={
          <Segments
            value={view}
            onChange={(v) => {
              setView(v);
              setPage(0);
              if (fields.phase) {
                setFields({ ...fields, phase: '' });
                setSearch({ ...search, phase: '' });
              }
            }}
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
          {endedVisible && <span>{t('finishedRows', { n: done.data ? num(total) : dash })}</span>}
          {runs && <span>{t('traceHistoryDays', { n: runs.retention.request_days })}</span>}
        </div>
        <TraceTable items={rows} sort={sort} order={order} onSort={sortBy} />
        {!rows.length && (
          <Empty
            icon={Inbox}
            title={done.isFetching ? t('loading') : view === 'activeOnly' ? t('noActive') : t('noMatches')}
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
                onClick={() => setPage(page - 1)}
              />
              <span className="caption">{t('pageNumber', { page: page + 1, total: pages })}</span>
              <IconButton
                label={t('nextPage')}
                icon={ChevronRight}
                disabled={page + 1 >= pages || done.isFetching}
                onClick={() => setPage(page + 1)}
              />
            </div>
          )}
        </div>
      </Panel>
    </>
  );
}
