import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronRight, Inbox, Waypoints } from 'lucide-react';
import { api, errorText, query } from '../api';
import { useLive } from '../live';
import { useText } from '../i18n';
import {
  clock,
  dash,
  duration,
  exactTime,
  known,
  managementHint,
  ms,
  num,
  percent,
  precise,
  ratio,
  sameTrace,
  traceKey,
  width,
} from '../format';
import { href, rangeOf, type Filter } from '../history';
import { historicalFilter } from '../performance';
import type { Trace, Requests } from '../types';
import { Badge, Dialog, Empty, Label, Loading, Notice, Panel, Rows, TextLink } from './UI';
import { isActive, matchesTrace, timelineBreakdown, type Sort, type Order } from '../requestFilters';
import './traces.css';

export { matchesTrace } from '../requestFilters';

// An interrupted request can reappear after reconnecting. The cached "unknown"
// row is provisional, while a confirmed outcome always supersedes a live snapshot.
export function currentHistory(saved: Trace[], active: Trace[], finished: Trace[]) {
  const known = new Set([...active, ...finished].map(traceKey));
  return saved.filter((r) => r.phase !== 'unknown' || !known.has(traceKey(r)));
}

export function finalTrace(r?: Trace) {
  return !!r && r.phase !== 'unknown' && !isActive(r.phase);
}

export function displayedTrace(selected: Trace, live?: Trace, done?: Trace, saved?: Trace) {
  if (done) return done;
  if (finalTrace(selected)) return selected;
  if (saved && finalTrace(saved)) return saved;
  return live ?? saved ?? selected;
}

function Phase({ phase }: { phase: Trace['phase'] }) {
  const t = useText();
  const tone =
    phase === 'completed'
      ? 'green'
      : phase === 'failed' || phase === 'timeout'
        ? 'red'
        : phase === 'rejected' || phase === 'admission' || phase === 'waiting_prefill'
          ? 'amber'
          : isActive(phase)
            ? 'blue'
            : 'muted';
  return (
    <Badge tone={tone} dot>
      {t(phase)}
    </Badge>
  );
}

type DrawerProps = {
  selected: Trace | Pick<Trace, 'run_id' | 'request_id'>;
  close: () => void;
};

export function TraceDrawer({ selected, close }: DrawerProps) {
  const { snapshot: s } = useLive();
  const t = useText();
  const initial = 'phase' in selected ? selected : undefined;
  const matches = (p: Trace) => sameTrace(p, selected);
  const live = s.active.find(matches);
  const done = s.last_completed.find(matches);
  const incomplete = !finalTrace(initial) && !live && !done;
  const { data, error, isPending } = useQuery({
    queryKey: ['request', selected.run_id, selected.request_id],
    queryFn: ({ signal }) =>
      api<Requests>(
        'requests?' + query({ run_id: selected.run_id, request_id: selected.request_id, limit: 1 }),
        undefined,
        signal,
      ),
    enabled: incomplete,
    staleTime: 0,
    refetchInterval: (q) => (!s.tracking || finalTrace(q.state.data?.items[0]) ? false : 4000),
  });
  const saved = data?.items[0];
  const r = initial ? displayedTrace(initial, live, done, saved) : (done ?? live ?? saved);
  return (
    <Dialog
      drawer
      className="trace-drawer"
      title={
        <>
          {t('detailTitle')} <span className="mono">#{selected.request_id}</span>
        </>
      }
      onClose={close}
    >
      {incomplete && error && <Notice tone="red">{errorText(error)}</Notice>}
      {r ? (
        <TraceDetails r={r} live={!!live} incomplete={incomplete} />
      ) : isPending ? (
        <Loading />
      ) : (
        !error && (
          <Notice>
            {s.tracking ? t('traceAwaiting') : !s.admin ? managementHint(s) : t('alert_tracking_unavailable')}
          </Notice>
        )
      )}
    </Dialog>
  );
}

function TraceDetails({ r, live, incomplete }: { r: Trace; live: boolean; incomplete: boolean }) {
  const t = useText();
  const segments: [string, number | null, string][] = [
    [t('tokenize'), r.tokenize_ms, 'var(--blue)'],
    [t('queueDuration'), r.queue_wait_ms, 'var(--amber)'],
    [t('queuedTwo'), r.prefill_wait_ms, 'var(--teal)'],
    [t('prefill'), r.prefill_ms, 'var(--violet)'],
    [t('decode'), r.decode_ms, 'var(--accent)'],
  ];
  const { total, other, overlap } = timelineBreakdown(
    r.elapsed_ms,
    segments.map(([, n]) => n),
  );
  if (other !== null && other > 0) segments.push([t('traceUnclassified'), other, 'var(--muted)']);
  return (
    <>
      {incomplete && isActive(r.phase) && <Notice>{t('traceLiveOnly')}</Notice>}
      <div className="trace-summary">
        <Phase phase={r.phase} />
        {live && isActive(r.phase) && (
          <Badge tone="green" dot>
            {t('live')}
          </Badge>
        )}
        <span className="mono truncate" title={r.model_id}>
          {r.model_id}
        </span>
      </div>
      <div className="trace-kpis">
        <div>
          <span>{t('elapsed')}</span>
          <strong>{duration(r.elapsed_ms)}</strong>
        </div>
        <div>
          <span>TTFT</span>
          <strong>{ms(r.ttft_ms)}</strong>
        </div>
        <div>
          <span>TPOT</span>
          <strong>{ms(r.tpot_ms)}</strong>
        </div>
      </div>
      <section>
        <h3>{t('execution')}</h3>
        {overlap && <p className="caption">{t('traceOverlapNote')}</p>}
        {!overlap && total !== null && total > 0 && (
          <div className="timeline" aria-hidden>
            {segments.map(([label, n, color]) => (
              <span key={label} style={{ width: width(ratio(n, total)), background: color }} />
            ))}
          </div>
        )}
        <dl className="rows">
          {segments.map(([label, n, color]) => (
            <div key={label}>
              <dt>
                <Label color={color}>{label}</Label>
              </dt>
              <dd>{ms(n)}</dd>
            </div>
          ))}
        </dl>
        <p className="caption">{t('firstTokenNote')}</p>
      </section>
      <section>
        <h3>{t('tokensCache')}</h3>
        <Rows
          values={[
            [t('totalInput'), num(r.prompt_tokens)],
            [t('processed'), num(r.prefill_tokens)],
            [t(isActive(r.phase) ? 'generated' : 'totalOutput'), num(r.completion_tokens)],
            [t('decodeRateSingle'), known(r.decode_tok_s) ? precise(r.decode_tok_s) + ' tok/s' : dash],
            [t('prefixMatched'), num(r.prefix_matched_tokens)],
            [t('recompute'), num(r.prefill_recompute_tokens)],
          ]}
        />
      </section>
      <section>
        <h3>{t('speculative')}</h3>
        <Rows
          values={[
            [t('drafted'), num(r.drafted_tokens)],
            [t('accepted'), num(r.accepted_tokens)],
            [t('acceptance'), percent(r.accept_rate)],
            [t('verifySteps'), num(r.verify_steps)],
          ]}
        />
      </section>
      <section>
        <h3>{t('run')}</h3>
        <Rows
          values={[
            [t('runId'), r.run_id],
            [t('from'), exactTime(r.started_at_ms)],
            [t('to'), exactTime(r.ended_at_ms)],
            [t('outputMode'), r.stream == null ? dash : t(r.stream ? 'streaming' : 'nonStreaming')],
            ['HTTP', r.http_status ?? dash],
            [t('outcome'), r.finish_reason ?? dash],
          ]}
        />
      </section>
    </>
  );
}

interface TableProps {
  items: Trace[];
  sort?: Sort;
  order?: Order;
  onSort?: (key: Sort) => void;
  compact?: boolean;
}

export function TraceTable({ items, sort, order, onSort, compact = false }: TableProps) {
  const t = useText();
  const [selected, setSelected] = useState<Trace | null>(null);
  const stage = sort === 'queue_wait_ms' || sort === 'prefill_wait_ms' || sort === 'prefill_ms' ? sort : null;
  const stageName =
    stage === 'queue_wait_ms'
      ? t('queueDuration')
      : stage === 'prefill_wait_ms'
        ? t('queuedTwo')
        : t('prefill');
  function sortable(key: Sort, label: string) {
    const Icon = sort === key ? (order === 'desc' ? ArrowDown : ArrowUp) : ArrowUpDown;
    return (
      <th scope="col" aria-sort={sort !== key ? undefined : order === 'desc' ? 'descending' : 'ascending'}>
        {onSort ? (
          <button className="sort" aria-label={t('sortBy', { name: label })} onClick={() => onSort(key)}>
            {label}
            <Icon size={12} />
          </button>
        ) : (
          label
        )}
      </th>
    );
  }
  return (
    <>
      <div className="table-scroll" role="region" aria-label={t('requests')} tabIndex={0}>
        <table className="trace-table">
          <thead>
            <tr>
              <th scope="col">{t('requestId')}</th>
              {sortable('started_at_ms', t('from'))}
              <th scope="col">{t('status')}</th>
              <th scope="col">{t('model')}</th>
              <th scope="col" title={t('tokensColumnHint')}>
                {t('tokensColumn')}
              </th>
              {sortable('ttft_ms', 'TTFT')}
              {!compact && sortable('tpot_ms', 'TPOT')}
              {stage && sortable(stage, stageName)}
              {sortable('decode_tok_s', 'tok/s')}
              {sortable('elapsed_ms', t('elapsed'))}
              <th scope="col">
                <span className="sr-only">{t('details')}</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {items.map((r) => (
              <tr key={traceKey(r)} onClick={() => setSelected(r)}>
                <td>
                  <button
                    className="trace-id"
                    aria-label={t('detailTitle') + ' #' + r.request_id}
                    onClick={() => setSelected(r)}
                  >
                    #{r.request_id}
                  </button>
                </td>
                <td className="trace-start" title={exactTime(r.started_at_ms)}>
                  {clock(r.started_at_ms, !compact)}
                </td>
                <td className="trace-phase">
                  <Phase phase={r.phase} />
                </td>
                <td title={r.model_id} className="trace-model">
                  {r.model_id}
                </td>
                <td className="trace-tokens" data-label={t('tokensColumn')}>
                  {num(r.prompt_tokens)} <span className="muted">/</span> {num(r.completion_tokens)}
                </td>
                <td className="trace-ttft" data-label="TTFT">
                  {ms(r.ttft_ms)}
                </td>
                {!compact && (
                  <td className="trace-tpot" data-label="TPOT">
                    {ms(r.tpot_ms)}
                  </td>
                )}
                {stage && (
                  <td className="trace-stage" data-label={stageName}>
                    {ms(r[stage])}
                  </td>
                )}
                <td className="trace-rate" data-label="tok/s">
                  {num(r.decode_tok_s, 1)}
                </td>
                <td className="trace-elapsed" data-label={t('elapsed')}>
                  {duration(r.elapsed_ms)}
                </td>
                <td>
                  <ChevronRight size={14} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {selected && <TraceDrawer selected={selected} close={() => setSelected(null)} />}
    </>
  );
}

export function RecentRequests({ filter: f }: { filter: Filter }) {
  const t = useText();
  const { snapshot: s } = useLive();
  const range = rangeOf(f, s.ts);
  const historical = historicalFilter(f);
  const history = useQuery({
    queryKey: ['recent', f, f.range ? null : s.run_id],
    queryFn: ({ signal }) =>
      api<Requests>(
        'requests?' +
          query({
            ...range,
            model_id: f.model_id,
            time_mode: 'overlap',
            run_id: f.run_id,
            sort: 'started_at_ms',
            order: 'desc',
            limit: 5,
          }),
        undefined,
        signal,
      ),
    refetchInterval: f.range ? false : 60_000,
  });
  // Terminal rows override a stale active snapshot, including across restarts.
  const saved = currentHistory(history.data?.items ?? [], s.active, s.last_completed);
  const items = [...s.active, ...s.last_completed, ...saved];
  const list = Array.from(new Map(items.map((r) => [traceKey(r), r])).values())
    .filter((r) => matchesTrace(r, f, range, 'overlap', s.ts))
    .sort((a, b) => b.started_at_ms - a.started_at_ms)
    .slice(0, 5);
  return (
    <Panel
      title={t('recentRequests')}
      icon={Waypoints}
      className="trace-panel"
      action={<TextLink href={href('requests', f) + '&time_mode=overlap'}>{t('seeAll')}</TextLink>}
    >
      {history.error && <Notice tone="red">{errorText(history.error)}</Notice>}
      {!!list.length && <TraceTable items={list} compact />}
      {!list.length && (
        <Empty
          icon={Inbox}
          title={
            history.isPending
              ? t('loading')
              : historical
                ? t('noMatches')
                : s.tracking
                  ? t('noRequests')
                  : !s.admin
                    ? managementHint(s)
                    : t('alert_tracking_unavailable')
          }
        >
          {!historical && !s.online && <TextLink href="#/models">{t('models')}</TextLink>}
          {!historical && s.ready && s.tracking && <TextLink href="#/chat">{t('startChat')}</TextLink>}
        </Empty>
      )}
    </Panel>
  );
}
