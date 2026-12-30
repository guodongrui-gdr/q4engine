import { useQuery } from '@tanstack/react-query';
import { Activity, ArrowUpRight, RefreshCw, Stethoscope } from 'lucide-react';
import { api, errorText } from '../api';
import { diagnose, latencyMetrics, MIN_INCREASE, MIN_INCREASE_MS, MIN_P95_SAMPLES } from '../diagnosis';
import { clock, ms, num, percent, precise, ratio } from '../format';
import { href, match, type Filter, type Historical, type Range } from '../history';
import { useText, type Translate } from '../i18n';
import { useEngineState } from '../live';
import {
  statsLink,
  statsPath,
  statsRefetchInterval,
  type Outcome,
  type RequestStats,
  type Stats,
} from '../requestStats';
import { IconButton, Notice, Panel, Spinner, TextLink } from './UI';
import './request-statistics.css';

type StatsProps = { stats: RequestStats; filter: Filter };
type IntervalProps = { current: Stats; filter: Filter };

function period({ start_ms, end_ms }: Range) {
  return clock(start_ms, true) + ' – ' + clock(end_ms, true);
}

function metricNames(t: Translate) {
  return {
    ttft: 'TTFT',
    tpot: 'TPOT',
    queue: t('queueDuration'),
    prefillWait: t('queuedTwo'),
    prefill: t('prefill'),
    speed: t('decodeRateSingle'),
  };
}

function Outcomes({ current, filter }: IntervalProps) {
  const t = useText();
  const outcomes: Outcome[] = ['completed', 'cancelled', 'rejected', 'timeout', 'failed'];
  return (
    <dl className="stat-outcomes" aria-label={t('monitorOutcomes')}>
      <div>
        <dt>{t('monitorTotal')}</dt>
        <dd>{num(current.total)}</dd>
      </div>
      {outcomes.map((phase) => (
        <div key={phase}>
          <dt>{t(phase)}</dt>
          <dd>
            <a href={statsLink(filter, current, phase)}>
              <span className="sr-only">{t(phase)} </span>
              {num(current[phase])}
              <small>{percent(ratio(current[phase], current.total))}</small>
            </a>
          </dd>
        </div>
      ))}
      <div title={t('monitorShareHint')}>
        <dt>{t('monitorShare')}</dt>
        <dd>
          {percent(current.queue_ratio)}
          <small>
            {t('monitorCount')} {num(current.queue_count)}
          </small>
        </dd>
      </div>
    </dl>
  );
}

function Distributions({ current, filter }: IntervalProps) {
  const t = useText();
  const names = metricNames(t);
  const rows = [...latencyMetrics, ['speed', 'decode_tok_s']] as const;
  const columns = [
    ['count', t('monitorCount')],
    ['avg', t('monitorAverage')],
    ['p50', 'P50'],
    ['p95', 'P95'],
    ['p99', 'P99'],
  ] as const;
  return (
    <div className="stat-distribution">
      <table aria-label={t('monitorDistribution')}>
        <thead>
          <tr>
            <th scope="col">{t('monitorMeasure')}</th>
            {columns.map(([key, label]) => (
              <th key={key} scope="col">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([kind, field]) => (
            <tr key={field}>
              <th scope="row">
                {current[field].count > 0 ? (
                  <a href={statsLink(filter, current, 'completed', field)} title={t('monitorSlowest')}>
                    {names[kind]} <ArrowUpRight size={12} aria-hidden />
                  </a>
                ) : (
                  names[kind]
                )}
                <small>{field === 'decode_tok_s' ? 'tok/s' : 'ms'}</small>
              </th>
              {columns.map(([key, label]) => (
                <td key={key} data-label={label}>
                  {key === 'count' ? num(current[field].count) : precise(current[field][key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="caption">{t('monitorSampleNote')}</p>
    </div>
  );
}

function Diagnostics({ stats, filter }: StatsProps) {
  const t = useText();
  const { current, previous } = stats;
  const { findings, comparison } = diagnose(stats);
  const hasChange = findings.some((item) => 'increase' in item);
  const hasQueue = findings.some((item) => item.kind === 'queue' || item.kind === 'prefillWait');
  const names = metricNames(t);
  const range = { start_ms: current.start_ms, end_ms: current.end_ms };
  return (
    <section className="stat-diagnosis">
      <h3 className="flex">
        <Stethoscope size={16} />
        {t('monitorDiagnostics')}
      </h3>
      {findings.map((item) => {
        if ('count' in item)
          return (
            <a key={item.kind} className="spread wrap" href={statsLink(filter, current, item.kind)}>
              <span>
                {t(item.kind)} <ArrowUpRight size={12} aria-hidden />
              </span>
              <span className="mono">
                {num(item.count)} / {num(item.total)}
              </span>
            </a>
          );
        const sort = latencyMetrics.find(([kind]) => item.kind === kind)?.[1];
        return (
          <a key={item.kind} className="spread wrap" href={statsLink(filter, current, 'completed', sort)}>
            <span>
              {names[item.kind]} P95 <ArrowUpRight size={12} aria-hidden />
            </span>
            <span className="mono">
              {ms(item.previous)} → {ms(item.current)}{' '}
              <span className="amber">+{percent(item.increase)}</span>
            </span>
          </a>
        );
      })}
      {!hasChange && (
        <p className="caption">
          {t(
            comparison === 'incomplete'
              ? 'monitorIncomplete'
              : comparison === 'insufficient'
                ? 'monitorInsufficient'
                : 'monitorWithin',
          )}
        </p>
      )}
      {!!findings.length && (
        <>
          <p>{t(hasQueue ? 'monitorQueueHint' : hasChange ? 'monitorLatencyHint' : 'monitorOutcomeHint')}</p>
          <div className="flex wrap">
            <button
              className="text-link"
              onClick={() => {
                const el = document.getElementById('monitor-scheduler');
                el?.focus({ preventScroll: true });
                el?.scrollIntoView({ block: 'center' });
              }}
            >
              {t('monitorSchedule')}
            </button>
            <TextLink href={href('cache', filter, range)}>{t('cache')}</TextLink>
            <TextLink href="#/config">
              {t('current')} · {t('config')}
            </TextLink>
          </div>
        </>
      )}
      <details>
        <summary>{t('monitorCompared')}</summary>
        <p className="caption">
          {t('monitorCriteria', {
            n: MIN_P95_SAMPLES,
            rate: percent(MIN_INCREASE),
            ms: ms(MIN_INCREASE_MS),
          })}
        </p>
        {previous.start_ms > 0 && previous.end_ms > previous.start_ms && (
          <a href={href('monitor', filter, { start_ms: previous.start_ms, end_ms: previous.end_ms })}>
            {t('monitorPrevious')} · {period(previous)}
          </a>
        )}
      </details>
    </section>
  );
}

export function RequestSummary({ stats, filter }: StatsProps) {
  const t = useText();
  const { current } = stats;
  return (
    <div className="stat-summary">
      {current.retention_limited && <Notice>{t('monitorLimited')}</Notice>}
      {!!(current.lost || current.unknown) && (
        <Notice>
          {t('monitorCoverage', { lost: num(current.lost), unknown: num(current.unknown ?? 0) })}
        </Notice>
      )}
      {current.total ? (
        <>
          <Outcomes current={current} filter={filter} />
          <div className="stat-breakdown">
            <Distributions current={current} filter={filter} />
            <Diagnostics stats={stats} filter={filter} />
          </div>
        </>
      ) : (
        <p className="caption">{t('monitorNoEnd')}</p>
      )}
    </div>
  );
}

export function RequestStatistics({ history: { filter, range } }: { history: Historical }) {
  const t = useText();
  const snapshot = useEngineState();
  const rolling = !filter.range;
  const { data, error, isFetching, refetch } = useQuery({
    queryKey: ['request-stats', filter, rolling ? snapshot.run_id : null],
    queryFn: ({ signal }) => api<RequestStats>(statsPath(filter, range), undefined, signal),
    refetchInterval: statsRefetchInterval(rolling, range),
  });
  return (
    <Panel
      title={t('monitorQuality')}
      icon={Activity}
      sub={t('monitorSource') + ' · ' + period(data?.current ?? range)}
      className="request-statistics"
      action={
        <div className="flex">
          <TextLink href={statsLink(filter, data?.current ?? range)}>{t('seeRequests')}</TextLink>
          <IconButton
            label={t('monitorRefresh')}
            icon={RefreshCw}
            disabled={isFetching}
            onClick={() => void refetch()}
          />
        </div>
      }
    >
      {error && <Notice tone="red">{errorText(error)}</Notice>}
      {rolling &&
        snapshot.online &&
        snapshot.phase === 'idle' &&
        match(snapshot, filter) &&
        !snapshot.tracking && (
          <p className="caption">{t(snapshot.admin ? 'alert_tracking_unavailable' : 'alert_admin_key')}</p>
        )}
      {data && <RequestSummary stats={data} filter={filter} />}
      {!data && isFetching && (
        <div className="flex caption">
          <Spinner />
          {t('loading')}
        </div>
      )}
    </Panel>
  );
}
