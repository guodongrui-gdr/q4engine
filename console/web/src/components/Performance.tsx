import { useState } from 'react';
import {
  Activity,
  ArrowDownToLine,
  ArrowUpFromLine,
  Clock3,
  Cpu,
  Database,
  Gauge,
  Layers3,
  MemoryStick,
  Network,
  Thermometer,
  Zap,
} from 'lucide-react';
import { useConfig, useLive } from '../live';
import { useText } from '../i18n';
import {
  clock,
  dash,
  duration,
  exactTime,
  gib,
  known,
  metric,
  modelLabel,
  num,
  percent,
  precise,
  ratio,
  width,
} from '../format';
import { href, initialFilter, type Historical } from '../history';
import type { NumberValue, Sample } from '../types';
import { Badge, Empty, Label, Meter, Metric, Panel, Rows, Segments, TextLink } from './UI';
import {
  historicalFilter,
  lastReading,
  minuteSamples,
  weightedMean,
  type PerformanceRate,
} from '../performance';
import { chartRequestHref, gauge, Plot, rate, type Line } from './Chart';
import './performance.css';

function useDisplaySample(history?: Historical) {
  const { snapshot } = useLive();
  const historical = !!history && historicalFilter(history.filter);
  return { historical, point: historical ? history.points.at(-1) : snapshot, snapshot };
}

function LastSample({ sample }: { sample: Sample }) {
  const t = useText();
  return (
    <span className="caption perf-stamp" title={exactTime(sample.ts)}>
      {t('overviewHistoricalSample')} · {clock(sample.ts, true)}
    </span>
  );
}

export function PerformanceMetrics({
  history: h,
  latency = false,
}: {
  history: Historical;
  latency?: boolean;
}) {
  const { snapshot: s, samples, connected } = useLive();
  const t = useText();
  const historical = historicalFilter(h.filter);
  const fresh = connected && s.online && s.api && s.phase === 'idle' && !s.alerts.includes('stale');
  const sameRun = (p: Sample) => p.run_id === s.run_id && p.model_id === s.model_id;
  const points = historical ? h.points : h.points.filter(sameRun);
  // A day or a week is downsampled into buckets longer than a minute. Use
  // unaggregated live samples for the recent mean and the latest readings.
  const coarse = !historical && (h.filter.period === 1440 || h.filter.period === 10080);
  const recent = coarse ? samples.filter(sameRun) : points;
  const latest = historical ? points.at(-1) : s;
  const stamp = historical ? latest?.ts : s.last_ok_ms;
  const minute = minuteSamples(recent, h.range.end_ms);
  const series = recent.slice(-48);
  const monitor = href('monitor', h.filter);
  const active = latest ? metric(latest, 'scheduler_active_requests') : null;
  const peak = (coarse ? [...points, ...recent] : points).reduce<number | null>((best, p) => {
    const n = p.peaks?.scheduler_active_requests ?? metric(p, 'scheduler_active_requests');
    return known(n) ? Math.max(n, best ?? n) : best;
  }, null);
  const cards = {
    decode_tps: [t('decodeRate'), ArrowUpFromLine, 'var(--accent)'],
    prefill_tps: [t('prefillRate'), ArrowDownToLine, 'var(--violet)'],
    ttft_ms: [t('ttft'), Clock3, 'var(--blue)'],
    tpot_ms: [t('tpot'), Gauge, 'var(--amber)'],
  } as const;
  function rateMetric(key: PerformanceRate) {
    const [title, icon, color] = cards[key];
    const throughput = key === 'decode_tps' || key === 'prefill_tps';
    const read = lastReading(recent, key) ?? (coarse ? lastReading(points, key) : null);
    const value = historical ? weightedMean(points, key) : s.rates[key];
    const format = (n: NumberValue) => (throughput && known(n) && n >= 1 ? num(n, 1) : precise(n));
    const total = key === 'decode_tps' ? 'completion_tokens_total' : 'prompt_tokens_total';
    return (
      <Metric
        title={title}
        icon={icon}
        color={color}
        value={format(value)}
        unit={throughput ? 'tok/s' : 'ms'}
        href={latency ? chartRequestHref(h.filter, [{ key }]) : monitor}
        hint={historical ? t('overviewMeanNote') : throughput ? t('perInterval') : t('completionNote')}
        series={series.map((p) => p.rates[key])}
      >
        <span>
          {historical ? t('overviewHistoricalSample') : t('overviewMinute')}{' '}
          <span className="mono">
            {format(historical ? (latest?.rates[key] ?? null) : weightedMean(minute, key))}
          </span>
        </span>
        <span title={read ? exactTime(read.ts) : undefined}>
          <span>
            {t(throughput ? 'overviewLastActive' : 'overviewLastSample')}{' '}
            {read && <time dateTime={new Date(read.ts).toISOString()}>{clock(read.ts, historical)}</time>}
          </span>
          <span className="mono">{format(read?.value ?? null)}</span>
        </span>
        {throughput && !historical && (
          <span>
            {t(key === 'decode_tps' ? 'totalOutput' : 'totalInput')}{' '}
            <span className="mono">{num(metric(s, total))}</span>
          </span>
        )}
        {!throughput && !historical && (
          <span>
            {key === 'ttft_ms' ? 'TTFT' : 'TPOT'} · {known(value) ? t('perInterval') : t('noSamples')}
          </span>
        )}
      </Metric>
    );
  }
  return (
    <section className="perf-summary" aria-label={t('inference')}>
      <div className="perf-scope caption">
        <Badge dot tone={historical ? 'blue' : fresh ? 'green' : 'muted'}>
          {historical ? t('overviewHistory') : fresh ? t('live') : t('overviewObserved')}
        </Badge>
        {historical ? (
          <span title={t('overviewMeanNote')}>
            {t('overviewMean')} · {h.activeSource === 'sqlite' ? 'SQLite' : 'Prometheus'}
          </span>
        ) : (
          <span>{t('perInterval')}</span>
        )}
        {latest && (
          <span className="perf-meta" title={latest.run_id ?? undefined}>
            {t('lastUpdate')} {clock(stamp, historical)}
            {latest.model_id && ' · ' + latest.model_id}
            {latest.run_id && ' · ' + latest.run_id.slice(-8)}
          </span>
        )}
        {historical && points.some((p) => p.partial) && <span className="amber">{t('overviewPartial')}</span>}
        {historical && (
          <button className="text-link" type="button" onClick={() => h.setFilter(initialFilter)}>
            {t('overviewBackLive')}
          </button>
        )}
      </div>
      <div className="grid-four perf-metrics" data-mode={historical ? 'history' : fresh ? 'live' : 'stale'}>
        {rateMetric('decode_tps')}
        {rateMetric('prefill_tps')}
        {rateMetric('ttft_ms')}
        {latency ? (
          rateMetric('tpot_ms')
        ) : (
          <Metric
            title={t('active')}
            icon={Activity}
            value={num(active)}
            color="var(--amber)"
            href={chartRequestHref(h.filter, [])}
            series={series.map((p) => metric(p, 'scheduler_active_requests'))}
          >
            {historical && <span>{t('overviewHistoricalSample')}</span>}
            <span>
              {t('queuedOne')}{' '}
              <span className="mono">{num(latest && metric(latest, 'admission_waiting_requests'))}</span>
            </span>
            <span>
              {t('queuedTwo')}{' '}
              <span className="mono">{num(latest && metric(latest, 'scheduler_waiting_requests'))}</span>
            </span>
            <span>
              {t('overviewPeak')} <span className="mono">{num(peak)}</span>
            </span>
          </Metric>
        )}
      </div>
    </section>
  );
}

function sampleArchitecture(p: Sample) {
  return modelLabel(p.architecture && p.architecture !== 'unknown' ? p.architecture : p.model_id);
}

// Muse and Hy report their sliding window budgets through the same metric.
export function usesResidentStates(p: Sample) {
  return sampleArchitecture(p) === 'Qwen4';
}

export function draftKind(p: Sample) {
  // DFlash also increments the engine's aggregate MTP counters.
  if ((metric(p, 'dflash_drafted_tokens_total') ?? 0) > 0 || known(p.rates.dflash_accept_rate)) {
    const arch = sampleArchitecture(p);
    if (arch === 'Hy4.1') return 'DFly2.1';
    if (arch === 'Qwen4' || arch === 'Muse-Glimmer') return 'DFlash2';
    return 'DFlash2 / DFly2.1';
  }
  return (metric(p, 'mtp_accepted_tokens_total') ?? 0) + (metric(p, 'mtp_rejected_tokens_total') ?? 0) > 0 ||
    known(p.rates.mtp_accept_rate)
    ? 'MTP'
    : null;
}

function speculativeSeries(points: Sample[]): Line[] {
  const types = new Set(points.map(draftKind));
  return [...types]
    .filter((title): title is NonNullable<typeof title> => title !== null)
    .map((title) => ({
      key: title,
      title,
      color: title === 'MTP' ? 'blue' : title === 'DFly2.1' ? 'accent' : 'violet',
      value: (p) => {
        if (draftKind(p) !== title) return null;
        const value = title === 'MTP' ? p.rates.mtp_accept_rate : p.rates.dflash_accept_rate;
        return known(value) ? value * 100 : null;
      },
    }));
}

export function useCharts() {
  const t = useText();
  return {
    throughput: [rate('decode_tps', 'Decode', 'accent'), rate('prefill_tps', 'Prefill', 'violet')],
    latency: [rate('ttft_ms', 'TTFT', 'blue'), rate('tpot_ms', 'TPOT', 'amber')],
    schedule: [
      gauge('scheduler_active_requests', t('active'), 'accent'),
      gauge('admission_waiting_requests', t('queuedOne'), 'violet'),
      gauge('scheduler_waiting_requests', t('queuedTwo'), 'amber'),
    ],
    issues: [
      rate('errors', t('errors'), 'red'),
      rate('rejected', t('rejections'), 'amber'),
      rate('cancelled', t('cancelled'), 'violet'),
    ],
    speculative: speculativeSeries,
    deferrals: [rate('watermark_deferrals', t('deferred'), 'amber')],
  };
}

export function Trend({ history: h }: { history: Historical }) {
  const t = useText();
  const [tab, setTab] = useState<'throughput' | 'latency'>('throughput');
  const lines = useCharts();
  return (
    <Panel
      title={t('inference')}
      className="chart-panel main-chart"
      action={
        <Segments
          label={t('inference')}
          value={tab}
          onChange={setTab}
          options={[
            ['throughput', t('throughput')],
            ['latency', t('latency')],
          ]}
        />
      }
    >
      <Plot
        history={h}
        lines={lines[tab]}
        unit={tab === 'throughput' ? 'tok/s' : 'ms'}
        timeMode={tab === 'latency' ? 'end' : 'overlap'}
        dual
        height={222}
      />
    </Panel>
  );
}

function BoardDial({ value }: { value: NumberValue }) {
  const t = useText();
  const clamped = Math.min(Math.max(value ?? 0, 0), 100);
  return (
    <div className="board-dial" aria-label={t('gpuUtilization')}>
      <svg viewBox="0 0 124 106" aria-hidden>
        <path
          d="M 24 95 A 52 52 0 1 1 100 95"
          pathLength="100"
          fill="none"
          stroke="var(--line)"
          strokeWidth={9}
          strokeDasharray="1.6 .9"
        />
        <path
          d="M 24 95 A 52 52 0 1 1 100 95"
          pathLength="100"
          fill="none"
          stroke="var(--accent)"
          strokeWidth={9}
          strokeDasharray="1.6 .9"
          mask="url(#board-usage)"
        />
        <defs>
          <mask id="board-usage">
            <path
              d="M 24 95 A 52 52 0 1 1 100 95"
              pathLength="100"
              fill="none"
              stroke="white"
              strokeWidth={12}
              strokeDasharray={clamped + ' 100'}
            />
          </mask>
        </defs>
      </svg>
      <div>
        <strong>
          {num(value)}
          <small>%</small>
        </strong>
        <span>{t('gpuUtilization')}</span>
      </div>
    </div>
  );
}
export function Board({ history }: { history: Historical }) {
  const t = useText();
  const { point: s, historical, snapshot } = useDisplaySample(history);
  const { data } = useConfig();
  if (!s) {
    return (
      <Panel title={t('gpu')} icon={Cpu} className="board-panel">
        <Empty title={t(history.result.isPending ? 'loadingHistory' : 'noHistory')} />
      </Panel>
    );
  }
  const gpu = s.gpu;
  const memory = gpu ? ratio(gpu.used_bytes, gpu.total_bytes) : null;
  const uptime = metric(s, 'uptime_seconds');
  return (
    <Panel
      title={t('gpu')}
      icon={Cpu}
      className="board-panel"
      action={
        historical ? (
          <LastSample sample={s} />
        ) : (
          <span className="caption">{gpu ? t('gpuMetrics') : t('gpuMissing')}</span>
        )
      }
    >
      {gpu ? (
        <div className="board-content">
          <div className="board-name">
            <span>{gpu.name}</span>
          </div>
          <div className="board-live">
            <BoardDial value={gpu.utilization} />
            <dl>
              {(
                [
                  [Thermometer, t('temperature'), gpu.temperature_c, '°C'],
                  [Zap, t('power'), gpu.power_w, 'W'],
                  [Gauge, t('frequency'), gpu.clock_mhz, 'MHz'],
                ] as const
              ).map(([Icon, label, n, unit]) => (
                <div key={label}>
                  <dt>
                    <Icon size={14} />
                    {label}
                  </dt>
                  <dd>
                    {num(n)} <span>{unit}</span>
                  </dd>
                </div>
              ))}
            </dl>
          </div>
          <div className="vram">
            <div className="spread">
              <span className="flex">
                <MemoryStick size={16} />
                {t('memory')}
              </span>
              <strong>{percent(memory)}</strong>
            </div>
            <Meter value={memory} color="var(--violet)" />
            <div className="spread caption">
              <span>
                {gib(gpu.used_bytes)} / {gib(gpu.total_bytes)} GiB
              </span>
              <span>{clock(s.ts)}</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="board-fallback">
          <div className="fallback-title">
            <Cpu size={24} />
            <span>{historical ? t('gpuMissing') : snapshot.dry_run ? t('gpuDry') : t('gpuNote')}</span>
          </div>
          <Rows
            values={[
              [t('model'), s.model_id || modelLabel(s.architecture)],
              ...(historical
                ? [
                    [t('runId'), s.run_id ?? dash] as const,
                    [t('architecture'), modelLabel(s.architecture)] as const,
                  ]
                : [
                    [t('revision'), known(snapshot.revision) ? 'r' + snapshot.revision : dash] as const,
                    [t('maxBatch'), data?.settings.max_batch_size ?? dash] as const,
                    [t('vramEstimate'), data ? gib(data.estimated_vram_bytes) + ' GiB' : dash] as const,
                  ]),
              [t('uptime'), known(uptime) ? duration(uptime * 1000) : dash],
            ]}
          />
        </div>
      )}
    </Panel>
  );
}

export function pageStats(p: Sample) {
  const total = metric(p, 'kv_pages_total');
  const used = metric(p, 'kv_pages_used');
  const reclaimable = metric(p, 'kv_pages_reclaimable_idle');
  const busy = known(used) && known(reclaimable) ? Math.max(0, used - reclaimable) : null;
  return {
    total,
    used,
    reclaimable,
    busy,
    free: known(total) && known(used) ? Math.max(0, total - used) : null,
  };
}

export function CacheUsage({ extended = false, history }: { extended?: boolean; history?: Historical }) {
  const t = useText();
  const { point: s, historical } = useDisplaySample(history);
  const link = (
    <TextLink href={history ? href('cache', history.filter) : '#/cache'}>{t('seeDetails')}</TextLink>
  );
  if (!s) {
    return (
      <Panel
        title={extended ? t('pageStats') : t('cache')}
        icon={Database}
        className="cache-usage"
        action={!extended && link}
      >
        <Empty title={t(history?.result.isPending ? 'loadingHistory' : 'noHistory')} />
      </Panel>
    );
  }
  const { total, used, reclaimable, busy, free } = pageStats(s);
  const slots = metric(s, 'resident_states_used'),
    slotTotal = metric(s, 'resident_states_total');
  return (
    <Panel
      title={extended ? t('pageStats') : t('cache')}
      icon={Database}
      className="cache-usage"
      sub={historical && <LastSample sample={s} />}
      action={extended ? !historical && <span className="caption">{t('previewCurrent')}</span> : link}
    >
      <div className="spread">
        <strong className="big-number">{percent(ratio(used, total))}</strong>
        <span className="caption">
          {num(used)} / {num(total)} {t('pages')}
        </span>
      </div>
      <div className="cache-meter" title={t('cacheHint')}>
        <span style={{ width: width(ratio(busy ?? used, total)), background: 'var(--accent)' }} />
        <span style={{ width: width(ratio(reclaimable, total)), background: 'var(--violet)' }} />
      </div>
      <div className="cache-legend">
        {(
          [
            [t('livePages'), busy, 'var(--accent)'],
            [t('reclaimable'), reclaimable, 'var(--violet)'],
            [t('freePages'), free, 'var(--strong-line)'],
          ] as const
        ).map(([title, n, color]) => (
          <div key={title}>
            <Label color={color}>{title}</Label>
            <strong>{num(n)}</strong>
          </div>
        ))}
      </div>
      {extended && <p className="caption">{t('cacheHint')}</p>}
      {usesResidentStates(s) && known(slotTotal) && slotTotal > 0 && (
        <div className="capacity-row">
          <div className="spread caption">
            <span>{t('resident')}</span>
            <span className="mono">
              {num(slots)} / {num(slotTotal)}
            </span>
          </div>
          <Meter value={ratio(slots, slotTotal)} color="var(--blue)" />
        </div>
      )}
    </Panel>
  );
}

export function Scheduling({ history }: { history: Historical }) {
  const t = useText();
  const { point: s, historical } = useDisplaySample(history);
  const connActive = s ? metric(s, 'connections_active') : null;
  const connMax = s ? metric(s, 'connections_max') : null;
  return (
    <Panel
      title={t('scheduling')}
      icon={Network}
      sub={historical && s && <LastSample sample={s} />}
      action={<TextLink href={chartRequestHref(history.filter, [])}>{t('seeRequests')}</TextLink>}
    >
      {!s ? (
        <Empty title={t(history.result.isPending ? 'loadingHistory' : 'noHistory')} />
      ) : (
        <Rows
          values={[
            [t('active'), num(metric(s, 'scheduler_active_requests'))],
            [t('queuedOne'), num(metric(s, 'admission_waiting_requests'))],
            [t('queuedTwo'), num(metric(s, 'scheduler_waiting_requests'))],
            ...(known(connActive) || known(connMax)
              ? [
                  [
                    t('httpConnections'),
                    known(connMax) ? num(connActive) + ' / ' + num(connMax) : num(connActive),
                  ] as const,
                ]
              : []),
            [t('deferred'), num(s.rates.watermark_deferrals)],
            [t('errors'), num(s.rates.errors)],
            [t('rejections'), num(s.rates.rejected)],
            ...(known(s.rates.cancelled) ? [[t('cancelled'), num(s.rates.cancelled)] as const] : []),
          ]}
        />
      )}
    </Panel>
  );
}

export function Speculation({ history }: { history: Historical }) {
  const t = useText();
  const { point: s, historical } = useDisplaySample(history);
  const { data } = useConfig();
  if (!s) {
    return (
      <Panel title={t('speculative')} icon={Layers3}>
        <Empty title={t(history.result.isPending ? 'loadingHistory' : 'noHistory')} />
      </Panel>
    );
  }
  const current = metric(s, 'mtp_accepted_tokens_total'),
    reject = metric(s, 'mtp_rejected_tokens_total');
  const kind = draftKind(s);
  const details = [
    {
      title: 'MTP',
      draft: known(current) && known(reject) ? current + reject : null,
      accepted: current,
      color: 'var(--blue)',
    },
    {
      title: kind || 'DFlash2',
      draft: metric(s, 'dflash_drafted_tokens_total'),
      accepted: metric(s, 'dflash_accepted_tokens_total'),
      color: 'var(--violet)',
    },
  ].filter((d) => d.draft !== null && d.draft > 0 && d.title === kind);
  const enabled = historical ? undefined : data?.settings.speculation_enabled;
  return (
    <Panel
      title={t('speculative')}
      icon={Layers3}
      className="speculation"
      sub={historical && <LastSample sample={s} />}
      action={
        typeof enabled === 'boolean' ? (
          <Badge tone={enabled ? 'green' : 'muted'}>{t(enabled ? 'enabled' : 'disabled')}</Badge>
        ) : undefined
      }
    >
      <div className="stack">
        {details.map((d) => (
          <div className="spec-entry" key={d.title}>
            <div className="spread">
              <Label color={d.color}>{d.title}</Label>
              <strong className="mono">{percent(ratio(d.accepted, d.draft))}</strong>
            </div>
            <Meter value={ratio(d.accepted, d.draft)} color={d.color} />
            <div className="spread caption">
              <span>
                {t('accepted')} / {t('drafted')}
              </span>
              <span className="mono">
                {num(d.accepted)} / {num(d.draft)}
              </span>
            </div>
          </div>
        ))}
        {!details.length && <div className="caption">{t(historical ? 'noSamples' : 'noDrafts')}</div>}
        <Rows
          values={[
            [t('verifySteps'), kind === 'MTP' ? dash : num(metric(s, 'dflash_verify_steps_total'))],
            [
              t('mixedSteps'),
              num(
                metric(s, 'hy41_scheduler_mixed_prefill_decode_steps_total') ??
                  metric(s, 'mixed_batch_steps_total'),
              ),
            ],
          ]}
        />
        <div className="caption">{t(historical ? 'overviewLaunchTotals' : 'totalsSinceLaunch')}</div>
      </div>
    </Panel>
  );
}
