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
import { href, type Historical } from '../history';
import type { NumberValue, Sample } from '../types';
import { Badge, Label, Meter, Metric, Panel, Rows, Segments, TextLink } from './UI';
import { gauge, Plot, rate, type Line } from './Chart';
import './performance.css';

export function PerformanceMetrics({
  history: h,
  latency = false,
}: {
  history: Historical;
  latency?: boolean;
}) {
  const { snapshot: s, samples } = useLive();
  const t = useText();
  const series = samples.slice(-48).filter((p) => p.run_id === s.run_id);
  const rates = s.rates;
  const monitor = href('monitor', h.filter);
  const requests = href('requests', h.filter);
  return (
    <div className="grid-four perf-metrics">
      <Metric
        title={t('decodeRate')}
        icon={ArrowUpFromLine}
        value={num(rates.decode_tps, 1)}
        unit="tok/s"
        href={monitor}
        series={series.map((p) => p.rates.decode_tps)}
      >
        {t('totalOutput')} <span className="mono">{num(metric(s, 'completion_tokens_total'))}</span>
      </Metric>
      <Metric
        title={t('prefillRate')}
        icon={ArrowDownToLine}
        value={num(rates.prefill_tps, 1)}
        unit="tok/s"
        color="var(--violet)"
        href={monitor}
        series={series.map((p) => p.rates.prefill_tps)}
      >
        {t('totalInput')} <span className="mono">{num(metric(s, 'prompt_tokens_total'))}</span>
      </Metric>
      <Metric
        title={t('ttft')}
        icon={Clock3}
        value={precise(rates.ttft_ms)}
        unit="ms"
        color="var(--blue)"
        href={latency ? requests : monitor}
        hint={t('completionNote')}
        series={series.map((p) => p.rates.ttft_ms)}
      >
        TTFT · {known(rates.ttft_ms) ? t('perInterval') : t('noSamples')}
      </Metric>
      {latency ? (
        <Metric
          title={t('tpot')}
          icon={Gauge}
          value={precise(rates.tpot_ms)}
          unit="ms"
          color="var(--amber)"
          href={requests}
          hint={t('completionNote')}
          series={series.map((p) => p.rates.tpot_ms)}
        >
          TPOT · {known(rates.tpot_ms) ? t('perInterval') : t('noSamples')}
        </Metric>
      ) : (
        <Metric
          title={t('active')}
          icon={Activity}
          value={num(metric(s, 'scheduler_active_requests'))}
          color="var(--amber)"
          href={requests}
          series={series.map((p) => metric(p, 'scheduler_active_requests'))}
        >
          {t('queuedOne')} <span className="mono">{num(metric(s, 'admission_waiting_requests'))}</span>
        </Metric>
      )}
    </div>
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
    issues: [rate('errors', t('errors'), 'red'), rate('rejected', t('rejections'), 'amber')],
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
      <Plot history={h} lines={lines[tab]} unit={tab === 'throughput' ? 'tok/s' : 'ms'} dual height={222} />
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
export function Board() {
  const t = useText();
  const { snapshot: s } = useLive();
  const { data } = useConfig();
  const gpu = s.gpu;
  const memory = gpu ? ratio(gpu.used_bytes, gpu.total_bytes) : null;
  const uptime = metric(s, 'uptime_seconds');
  return (
    <Panel
      title={t('gpu')}
      icon={Cpu}
      className="board-panel"
      action={<span className="caption">{gpu ? t('gpuMetrics') : t('gpuMissing')}</span>}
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
            <span>{s.dry_run ? t('gpuDry') : t('gpuNote')}</span>
          </div>
          <Rows
            values={[
              [t('model'), modelLabel(s.architecture)],
              [t('revision'), known(s.revision) ? 'r' + s.revision : dash],
              [t('maxBatch'), data?.settings.max_batch_size ?? dash],
              [t('vramEstimate'), data ? gib(data.estimated_vram_bytes) + ' GiB' : dash],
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

export function CacheUsage({ extended = false }: { extended?: boolean }) {
  const t = useText();
  const { snapshot: s } = useLive();
  const { total, used, reclaimable, busy, free } = pageStats(s);
  const slots = metric(s, 'resident_states_used'),
    slotTotal = metric(s, 'resident_states_total');
  return (
    <Panel
      title={extended ? t('pageStats') : t('cache')}
      icon={Database}
      className="cache-usage"
      action={
        extended ? (
          <span className="caption">{t('previewCurrent')}</span>
        ) : (
          <TextLink href="#/cache">{t('seeDetails')}</TextLink>
        )
      }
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

export function Scheduling() {
  const t = useText();
  const { snapshot: s } = useLive();
  return (
    <Panel
      title={t('scheduling')}
      icon={Network}
      action={<TextLink href="#/requests">{t('seeRequests')}</TextLink>}
    >
      <Rows
        values={[
          [t('active'), num(metric(s, 'scheduler_active_requests'))],
          [t('queuedOne'), num(metric(s, 'admission_waiting_requests'))],
          [t('queuedTwo'), num(metric(s, 'scheduler_waiting_requests'))],
          [t('deferred'), num(s.rates.watermark_deferrals)],
          [t('errors'), num(s.rates.errors)],
          [t('rejections'), num(s.rates.rejected)],
        ]}
      />
    </Panel>
  );
}

export function Speculation() {
  const t = useText();
  const { snapshot: s } = useLive();
  const { data } = useConfig();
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
  const enabled = data?.settings.speculation_enabled;
  return (
    <Panel
      title={t('speculative')}
      icon={Layers3}
      className="speculation"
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
        {!details.length && <div className="caption">{t('noDrafts')}</div>}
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
        <div className="caption">{t('totalsSinceLaunch')}</div>
      </div>
    </Panel>
  );
}
