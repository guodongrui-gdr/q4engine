import { useState } from 'react';
import { Download, History } from 'lucide-react';
import { benchError, benchModeKey, benchStatusKey, type BenchJob } from '../benchmark';
import {
  benchmarkChange,
  buildSweepGroup,
  canCompareRuns,
  defaultSweepAxis,
  type SweepAxis,
  type SweepGroup,
  type SweepMetric,
} from '../benchmarkResults';
import { bytes, clock, dash, duration, exactTime, gib, known, ms, num, percent, precise } from '../format';
import { useText, type Translate } from '../i18n';
import { Badge, Empty, Notice, Panel, Segments } from './UI';
import './benchmark-results.css';

function metricTitles(t: Translate): Record<string, string> {
  return {
    prefill_tps: t('prefillRate'),
    decode_tps: t('decodeRate'),
    per_request_tps: t('benchResultsPerRequest'),
    throughput_tps: t('benchResultsThroughput'),
    baseline_tps: t('benchResultsBaseRate'),
    speedup: t('benchResultsSpeedup'),
    accept_rate: t('acceptance'),
    ttft_ms: 'TTFT',
    ttft_p50_ms: 'TTFT P50',
    ttft_p95_ms: 'TTFT P95',
    ttft_p99_ms: 'TTFT P99',
    tpot_ms: 'TPOT',
    tpot_p50_ms: 'TPOT P50',
    tpot_p95_ms: 'TPOT P95',
    tpot_p99_ms: 'TPOT P99',
    peak_vram_bytes: t('benchResultsPeakVram'),
    wall_ms: t('benchResultsWall'),
    total_decode_tokens: t('benchResultsTokens'),
  };
}

function reading(key: string, n: number | undefined) {
  if (!known(n)) return dash;
  if (key.endsWith('_tps')) return precise(n) + ' tok/s';
  if (key.endsWith('_ms')) return ms(n);
  if (key.endsWith('_bytes')) return bytes(n);
  if (key === 'accept_rate') return percent(n, 2);
  if (key === 'speedup') return precise(n) + '×';
  return num(n);
}

function compactAxisLabel(axis: SweepAxis, value: number) {
  if (axis === 'batch_size') return 'B=' + value;
  return value >= 1024 && value % 1024 === 0 ? value / 1024 + 'K' : num(value);
}

function compactMetricTick(metric: SweepMetric, value: number) {
  if (metric.endsWith('_bytes')) return gib(value) + ' GiB';
  if (metric.endsWith('_ms')) return num(value, value < 10 ? 1 : 0) + ' ms';
  return num(value, value < 10 ? 1 : 0);
}

function Change({ name, job, baseline }: { name: string; job: BenchJob; baseline: BenchJob }) {
  const t = useText();
  const delta = benchmarkChange(name, job.metrics[name], baseline.metrics[name]);
  if (!delta) return dash;
  const { value, unit, direction } = delta;
  const neutral = direction === 'same' || name === 'total_decode_tokens';
  const tone = neutral ? 'muted' : direction === 'better' ? 'green' : 'red';
  const label = neutral ? '' : t(direction === 'better' ? 'benchResultsImproved' : 'benchResultsRegressed');
  return (
    <span className={'bench-result-delta ' + tone} title={label}>
      {label && <span className="sr-only">{label} </span>}
      {value > 0 ? '+' : value < 0 ? '−' : ''}
      {precise(Math.abs(value))}
      {unit === 'pp' ? t('benchResultsPoints') : '%'}
    </span>
  );
}

function Measurements({ job, baseline }: { job: BenchJob; baseline?: BenchJob }) {
  const t = useText();
  const rows = Object.entries(metricTitles(t)).filter(
    ([name]) => known(job.metrics[name]) || known(baseline?.metrics[name]),
  );
  if (!rows.length) return <p className="caption">{t('benchResultsNoMetrics')}</p>;
  return (
    <table className="bench-result-table" aria-label={t('benchResultsTitle')}>
      <thead>
        <tr>
          <th scope="col">{t('benchResultsMetric')}</th>
          {baseline && <th scope="col">{t('benchResultsBaseline')}</th>}
          <th scope="col">{t('benchResultsSelected')}</th>
          {baseline && <th scope="col">{t('benchResultsChange')}</th>}
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, label]) => (
          <tr key={name}>
            <th scope="row">{label}</th>
            {baseline && <td>{reading(name, baseline.metrics[name])}</td>}
            <td>{reading(name, job.metrics[name])}</td>
            {baseline && (
              <td>
                <Change name={name} job={job} baseline={baseline} />
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Build({ job }: { job: BenchJob }) {
  const hash = job.binary_sha256;
  return (
    <>
      {job.version ?? dash}
      {hash && (
        <details title={hash}>
          <summary>SHA-256 · {hash.slice(0, 10)}</summary>
          <code>{hash}</code>
        </details>
      )}
    </>
  );
}

function Conditions({ job, baseline }: { job: BenchJob; baseline?: BenchJob }) {
  const t = useText();
  const elapsed = known(job.ended_at_ms) ? job.ended_at_ms - job.started_at_ms : null;
  const fields = [
    [t('model'), job.model_id],
    [t('cacheType'), job.kv_cache_dtype?.toUpperCase() ?? dash],
    [t('benchContext'), num(job.prompt_len)],
    [t('benchBatch'), num(job.batch_size)],
    [t('benchSteps'), job.mode === 'cold' ? null : num(job.decode_steps)],
    [t('benchDraft'), job.draft_id],
    [t('benchMtpDepth'), job.mtp_depth != null ? num(job.mtp_depth) : null],
    [t('benchDflashBlock'), job.dflash_block_size != null ? num(job.dflash_block_size) : null],
    ['GPU', job.gpu ?? dash],
    [t('benchResultsDriver'), job.driver ?? dash],
    [t('benchResultsVersion'), <Build job={job} />],
    [
      t('benchResultsBaseline') + ' · ' + t('benchResultsVersion'),
      baseline ? <Build job={baseline} /> : null,
    ],
  ] as const;
  return (
    <div className="bench-result-details">
      <div className="flex wrap">
        <Badge tone={job.status === 'completed' ? 'green' : job.status === 'failed' ? 'red' : 'muted'} dot>
          {t(benchStatusKey[job.status])}
        </Badge>
        <strong>{t(benchModeKey[job.mode])}</strong>
        {job.status === 'completed' && job.mode !== 'cold' && job.mode !== 'decode' && (
          <Badge tone="green">{t('benchResultsVerified')}</Badge>
        )}
        <span className="caption" title={exactTime(job.started_at_ms)}>
          {clock(job.started_at_ms, true)}
          {known(elapsed) && ' · ' + duration(elapsed)}
        </span>
        <span className="caption mono" title={job.id}>
          #{job.id.slice(0, 8)}
        </span>
      </div>
      <dl>
        {fields.map(
          ([label, value]) =>
            value != null && (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ),
        )}
      </dl>
    </div>
  );
}

function SweepChart({
  group,
  metric,
  metricLabel,
  selectedId,
  onSelect,
}: {
  group: SweepGroup;
  metric: SweepMetric;
  metricLabel: string;
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  const width = 640;
  const height = 220;
  const padLeft = 72;
  const padRight = 24;
  const padTop = 26;
  const padBottom = 34;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const plotted = group.points
    .map((point) => ({ point, value: point.job.metrics[metric] }))
    .filter((entry): entry is { point: SweepGroup['points'][number]; value: number } => known(entry.value));

  if (!plotted.length) return null;

  const maxRaw = Math.max(...plotted.map((entry) => entry.value), 1e-6);
  const maxY = maxRaw * 1.15;
  const ticks = [0, 1 / 3, 2 / 3, 1].map((frac) => maxY * frac);
  const stepX = plotW / plotted.length;
  const barWidth = Math.min(48, Math.max(18, stepX * 0.48));

  const coords = plotted.map((entry, index) => {
    const cx = padLeft + stepX * index + stepX / 2;
    const barH = Math.max(2, (entry.value / maxY) * plotH);
    const y = padTop + plotH - barH;
    return { ...entry, cx, y, barH };
  });

  const polylinePoints = coords.map((c) => `${c.cx.toFixed(1)},${c.y.toFixed(1)}`).join(' ');

  return (
    <svg className="bench-sweep-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={metricLabel}>
      {ticks.map((tick, i) => {
        const y = padTop + plotH - (tick / maxY) * plotH;
        return (
          <g key={i}>
            <line x1={padLeft} y1={y} x2={width - padRight} y2={y} className="bench-sweep-grid" />
            <text x={padLeft - 8} y={y + 4} textAnchor="end" className="bench-sweep-axis">
              {compactMetricTick(metric, tick)}
            </text>
          </g>
        );
      })}
      {coords.map((item) => {
        const selected = item.point.job.id === selectedId;
        const label = compactAxisLabel(group.axis, item.point.axisValue);
        const formatted = reading(metric, item.value);
        return (
          <g key={item.point.axisValue}>
            <rect
              x={item.cx - barWidth / 2}
              y={item.y}
              width={barWidth}
              height={item.barH}
              rx={4}
              className={'bench-sweep-bar' + (selected ? ' is-selected' : '')}
              onClick={() => onSelect(item.point.job.id)}
            >
              <title>{`${label}: ${formatted}`}</title>
            </rect>
            <text x={item.cx} y={Math.max(12, item.y - 7)} textAnchor="middle" className="bench-sweep-value">
              {compactMetricTick(metric, item.value)}
            </text>
            <text x={item.cx} y={height - 10} textAnchor="middle" className="bench-sweep-axis">
              {label}
            </text>
          </g>
        );
      })}
      {coords.length >= 2 && <polyline points={polylinePoints} className="bench-sweep-line" />}
      {coords.length >= 2 &&
        coords.map((item) => {
          const selected = item.point.job.id === selectedId;
          return (
            <circle
              key={'dot-' + item.point.axisValue}
              cx={item.cx}
              cy={item.y}
              r={selected ? 4.5 : 3.5}
              className={'bench-sweep-dot' + (selected ? ' is-selected' : '')}
            />
          );
        })}
    </svg>
  );
}

function SweepView({
  history,
  selectedJob,
  onInspect,
}: {
  history: BenchJob[];
  selectedJob: BenchJob;
  onInspect: (id: string) => void;
}) {
  const t = useText();
  const titles = metricTitles(t);
  const anchor =
    selectedJob.status === 'completed' ? selectedJob : history.find((row) => row.status === 'completed');
  const [axisChoice, setAxisChoice] = useState<SweepAxis | null>(null);
  const [fixedChoice, setFixedChoice] = useState<number | undefined>(undefined);
  const [metricChoice, setMetricChoice] = useState<SweepMetric | null>(null);

  if (!anchor) {
    return <Notice tone="blue">{t('benchResultsSweepEmpty')}</Notice>;
  }

  const axis = anchor.mode === 'cold' ? 'prompt_len' : (axisChoice ?? defaultSweepAxis(history, anchor));
  const group = buildSweepGroup(history, anchor, axis, fixedChoice);
  const activeMetric =
    metricChoice && group.availableMetrics.includes(metricChoice) ? metricChoice : group.availableMetrics[0];
  const tableMetrics: SweepMetric[] =
    anchor.mode === 'cold'
      ? ['prefill_tps', 'ttft_ms', 'peak_vram_bytes']
      : ['decode_tps', 'per_request_tps', 'ttft_p95_ms', 'tpot_p95_ms', 'peak_vram_bytes'];

  return (
    <div className="stack">
      <div className="bench-result-details">
        <div className="flex wrap">
          <strong>{anchor.model_id}</strong>
          <Badge>{t(benchModeKey[anchor.mode])}</Badge>
          <Badge>{anchor.kv_cache_dtype.toUpperCase()}</Badge>
          {anchor.draft_id && <Badge>{anchor.draft_id}</Badge>}
          {anchor.mtp_depth != null && (
            <Badge>
              {t('benchMtpDepth')} · {num(anchor.mtp_depth)}
            </Badge>
          )}
          {anchor.dflash_block_size != null && (
            <Badge>
              {t('benchDflashBlock')} · {num(anchor.dflash_block_size)}
            </Badge>
          )}
        </div>
      </div>

      <div className="bench-sweep-controls">
        {anchor.mode !== 'cold' && (
          <Segments
            label={t('benchResultsSweepAxis')}
            value={group.axis}
            options={[
              ['batch_size', t('benchResultsByBatch')],
              ['prompt_len', t('benchResultsByContext')],
            ]}
            onChange={(next) => {
              setAxisChoice(next);
              setFixedChoice(undefined);
            }}
          />
        )}
        {group.fixedChoices.length > 1 ? (
          <label className="bench-sweep-fixed">
            {t(
              group.fixedKey === 'prompt_len'
                ? 'benchResultsSweepFixedContext'
                : 'benchResultsSweepFixedBatch',
            )}
            <select value={group.fixedValue} onChange={(event) => setFixedChoice(Number(event.target.value))}>
              {group.fixedChoices.map((value) => (
                <option key={value} value={value}>
                  {group.fixedKey === 'prompt_len' ? num(value) : value}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <span className="caption">
            {t(
              group.fixedKey === 'prompt_len'
                ? 'benchResultsSweepFixedContext'
                : 'benchResultsSweepFixedBatch',
            )}{' '}
            · {num(group.fixedValue)}
          </span>
        )}
      </div>

      {group.points.length < 2 && <Notice tone="blue">{t('benchResultsSweepFew')}</Notice>}

      {activeMetric && (
        <div className="bench-sweep-chart-card">
          <div className="spread wrap">
            <strong>{titles[activeMetric]}</strong>
            {group.availableMetrics.length > 1 && (
              <Segments
                label={t('benchResultsSweepMetric')}
                value={activeMetric}
                options={group.availableMetrics.map((key) => [key, titles[key]] as const)}
                onChange={setMetricChoice}
              />
            )}
          </div>
          <SweepChart
            group={group}
            metric={activeMetric}
            metricLabel={titles[activeMetric]}
            selectedId={selectedJob.id}
            onSelect={onInspect}
          />
        </div>
      )}

      <div className="bench-sweep-table-wrap">
        <table className="bench-result-table bench-sweep-table" aria-label={t('benchResultsSweep')}>
          <thead>
            <tr>
              <th scope="col">{t(group.axis === 'batch_size' ? 'benchBatch' : 'benchContext')}</th>
              {tableMetrics.map((key) => (
                <th key={key} scope="col">
                  {titles[key]}
                </th>
              ))}
              <th scope="col">{t('benchResultsSelected')}</th>
            </tr>
          </thead>
          <tbody>
            {group.points.map((point) => {
              const isSelected = point.job.id === selectedJob.id;
              return (
                <tr key={point.axisValue} className={isSelected ? 'is-selected' : undefined}>
                  <th scope="row">{num(point.axisValue)}</th>
                  {tableMetrics.map((key) => (
                    <td key={key}>{reading(key, point.job.metrics[key])}</td>
                  ))}
                  <td>
                    <button type="button" className="button small" onClick={() => onInspect(point.job.id)}>
                      {t('benchResultsSweepInspect')} #{point.job.id.slice(0, 6)}
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="caption">{t('benchResultsSweepNote')}</p>
    </div>
  );
}

function ExportRun({ job }: { job: BenchJob }) {
  const t = useText();
  return (
    <div className="flex wrap" role="group" aria-label={t('benchResultsExport')}>
      <span className="caption flex">
        <Download size={14} aria-hidden />
        {t('benchResultsExport')}
      </span>
      {(['json', 'csv', 'md'] as const).map((fmt) => (
        <a
          key={fmt}
          className={'button small bench-export-' + fmt}
          href={'/api/benchmarks/' + encodeURIComponent(job.id) + '/export?format=' + fmt}
          download
        >
          {fmt === 'md' ? 'Markdown' : fmt.toUpperCase()}
        </a>
      ))}
    </div>
  );
}

export function BenchmarkResults({ history }: { history: BenchJob[] }) {
  const t = useText();
  const [selected, setSelected] = useState<string>();
  const [base, setBase] = useState<string>();
  const [view, setView] = useState<'single' | 'sweep'>('single');
  const job = history.find((row) => row.id === selected) ?? history[0];
  const matches = job ? history.filter((row) => canCompareRuns(job, row)) : [];
  const baseline = job
    ? matches.find((row) => (base === undefined ? row.started_at_ms < job.started_at_ms : row.id === base))
    : undefined;
  function option(item: BenchJob) {
    return (
      <option key={item.id} value={item.id}>
        {clock(item.started_at_ms, true)} · {item.model_id} · {t(benchModeKey[item.mode])} ·{' '}
        {num(item.batch_size)} × {num(item.prompt_len)} · {t(benchStatusKey[item.status])} · #
        {item.id.slice(0, 8)}
      </option>
    );
  }
  return (
    <Panel
      className="bench-results"
      title={t('benchResultsTitle')}
      icon={History}
      action={
        job && (
          <div className="flex wrap">
            <Segments
              label={t('benchResultsTitle')}
              value={view}
              options={[
                ['single', t('benchResultsSingle')],
                ['sweep', t('benchResultsSweep')],
              ]}
              onChange={setView}
            />
            {view === 'single' && job.error !== 'storage_error' && <ExportRun job={job} />}
          </div>
        )
      }
    >
      {job ? (
        view === 'sweep' ? (
          <SweepView
            key={job.id}
            history={history}
            selectedJob={job}
            onInspect={(id) => {
              setSelected(id);
              setBase(undefined);
              setView('single');
            }}
          />
        ) : (
          <div className="stack">
            <div className="field-grid">
              <label className="field">
                {t('benchResultsSelected')}
                <select
                  className="bench-result-run"
                  value={job.id}
                  onChange={(event) => {
                    setSelected(event.target.value);
                    setBase(undefined);
                  }}
                >
                  {history.map(option)}
                </select>
              </label>
              <label className="field">
                {t('benchResultsBaseline')}
                <select
                  className="bench-result-baseline"
                  disabled={!matches.length}
                  value={baseline?.id ?? ''}
                  onChange={(event) => setBase(event.target.value)}
                >
                  <option value="">{t(matches.length ? 'benchResultsNone' : 'benchResultsNoMatch')}</option>
                  {matches.map(option)}
                </select>
              </label>
            </div>
            <Conditions job={job} baseline={baseline} />
            {job.error && <Notice tone="red">{benchError(t, job.error)}</Notice>}
            {baseline && (!job.gpu || !job.driver) && <Notice>{t('benchResultsMissingHardware')}</Notice>}
            {job.status === 'completed' && <Measurements job={job} baseline={baseline} />}
            <p className="caption">{t('benchResultsMatch')}</p>
          </div>
        )
      ) : (
        <Empty icon={History} title={t('benchResultsEmpty')} />
      )}
    </Panel>
  );
}
