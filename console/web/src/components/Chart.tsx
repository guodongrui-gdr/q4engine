import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, TooltipComponent } from 'echarts/components';
import { SVGRenderer } from 'echarts/renderers';
import {
  ArrowUpRight,
  Boxes,
  ChartLine,
  Database,
  FlaskConical,
  MoveHorizontal,
  SlidersHorizontal,
  TriangleAlert,
  X,
  ZoomIn,
  type LucideIcon,
} from 'lucide-react';
import { clock, exactTime, known, metric, num } from '../format';
import { useEvents, useEventTitle, type Operation } from '../events';
import { href, visibleRange, type Filter, type Historical, type Range } from '../history';
import { useText } from '../i18n';
import type { NumberValue, Sample, Rates } from '../types';
import { Empty, Panel, TextLink } from './UI';
import { HistoryMeta } from './Range';
import { EventDetails } from './Events';
import './charts.css';

use([LineChart, GridComponent, TooltipComponent, SVGRenderer]);

export interface Line {
  key: string;
  title: string;
  color: string;
  unit?: string;
  value: (point: Sample, prev?: Sample) => NumberValue;
}

type TimeMode = 'end' | 'overlap';
export const eventIcons: Record<Operation['kind'], LucideIcon> = {
  model: Boxes,
  cache: Database,
  config: SlidersHorizontal,
  alert: TriangleAlert,
  benchmark: FlaskConical,
};
const grid = (dual: boolean) => ({ top: 26, right: dual ? 47 : 14, bottom: 28, left: 47 });

export function toggleSeries(hidden: ReadonlySet<string>, key: string, keys: readonly string[]): Set<string> {
  const next = new Set(hidden);
  if (next.has(key)) {
    next.delete(key);
    return next;
  }
  const visibleCount = keys.filter((k) => !next.has(k)).length;
  if (visibleCount <= 1) return next;
  next.add(key);
  return next;
}

export function selectionPopoverStyle(left: number, right: number, width: number): CSSProperties {
  const center = (left + right) / 2;
  if (width <= 0 || center < 130) return { left: Math.max(8, Math.round(left)) };
  if (width - center < 130) return { right: Math.max(8, Math.round(width - right)) };
  return { left: Math.round(center), transform: 'translateX(-50%)' };
}

export function chartRequestHref(
  filter: Filter,
  lines: Pick<Line, 'key'>[],
  range?: Range,
  timeMode?: TimeMode,
) {
  const latency = lines.some(({ key }) => key === 'ttft_ms' || key === 'tpot_ms');
  const path = href('requests', filter, range);
  return path + (path.includes('?') ? '&' : '?') + 'time_mode=' + (timeMode ?? (latency ? 'end' : 'overlap'));
}

export function groupMarkers<T extends { ts: number }>(events: T[], range: Range, width: number): T[][] {
  const groups: T[][] = [];
  const { start_ms, end_ms } = range;
  const visible = events.filter(({ ts }) => ts >= start_ms && ts <= end_ms).sort((a, b) => a.ts - b.ts);
  for (const event of visible) {
    const previous = groups.at(-1);
    if (previous && (event.ts - previous[0].ts) * width < 24 * (end_ms - start_ms)) {
      previous.push(event);
    } else groups.push([event]);
  }
  return groups;
}

// Use timestamps rather than series indices. A missing latency or GPU sample
// must not move the crosshair to a different point on the other charts.
interface CursorGroup {
  peers: Set<ECharts>;
  owner?: ECharts;
  ts?: number;
}

const cursorGroups = new WeakMap<Filter, CursorGroup>();
function showCursor(chart: ECharts, ts?: number) {
  const x = known(ts) ? chart.convertToPixel({ xAxisIndex: 0 }, ts) : undefined;
  chart.dispatchAction(
    known(x)
      ? { type: 'updateAxisPointer', x, y: chart.getHeight() / 2 }
      : { type: 'updateAxisPointer', currTrigger: 'leave' },
    { silent: true },
  );
}

function linkCursors(chart: ECharts, filter: Filter) {
  const group: CursorGroup = cursorGroups.get(filter) ?? { peers: new Set() };
  cursorGroups.set(filter, group);
  group.peers.add(chart);
  let frame = 0;
  function sync(event: unknown) {
    const { axesInfo } = event as { axesInfo?: { axisDim: string; value: number }[] };
    group.ts = axesInfo?.find((axis) => axis.axisDim === 'x')?.value;
    group.owner = chart;
    if (frame || group.peers.size < 2) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (group.owner !== chart) return;
      for (const target of group.peers) if (target !== chart) showCursor(target, group.ts);
    });
  }
  chart.on('updateAxisPointer', sync);
  return () => {
    cancelAnimationFrame(frame);
    group.peers.delete(chart);
    if (group.owner === chart) {
      group.owner = undefined;
      group.ts = undefined;
    }
    if (!chart.isDisposed()) chart.off('updateAxisPointer', sync);
  };
}

export function rate(key: keyof Rates, title: string, color: string, scale = 1): Line {
  return {
    key,
    title,
    color,
    value: (p) => {
      const value = p.rates[key];
      return known(value) ? value * scale : null;
    },
  };
}

export function gauge(key: string, title: string, color: string, counter = false): Line {
  return {
    key,
    title,
    color,
    value: (p, prev) => {
      const n = metric(p, key);
      if (!counter) return n;
      const prior = prev && metric(prev, key);
      return known(n) && known(prior) && n >= prior ? n - prior : null;
    },
  };
}

export function chartPoints(points: Sample[], lines: Line[]) {
  const series = lines.map(() => [] as [number, NumberValue][]);
  const intervals = points
    .slice(1)
    .map((p, i) => p.ts - points[i].ts)
    .sort((a, b) => a - b);
  const cadence = intervals[Math.floor((intervals.length - 1) / 2)] ?? 2000;
  let prev: Sample | undefined;
  points.forEach((p) => {
    if (
      prev &&
      (prev.run_id !== p.run_id ||
        p.ts - prev.ts > 2.5 * cadence ||
        (known(prev.rates.decode_tps) && !known(p.rates.decode_tps)))
    ) {
      const boundary = (p.ts + prev.ts) / 2;
      series.forEach((s) => s.push([boundary, null]));
      prev = undefined;
    }
    lines.forEach((l, i) => series[i].push([p.ts, l.value(p, prev)]));
    prev = p;
  });
  return series;
}

function axisNumber(value: number) {
  const n = Math.abs(value);
  if (n > 0 && n < 0.01) return num(value, 5);
  if (n >= 1e9) return num(value / 1e9, 1) + 'G';
  if (n >= 1e6) return num(value / 1e6, 1) + 'M';
  if (n >= 1e3) return num(value / 1e3, 1) + 'k';
  return num(value, 2);
}

function formatTooltipValue(value: number, unit: string) {
  return known(value) ? num(value, Math.abs(value) < 0.1 ? 5 : 2) + (unit ? ' ' + unit : '') : '—';
}

function draw(
  chart: ECharts,
  data: ReturnType<typeof chartPoints>,
  lines: Line[],
  unit: string,
  range: Range,
  dual: boolean,
  hidden: ReadonlySet<string>,
  cursor?: number,
) {
  const style = getComputedStyle(document.documentElement);
  const token = (variable: string) => style.getPropertyValue('--' + variable).trim();
  const axisLabel = {
    color: token('muted'),
    fontSize: 10,
    fontFamily: 'Geist Mono, monospace',
    hideOverlap: true,
  };
  const long = range.end_ms - range.start_ms >= 86400_000;
  const wide = chart.getWidth() >= 480;
  const leftHidden = dual && lines[0] ? hidden.has(lines[0].key) : false;
  const option: EChartsCoreOption = {
    animation: false,
    grid: { ...grid(dual), outerBoundsMode: 'none' },
    tooltip: {
      trigger: 'axis',
      renderMode: 'richText',
      confine: true,
      textStyle: { color: token('text'), fontFamily: 'Inter, sans-serif', fontSize: 12 },
      padding: [10, 12],
      borderColor: token('strong-line'),
      borderWidth: 1,
      backgroundColor: token('raised'),
      axisPointer: {
        type: 'line',
        lineStyle: { color: token('muted'), type: 'dashed' },
        label: { formatter: (p: { value: number }) => clock(p.value, true) },
      },
      valueFormatter: (v: number) => formatTooltipValue(v, unit),
    },
    xAxis: {
      type: 'time',
      min: range.start_ms,
      max: range.end_ms,
      boundaryGap: false,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: token('line') } },
      splitNumber: wide ? 6 : 3,
      axisLabel: {
        ...axisLabel,
        margin: 12,
        formatter: (v: number) => clock(v, long, range.end_ms - range.start_ms < 300000),
      },
    },
    yAxis: (dual ? [0, 1] : [0]).map((i) => {
      const axisLine = lines[i];
      const axisUnit = dual && axisLine?.unit ? axisLine.unit : unit;
      const axisHidden = dual && axisLine ? hidden.has(axisLine.key) : false;
      return {
        type: 'value',
        position: i === 0 ? 'left' : 'right',
        min: 0,
        max: axisUnit === '%' ? 100 : undefined,
        minInterval: ['ms', 'tok/s', '%', 'GiB', 'W', '°C', 'MHz'].includes(axisUnit) ? undefined : 1,
        splitNumber: 4,
        splitLine: {
          show: dual ? (leftHidden ? i === 1 : i === 0) : i === 0,
          lineStyle: { type: 'dashed', color: token('line') },
        },
        axisLabel: {
          ...axisLabel,
          show: !axisHidden,
          formatter: axisNumber,
          color: dual && axisLine ? token(axisLine.color) : token('muted'),
        },
      };
    }),
    series: lines.flatMap((line, i) => {
      if (hidden.has(line.key)) return [];
      const color = token(line.color);
      const values = data[i];
      const seriesUnit = line.unit ?? unit;
      return [
        {
          type: 'line',
          name: line.title,
          data: values,
          yAxisIndex: dual ? i : 0,
          connectNulls: false,
          showSymbol: true,
          symbol: 'circle',
          symbolSize: (_value: unknown, p: { dataIndex: number }) =>
            !known(values[p.dataIndex - 1]?.[1]) && !known(values[p.dataIndex + 1]?.[1]) ? 5 : 0,
          itemStyle: { color },
          lineStyle: { color, width: 1.85 },
          emphasis: { scale: 4 },
          tooltip: {
            valueFormatter: (v: number) => formatTooltipValue(v, seriesUnit),
          },
          areaStyle: {
            color: {
              type: 'linear',
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: color + '2e' },
                { offset: 1, color: color + '01' },
              ],
            },
          },
        },
      ];
    }),
  };
  // ECharts otherwise retains the old data index while live samples scroll.
  const pinned = known(cursor) && cursor >= range.start_ms && cursor <= range.end_ms;
  chart.setOption(option, { notMerge: true, lazyUpdate: !pinned });
  if (pinned) showCursor(chart, cursor);
}

interface PendingSelection {
  range: Range;
  left: number;
  right: number;
}

export function Plot({
  history: h,
  lines,
  unit,
  dual = false,
  height = 210,
  timeMode,
}: {
  history: Historical;
  lines: Line[];
  unit: string;
  dual?: boolean;
  height?: number;
  timeMode?: TimeMode;
}) {
  const t = useText();
  const container = useRef<HTMLDivElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const chart = useRef<ECharts | null>(null);
  const [colors, setColors] = useState(0);
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const [pending, setPending] = useState<PendingSelection | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(() => new Set());
  const [plotWidth, setPlotWidth] = useState(0);
  const [selected, setSelected] = useState<Operation[] | null>(null);
  const events = useEvents(h);
  const eventTitle = useEventTitle();
  const { left, right, bottom } = grid(dual);
  const lineKeys = useMemo(() => lines.map((line) => line.key), [lines]);
  const effectiveHidden = useMemo(() => {
    const active = new Set([...hidden].filter((key) => lineKeys.includes(key)));
    return active.size >= lineKeys.length ? new Set<string>() : active;
  }, [hidden, lineKeys]);
  const data = useMemo(() => chartPoints(h.points, lines), [h.points, lines]);
  const range = useMemo(
    () => visibleRange(h.range, h.points, h.filter.period === 'custom'),
    [h.range, h.points, h.filter.period],
  );
  const hasData = data.some(
    (series, i) => !effectiveHidden.has(lines[i].key) && series.some((p) => known(p[1])),
  );
  const markers = useMemo(
    () => groupMarkers(events.data?.items ?? [], range, plotWidth - left - right),
    [events.data, range, plotWidth, left, right],
  );
  useEffect(() => {
    const el = container.current!;
    const instance = init(el, null, { renderer: 'svg' });
    chart.current = instance;
    const resize = new ResizeObserver(() => {
      instance.resize();
      setPlotWidth(instance.getWidth());
    });
    resize.observe(el);
    const theme = new MutationObserver(() => setColors((n) => n + 1));
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      resize.disconnect();
      theme.disconnect();
      instance.dispose();
      chart.current = null;
    };
  }, []);
  useEffect(() => linkCursors(chart.current!, h.filter), [h.filter]);
  useEffect(() => {
    setPending(null);
  }, [h.filter]);
  useEffect(() => {
    if (!pending) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPending(null);
    };
    const onPointerDown = (e: PointerEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setPending(null);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, [pending]);
  useEffect(() => {
    if (chart.current)
      draw(chart.current, data, lines, unit, range, dual, effectiveHidden, cursorGroups.get(h.filter)?.ts);
  }, [data, lines, unit, range, dual, effectiveHidden, colors, h.filter]);

  function x(e: ReactPointerEvent<HTMLDivElement>) {
    return e.clientX - e.currentTarget.getBoundingClientRect().left;
  }
  function select(e: ReactPointerEvent<HTMLDivElement>) {
    const instance = chart.current;
    setDrag(null);
    if (!drag || !instance || Math.abs(x(e) - drag[0]) < 6) return;
    const endX = x(e);
    const times = [drag[0], endX]
      .map((px) => {
        const ts = Number(instance.convertFromPixel({ xAxisIndex: 0 }, px));
        return Math.max(range.start_ms, Math.min(range.end_ms, Math.round(ts)));
      })
      .sort((a, b) => a - b);
    if (times[1] > times[0]) {
      setPending({
        range: { start_ms: times[0], end_ms: times[1] },
        left: Math.min(drag[0], endX),
        right: Math.max(drag[0], endX),
      });
    }
  }
  const selection = drag
    ? { left: Math.min(drag[0], drag[1]), width: Math.abs(drag[1] - drag[0]) }
    : pending
      ? { left: pending.left, width: Math.max(2, pending.right - pending.left) }
      : null;
  const longRange = pending ? pending.range.end_ms - pending.range.start_ms >= 86_400_000 : false;
  return (
    <>
      <div className="chart-labels">
        <span className="mono">{unit}</span>
        {lines.map((line) => {
          const isHidden = effectiveHidden.has(line.key);
          return (
            <button
              key={line.key}
              type="button"
              className={'legend legend-toggle' + (isHidden ? ' is-hidden' : '')}
              aria-pressed={!isHidden}
              aria-label={t('chartToggleSeries', { name: line.title })}
              onClick={() => setHidden((prev) => toggleSeries(prev, line.key, lineKeys))}
            >
              <i style={{ backgroundColor: 'var(--' + line.color + ')' }} />
              <span>{line.title}</span>
            </button>
          );
        })}
      </div>
      <div className="plot-wrap">
        <div
          className="plot"
          style={{ height }}
          onPointerDown={(e) => {
            if (e.pointerType !== 'touch' && e.button === 0) {
              e.currentTarget.setPointerCapture(e.pointerId);
              setPending(null);
              setDrag([x(e), x(e)]);
            }
          }}
          onPointerMove={(e) => {
            if (drag) setDrag([drag[0], x(e)]);
          }}
          onPointerCancel={() => setDrag(null)}
          onPointerUp={select}
        >
          <div
            ref={container}
            className="plot-canvas"
            role="img"
            aria-label={lines.map(({ title }) => title).join(' · ') + ' (' + unit + ')'}
          />
          {!hasData && (
            <Empty icon={ChartLine} title={h.result.isPending ? t('loadingHistory') : t('noHistory')} />
          )}
          {markers.length > 0 && (
            <div
              className="plot-events"
              style={{ left, right, bottom }}
              role="group"
              aria-label={t('eventHistory')}
            >
              {markers.map((group) => {
                const event = group[0];
                const Icon = eventIcons[event.kind];
                const label =
                  group.length === 1 ? eventTitle(event) : t('chartEventGroup', { n: group.length });
                const title = exactTime(event.ts) + ' · ' + label;
                return (
                  <div
                    key={event.id}
                    className={'plot-event ' + (group.length === 1 ? event.kind : 'multiple')}
                    style={{
                      left: ((event.ts - range.start_ms) / (range.end_ms - range.start_ms)) * 100 + '%',
                    }}
                  >
                    <button
                      type="button"
                      title={title}
                      aria-label={title}
                      aria-haspopup="dialog"
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={() => setSelected(group)}
                    >
                      {group.length === 1 ? <Icon size={13} /> : num(group.length)}
                    </button>
                  </div>
                );
              })}
            </div>
          )}
          {selection && (
            <div className="plot-range" style={{ left: selection.left, width: selection.width }} />
          )}
        </div>
        {pending && (
          <div
            ref={popoverRef}
            className="plot-selection-bar"
            role="toolbar"
            aria-label={t('chartSelectionActions')}
            style={selectionPopoverStyle(pending.left, pending.right, plotWidth)}
            onPointerDown={(e) => e.stopPropagation()}
          >
            <span className="mono plot-selection-span">
              {clock(pending.range.start_ms, longRange)} – {clock(pending.range.end_ms, longRange)}
            </span>
            <button
              type="button"
              className="button small primary"
              onClick={() => {
                const nextRange = pending.range;
                setPending(null);
                h.setFilter({ period: 'custom', range: nextRange });
              }}
            >
              <ZoomIn size={13} />
              {t('chartZoomIn')}
            </button>
            <a
              className="button small"
              href={chartRequestHref(h.filter, lines, pending.range, timeMode)}
              onClick={() => setPending(null)}
            >
              <ArrowUpRight size={13} />
              {t('seeRequests')}
            </a>
            <button
              type="button"
              className="icon-button plot-selection-close"
              aria-label={t('close')}
              title={t('close')}
              onClick={() => setPending(null)}
            >
              <X size={14} />
            </button>
          </div>
        )}
      </div>
      <footer className="chart-foot">
        <HistoryMeta history={h} visible={range} />
        {events.error && <span className="caption amber">{t('chartEventsUnavailable')}</span>}
        {events.data && events.data.total > events.data.items.length && (
          <span className="caption">{t('chartRecentOnly', { n: events.data.items.length })}</span>
        )}
        <span className="plot-tip">
          <MoveHorizontal size={14} />
          {t('chartSelectAction')}
        </span>
      </footer>
      {selected && <EventDetails event={selected[0]} events={selected} onClose={() => setSelected(null)} />}
    </>
  );
}

export function Chart({
  title,
  history,
  lines,
  unit,
  dual,
  sub,
  timeMode,
}: {
  title: string;
  history: Historical;
  lines: Line[];
  unit: string;
  dual?: boolean;
  sub?: string;
  timeMode?: TimeMode;
}) {
  const t = useText();
  return (
    <Panel
      title={title}
      sub={sub}
      className="chart-panel"
      action={
        <TextLink href={chartRequestHref(history.filter, lines, undefined, timeMode)}>
          {t('seeRequests')}
        </TextLink>
      }
    >
      <Plot history={history} lines={lines} unit={unit} dual={dual} timeMode={timeMode} />
    </Panel>
  );
}
