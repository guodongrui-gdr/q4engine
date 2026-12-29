import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, TooltipComponent } from 'echarts/components';
import { SVGRenderer } from 'echarts/renderers';
import { ChartLine, MoveHorizontal } from 'lucide-react';
import { clock, known, metric, num } from '../format';
import { href, visibleRange, type Historical, type Range } from '../history';
import { useText } from '../i18n';
import type { NumberValue, Sample, Rates } from '../types';
import { Empty, Label, Panel, TextLink } from './UI';
import { HistoryMeta } from './Range';
import './charts.css';

use([LineChart, GridComponent, TooltipComponent, SVGRenderer]);

export interface Line {
  key: string;
  title: string;
  color: string;
  value: (point: Sample, prev?: Sample) => NumberValue;
}

export function rate(key: keyof Rates, title: string, color: string, scale = 1): Line {
  return { key, title, color, value: (p) => (known(p.rates[key]) ? p.rates[key]! * scale : null) };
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

function draw(
  chart: ECharts,
  data: ReturnType<typeof chartPoints>,
  lines: Line[],
  unit: string,
  range: Range,
  dual: boolean,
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
  const option: EChartsCoreOption = {
    animation: false,
    grid: { top: 12, right: dual ? 47 : 9, bottom: 28, left: 47, outerBoundsMode: 'none' },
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
      valueFormatter: (v: number) =>
        known(v) ? num(v, Math.abs(v) < 0.1 ? 5 : 2) + (unit ? ' ' + unit : '') : '—',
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
    yAxis: (dual ? [0, 1] : [0]).map((i) => ({
      type: 'value',
      position: i === 0 ? 'left' : 'right',
      min: 0,
      max: unit === '%' ? 100 : undefined,
      minInterval: ['ms', 'tok/s', '%'].includes(unit) ? undefined : 1,
      splitNumber: 4,
      splitLine: { show: i === 0, lineStyle: { type: 'dashed', color: token('line') } },
      axisLabel: {
        ...axisLabel,
        formatter: axisNumber,
        color: dual ? token(lines[i].color) : token('muted'),
      },
    })),
    series: lines.map((line, i) => {
      const color = token(line.color);
      const values = data[i];
      return {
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
      };
    }),
  };
  chart.setOption(option, { notMerge: true, lazyUpdate: true });
}

export function Plot({
  history: h,
  lines,
  unit,
  dual = false,
  height = 210,
}: {
  history: Historical;
  lines: Line[];
  unit: string;
  dual?: boolean;
  height?: number;
}) {
  const t = useText();
  const container = useRef<HTMLDivElement>(null);
  const chart = useRef<ECharts | null>(null);
  const [colors, setColors] = useState(0);
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const data = useMemo(() => chartPoints(h.points, lines), [h.points, lines]);
  const range = useMemo(
    () => visibleRange(h.range, h.points, h.filter.period === 'custom'),
    [h.range, h.points, h.filter.period],
  );
  const hasData = data.some((series) => series.some((p) => known(p[1])));
  useEffect(() => {
    const el = container.current!;
    const instance = init(el, null, { renderer: 'svg' });
    chart.current = instance;
    const resize = new ResizeObserver(() => {
      instance.resize();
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
  useEffect(() => {
    if (chart.current) draw(chart.current, data, lines, unit, range, dual);
  }, [data, lines, unit, range, dual, colors]);

  function x(e: ReactPointerEvent<HTMLDivElement>) {
    return e.clientX - e.currentTarget.getBoundingClientRect().left;
  }
  function select(e: ReactPointerEvent<HTMLDivElement>) {
    const instance = chart.current;
    setDrag(null);
    if (!drag || !instance || Math.abs(x(e) - drag[0]) < 6) return;
    const times = [drag[0], x(e)]
      .map((px) => {
        const ts = Number(instance.convertFromPixel({ xAxisIndex: 0 }, px));
        return Math.max(range.start_ms, Math.min(range.end_ms, Math.round(ts)));
      })
      .sort((a, b) => a - b);
    if (times[1] > times[0])
      location.hash = href('requests', h.filter, { start_ms: times[0], end_ms: times[1] });
  }
  return (
    <>
      <div className="chart-labels">
        <span className="mono">{unit}</span>
        {lines.map((line) => (
          <Label key={line.key} color={'var(--' + line.color + ')'}>
            {line.title}
          </Label>
        ))}
      </div>
      <div
        className="plot"
        style={{ height }}
        role="img"
        aria-label={lines.map(({ title }) => title).join(' · ') + ' (' + unit + ')'}
        onPointerDown={(e) => {
          if (e.pointerType !== 'touch' && e.button === 0) {
            e.currentTarget.setPointerCapture(e.pointerId);
            setDrag([x(e), x(e)]);
          }
        }}
        onPointerMove={(e) => {
          if (drag) setDrag([drag[0], x(e)]);
        }}
        onPointerCancel={() => setDrag(null)}
        onPointerUp={select}
      >
        <div ref={container} className="plot-canvas" />
        {!hasData && (
          <Empty icon={ChartLine} title={h.result.isPending ? t('loadingHistory') : t('noHistory')} />
        )}
        {drag && (
          <div
            className="plot-range"
            style={{ left: Math.min(...drag), width: Math.abs(drag[1] - drag[0]) }}
          />
        )}
      </div>
      <footer className="chart-foot">
        <HistoryMeta history={h} visible={range} />
        <span className="plot-tip">
          <MoveHorizontal size={14} />
          {t('chartSelect')}
        </span>
      </footer>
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
}: {
  title: string;
  history: Historical;
  lines: Line[];
  unit: string;
  dual?: boolean;
  sub?: string;
}) {
  const t = useText();
  return (
    <Panel
      title={title}
      sub={sub}
      className="chart-panel"
      action={<TextLink href={href('requests', history.filter)}>{t('seeRequests')}</TextLink>}
    >
      <Plot history={history} lines={lines} unit={unit} dual={dual} />
    </Panel>
  );
}
