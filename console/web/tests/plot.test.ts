import { describe, expect, it } from 'vitest';
import {
  chartRequestHref,
  eventIcons,
  groupMarkers,
  rate,
  selectionPopoverStyle,
  toggleSeries,
} from '../src/components/Chart';
import { initialFilter, parseFilter } from '../src/history';
import type { Sample } from '../src/types';

const range = { start_ms: 1_000, end_ms: 2_000 };

describe('request links from charts', () => {
  const filter = { ...initialFilter, model_id: 'A + B', run_id: 'a&b', source: 'prometheus' as const };

  it.each(['ttft_ms', 'tpot_ms'])('selects requests completed in the dragged %s interval', (key) => {
    const link = chartRequestHref(filter, [{ key: 'decode_tps' }, { key }], range);
    const [route, params] = link.split('?');
    expect(route).toBe('#/requests');
    expect(new URLSearchParams(params).getAll('time_mode')).toEqual(['end']);
    expect(parseFilter(link)).toEqual({ ...filter, source: 'sqlite', period: 'custom', range });
  });

  it('keeps the rolling period for requests overlapping the scheduling chart', () => {
    const link = chartRequestHref(filter, [{ key: 'scheduler_waiting_requests' }]);
    expect(new URLSearchParams(link.split('?')[1]).get('time_mode')).toBe('overlap');
    expect(parseFilter(link)).toEqual({ ...filter, source: 'sqlite' });
  });

  it('allows a chart to override the time mode while preserving a fixed interval', () => {
    const fixed = { ...initialFilter, period: 'custom' as const, range };
    const link = chartRequestHref(fixed, [{ key: 'ttft_ms' }], undefined, 'overlap');
    expect(new URLSearchParams(link.split('?')[1]).getAll('time_mode')).toEqual(['overlap']);
    expect(parseFilter(link)).toEqual(fixed);
  });
});

describe('chart event markers', () => {
  it('orders visible events including both interval edges without changing the input', () => {
    const events = [2_001, 2_000, 1_000, 999].map((ts) => ({ ts }));
    expect(groupMarkers(events, range, 240)).toEqual([[{ ts: 1_000 }], [{ ts: 2_000 }]]);
    expect(events.map((event) => event.ts)).toEqual([2_001, 2_000, 1_000, 999]);
  });

  it('combines markers less than 24 pixels apart and separates them as the plot widens', () => {
    const first = { ts: 1_100, id: 'cache' };
    const second = { ts: 1_100, id: 'config' };
    const third = { ts: 1_200, id: 'model' };
    const events = [third, first, second];
    expect(groupMarkers(events, range, 230)).toEqual([[first, second, third]]);
    expect(groupMarkers(events, range, 240)).toEqual([[first, second], [third]]);
    expect(groupMarkers([], range, 240)).toEqual([]);
  });

  it('registers an icon for benchmark timeline markers', () => {
    expect(eventIcons.benchmark).toBeDefined();
  });
});

describe('interactive chart legend and selection popover', () => {
  it('toggles series visibility while keeping at least one series visible', () => {
    const keys = ['errors', 'rejected', 'cancelled'];
    const hideOne = toggleSeries(new Set(), 'cancelled', keys);
    expect([...hideOne]).toEqual(['cancelled']);

    const hideTwo = toggleSeries(hideOne, 'rejected', keys);
    expect([...hideTwo]).toEqual(['cancelled', 'rejected']);

    // Refuses to hide the final remaining visible series.
    const keepLast = toggleSeries(hideTwo, 'errors', keys);
    expect([...keepLast]).toEqual(['cancelled', 'rejected']);

    // Always allows toggling a hidden series back on.
    const restore = toggleSeries(keepLast, 'cancelled', keys);
    expect([...restore]).toEqual(['rejected']);

    // Single-series chart keeps its sole series visible.
    expect([...toggleSeries(new Set(), 'power', ['power'])]).toEqual([]);
  });

  it('clamps selection popover placement within the plot bounds', () => {
    expect(selectionPopoverStyle(10, 60, 500)).toEqual({ left: 10 });
    expect(selectionPopoverStyle(200, 300, 500)).toEqual({ left: 250, transform: 'translateX(-50%)' });
    expect(selectionPopoverStyle(420, 490, 500)).toEqual({ right: 10 });
    expect(selectionPopoverStyle(0, 4, 500)).toEqual({ left: 8 });
  });

  it('reads optional cancelled rate cleanly', () => {
    const line = rate('cancelled', 'Cancelled', 'violet');
    const base: Sample = {
      ts: 1000,
      run_id: 'r1',
      model_id: 'Qwen4',
      metrics: {},
      gpu: null,
      rates: {
        prefill_tps: null,
        decode_tps: null,
        ttft_ms: null,
        tpot_ms: null,
        watermark_deferrals: null,
        errors: null,
        rejected: null,
        mtp_accept_rate: null,
        dflash_accept_rate: null,
        prefix_hit_rate: null,
      },
    };
    expect(line.value(base)).toBeNull();
    expect(line.value({ ...base, rates: { ...base.rates, cancelled: 3 } })).toBe(3);
  });
});
