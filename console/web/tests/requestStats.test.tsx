import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RequestSummary } from '../src/components/RequestStatistics';
import { initialFilter, parseFilter } from '../src/history';
import {
  isActive,
  isIssuePhase,
  parseRequestFilters,
  phaseChoices,
  requestExportHref,
  requestHref,
} from '../src/requestFilters';
import { statsLink, statsPath, statsRefetchInterval, type Stats } from '../src/requestStats';

const filter = {
  ...initialFilter,
  model_id: 'Qwen + Muse',
  run_id: 'a&b',
  source: 'prometheus' as const,
};
const empty = { count: 0, avg: null, p50: null, p95: null, p99: null };
const current: Stats = {
  start_ms: 2000,
  end_ms: 2999,
  total: 25,
  completed: 20,
  cancelled: 2,
  failed: 1,
  rejected: 2,
  timeout: 0,
  lost: 0,
  unknown: 0,
  ttft_ms: { count: 20, avg: 21.5, p50: 20, p95: 40, p99: 55 },
  tpot_ms: empty,
  decode_tok_s: empty,
  queue_wait_ms: empty,
  prefill_wait_ms: empty,
  prefill_ms: empty,
  queue_count: 0,
  queue_ratio: null,
};
const previous: Stats = {
  ...current,
  start_ms: 1000,
  end_ms: 1999,
  ttft_ms: { ...current.ttft_ms, p95: 32 },
};

describe('request statistics', () => {
  it('uses the observed time range and the same model and run when opening details', () => {
    expect(statsPath(filter, current)).toEqual(
      'requests/stats?start_ms=2000&end_ms=2999&model_id=Qwen+%2B+Muse&run_id=a%26b',
    );
    const link = statsLink(filter, current, 'completed', 'ttft_ms');
    expect(parseFilter(link)).toEqual({
      ...filter,
      source: 'sqlite',
      period: 'custom',
      range: { start_ms: 2000, end_ms: 2999 },
    });
    expect(parseRequestFilters(link)).toMatchObject({
      mode: 'end',
      view: 'completion',
      sort: 'ttft_ms',
      order: 'desc',
      search: { phase: 'completed' },
    });
    expect(parseRequestFilters(statsLink(filter, current, 'completed', 'decode_tok_s')).order).toBe('asc');
    expect(link).not.toContain('p95');
  });
  it.each(['tpot_ms', 'queue_wait_ms', 'prefill_wait_ms', 'prefill_ms'] as const)(
    'opens slow requests ranked by %s',
    (field) => {
      const stats = { current: { ...current, [field]: current.ttft_ms }, previous };
      const html = renderToStaticMarkup(<RequestSummary filter={filter} stats={stats} />);
      expect(html).toContain('sort=' + field);
      expect(parseRequestFilters(statsLink(filter, current, 'completed', field))).toMatchObject({
        mode: 'end',
        sort: field,
        order: 'desc',
      });
    },
  );
  it('reports sample coverage, outcomes, and P95 increases without inventing missing data', () => {
    const html = renderToStaticMarkup(<RequestSummary filter={filter} stats={{ current, previous }} />);
    expect(html).toContain('80%');
    expect(html).toContain('P50');
    expect(html).toContain('P95');
    expect(html).toContain('P99');
    expect(html).toContain('32 ms → 40 ms');
    expect(html).toContain('+25%');
    expect(html).toContain('phase=rejected');
    expect(html).toContain('phase=failed');
    expect(html).toContain('—');
    expect(html).not.toContain('sort=decode_tok_s');
    expect(html).not.toContain('[object Object]');
  });
  it('hides comparisons when known records are missing and does not show false zero rates', () => {
    const limited = { ...current, lost: 3 };
    const html = renderToStaticMarkup(
      <RequestSummary filter={filter} stats={{ current: limited, previous }} />,
    );
    expect(html).toContain('notice amber');
    expect(html).not.toContain('+25%');
    const none = { ...current, total: 0, completed: 0, failed: 0, rejected: 0, cancelled: 0 };
    const noRows = renderToStaticMarkup(
      <RequestSummary filter={filter} stats={{ current: none, previous }} />,
    );
    expect(noRows).not.toContain('0%');
    expect(noRows).not.toContain('<table');
  });

  it('uses conservative polling intervals for larger rolling windows', () => {
    expect(statsRefetchInterval(false, { start_ms: 0, end_ms: 900_000 })).toBe(false);
    expect(statsRefetchInterval(true, { start_ms: 0, end_ms: 900_000 })).toBe(15_000);
    expect(statsRefetchInterval(true, { start_ms: 0, end_ms: 3_600_000 })).toBe(15_000);
    expect(statsRefetchInterval(true, { start_ms: 0, end_ms: 86_400_000 })).toBe(60_000);
    expect(statsRefetchInterval(true, { start_ms: 0, end_ms: 7 * 86_400_000 })).toBe(120_000);
  });

  it('supports issues-only filtering and builds filtered CSV and JSON export links', () => {
    expect(isActive('issues')).toBe(false);
    expect(isIssuePhase('cancelled')).toBe(true);
    expect(isIssuePhase('rejected')).toBe(true);
    expect(isIssuePhase('timeout')).toBe(true);
    expect(isIssuePhase('failed')).toBe(true);
    expect(isIssuePhase('completed')).toBe(false);
    expect(phaseChoices('overlap', 'all')).toContain('issues');
    expect(phaseChoices('end')).toContain('issues');
    expect(phaseChoices('overlap', 'activeOnly')).not.toContain('issues');

    const parsed = parseRequestFilters('#/requests?time_mode=overlap&phase=issues&min_ms=50&sort=ttft_ms');
    expect(parsed.search).toEqual({ request: '', min: '50', phase: 'issues' });
    expect(parseRequestFilters('#/requests?view=activeOnly&phase=issues').search.phase).toBe('');
    expect(parseRequestFilters(requestHref(filter, parsed))).toEqual(parsed);

    const range = { start_ms: 2000, end_ms: 2999 };
    const csvHref = requestExportHref(filter, range, parsed, 'csv');
    const jsonHref = requestExportHref(filter, range, parsed, 'json');
    expect(csvHref.startsWith('/api/requests/export?')).toBe(true);
    const csvParams = new URLSearchParams(csvHref.split('?')[1]);
    expect(csvParams.get('format')).toBe('csv');
    expect(csvParams.get('phase')).toBe('issues');
    expect(csvParams.get('model_id')).toBe('Qwen + Muse');
    expect(csvParams.get('run_id')).toBe('a&b');
    expect(csvParams.get('min_ms')).toBe('50');
    expect(csvParams.get('sort')).toBe('ttft_ms');
    expect(csvParams.get('time_mode')).toBe('overlap');
    expect(new URLSearchParams(jsonHref.split('?')[1]).get('format')).toBe('json');
  });
});
