import { useCallback } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api, query } from './api';
import { href, initialFilter, type Historical, type Range } from './history';
import { translate, useText, type Translate } from './i18n';
import { useEngineState } from './live';
import type { Config, Settings } from './types';

export interface Operation {
  id: string;
  ts: number;
  kind: 'config' | 'cache' | 'model' | 'alert' | 'benchmark';
  mode: string;
  result: string;
  model_id: string | null;
  target_model_id: string | null;
  run_id: string | null;
  previous_revision: number | null;
  revision: number | null;
  changes: Record<string, { old: Settings[string]; new: Settings[string] }>;
  restorable: boolean;
}

interface Operations {
  items: Operation[];
  total: number;
}

export type EventFilter = Partial<Range> & {
  model_id?: string;
  run_id?: string;
  kind?: Operation['kind'];
};

export function getOperations(params: EventFilter & { limit: number; offset?: number }, signal: AbortSignal) {
  return api<Operations>('operations?' + query({ ...params }), undefined, signal);
}

// All charts and the overview share one request for the same time window.
export function useEvents({ filter, range }: Historical) {
  const s = useEngineState();
  const transitions = filter.range ? null : [s.run_id, s.revision, s.phase, s.process.state, s.alerts];
  return useQuery({
    queryKey: ['operations', 'timeline', filter, transitions],
    queryFn: ({ signal }) =>
      getOperations({ ...range, model_id: filter.model_id, run_id: filter.run_id, limit: 500 }, signal),
    refetchInterval: filter.range ? false : 15_000,
    gcTime: 60_000,
  });
}

// Use labels that also describe resolved alerts in historical views.
const alertNames = {
  errors: 'errors',
  rejected: 'rejections',
  admin_key: 'eventAdminAccess',
  api_key: 'eventApiAccess',
  history_error: 'eventHistoryIssue',
  metrics_unavailable: 'eventMetrics',
  offline: 'eventOffline',
  ownership_unverified: 'eventIdentity',
  process_error: 'eventProcess',
  stale: 'eventStale',
  trace_gap: 'eventTraceGap',
  tracking_unavailable: 'eventTracking',
} as const;

export const benchmarkModes = {
  decode: 'benchDecode',
  cold: 'benchCold',
  mtp: 'benchMtp',
  dflash: 'benchDflash',
  dfly2: 'benchDfly',
} as const;

export function formatEventTitle(event: Pick<Operation, 'kind' | 'mode'>, t: Translate) {
  switch (event.kind) {
    case 'alert':
      return Object.hasOwn(alertNames, event.mode)
        ? t(alertNames[event.mode as keyof typeof alertNames])
        : t('eventAlert');
    case 'cache':
      return t('cacheReset');
    case 'model':
      return translate(event.mode);
    case 'config':
      return t('eventConfig');
    case 'benchmark': {
      const modeLabel = Object.hasOwn(benchmarkModes, event.mode)
        ? t(benchmarkModes[event.mode as keyof typeof benchmarkModes])
        : event.mode;
      return modeLabel ? t('eventBenchmark') + ' · ' + modeLabel : t('eventBenchmark');
    }
  }
}

export function useEventTitle() {
  const t = useText();
  return useCallback((event: Operation) => formatEventTitle(event, t), [t]);
}

// Recheck these conditions server-side against the original audit record on preview.
export function eligibleForRestore(event: Operation, config: Config | undefined) {
  if (
    !config ||
    event.kind !== 'config' ||
    !event.restorable ||
    !event.model_id ||
    !event.run_id ||
    event.run_id !== config.run_id ||
    event.model_id !== config.model_id ||
    (event.result !== 'applied' && event.result !== 'verified')
  )
    return false;
  const entries = Object.entries(event.changes);
  return (
    entries.length > 0 &&
    entries.every(
      ([key, change]) => Object.hasOwn(config.settings, key) && config.settings[key] === change.new,
    )
  );
}

export function operationWindow(event: Operation) {
  const selection =
    event.kind === 'model'
      ? initialFilter
      : { ...initialFilter, model_id: event.model_id ?? '', run_id: event.run_id ?? '' };
  return href('monitor', selection, {
    start_ms: Math.max(1, event.ts - 300_000),
    end_ms: event.ts + 300_000,
  });
}
