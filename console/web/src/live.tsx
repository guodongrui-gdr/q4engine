import { useQuery } from '@tanstack/react-query';
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { api, endSession } from './api';
import type { ArchCapabilities, Config, ProcessInfo, Runs, Sample, Session, Snapshot } from './types';

interface LiveState {
  snapshot: Snapshot;
  connected: boolean;
  samples: Sample[];
}

export interface EngineState {
  connected: boolean;
  online: boolean;
  ready: boolean;
  api: boolean;
  admin: boolean;
  tracking: boolean;
  prometheus: boolean;
  phase: Snapshot['phase'];
  model_id: Snapshot['model_id'];
  run_id: Snapshot['run_id'];
  architecture: Snapshot['architecture'];
  dry_run: Snapshot['dry_run'];
  revision: Snapshot['revision'];
  persistent: Snapshot['persistent'];
  max_model_len: Snapshot['max_model_len'];
  engine_url: Snapshot['engine_url'];
  capabilities: Snapshot['capabilities'];
  process: ProcessInfo;
  alerts: string[];
}

interface ProviderState {
  live: LiveState;
  engine: EngineState;
}

const LiveContext = createContext<LiveState | null>(null);
export const EngineStateContext = createContext<EngineState | null>(null);

function sameStrings(a: readonly string[], b: readonly string[]) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function sameCapabilities(a: ArchCapabilities | null | undefined, b: ArchCapabilities | null | undefined) {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.default_kv_cache_dtype === b.default_kv_cache_dtype &&
    a.max_batch_size === b.max_batch_size &&
    a.uses_resident_states === b.uses_resident_states &&
    a.supports_mtp === b.supports_mtp &&
    a.supports_external_draft === b.supports_external_draft &&
    a.supports_dflash_block_size === b.supports_dflash_block_size &&
    a.max_dflash_block_size === b.max_dflash_block_size &&
    sameStrings(a.kv_cache_dtypes, b.kv_cache_dtypes) &&
    sameStrings(a.reasoning_efforts, b.reasoning_efforts)
  );
}

function sameProcess(a: ProcessInfo, b: ProcessInfo) {
  // Ignore elapsed_ms so periodic startup ticks do not re-render structural consumers.
  return (
    a.managed === b.managed &&
    a.state === b.state &&
    a.model_id === b.model_id &&
    a.target_model_id === b.target_model_id &&
    a.last_good_model_id === b.last_good_model_id &&
    a.pid === b.pid &&
    a.dry_run === b.dry_run &&
    (a.progress ?? null) === (b.progress ?? null) &&
    a.error === b.error
  );
}

export function extractEngineState(s: Snapshot, connected: boolean): EngineState {
  return {
    connected,
    online: s.online,
    ready: s.ready,
    api: s.api,
    admin: s.admin,
    tracking: s.tracking,
    prometheus: s.prometheus,
    phase: s.phase,
    model_id: s.model_id,
    run_id: s.run_id,
    architecture: s.architecture,
    dry_run: s.dry_run,
    revision: s.revision,
    persistent: s.persistent,
    max_model_len: s.max_model_len,
    engine_url: s.engine_url,
    capabilities: s.capabilities ?? null,
    process: s.process,
    alerts: s.alerts,
  };
}

export function sameEngineState(a: EngineState, b: EngineState) {
  return (
    a.connected === b.connected &&
    a.online === b.online &&
    a.ready === b.ready &&
    a.api === b.api &&
    a.admin === b.admin &&
    a.tracking === b.tracking &&
    a.prometheus === b.prometheus &&
    a.phase === b.phase &&
    a.model_id === b.model_id &&
    a.run_id === b.run_id &&
    a.architecture === b.architecture &&
    a.dry_run === b.dry_run &&
    a.revision === b.revision &&
    a.persistent === b.persistent &&
    (a.max_model_len ?? null) === (b.max_model_len ?? null) &&
    (a.engine_url ?? '') === (b.engine_url ?? '') &&
    sameCapabilities(a.capabilities, b.capabilities) &&
    sameProcess(a.process, b.process) &&
    sameStrings(a.alerts, b.alerts)
  );
}

function append(samples: Sample[], s: Snapshot): Sample[] {
  if (!s.online || !s.api || s.phase !== 'idle' || s.alerts.includes('stale')) return samples;
  const { ts, run_id, model_id, architecture, metrics, gpu, rates, totals, peaks, peak_ts, partial } = s;
  // Store aggregate data only. A ring entry never retains the request list.
  const last = samples.at(-1);
  if (last?.ts === ts && last.run_id === run_id) return samples;
  return [
    ...samples.slice(-1799),
    { ts, run_id, model_id, architecture, metrics, gpu, rates, totals, peaks, peak_ts, partial },
  ];
}

export function LiveProvider({
  children,
  fallback,
}: {
  children: ReactNode;
  fallback: (error: boolean) => ReactNode;
}) {
  const [state, setState] = useState<ProviderState | null>(null);
  const [connected, setConnected] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    function markDisconnected() {
      setConnected(false);
      setState((prev) => {
        if (!prev || (!prev.live.connected && !prev.engine.connected)) return prev;
        return {
          live: { ...prev.live, connected: false },
          engine: { ...prev.engine, connected: false },
        };
      });
    }
    function receive(snapshot: Snapshot) {
      if (signal.aborted) return;
      setState((prev) => {
        if (prev && prev.live.snapshot.ts > snapshot.ts) return prev;
        const live: LiveState = {
          snapshot,
          connected: true,
          samples: append(prev?.live.samples ?? [], snapshot),
        };
        const nextEngine = extractEngineState(snapshot, true);
        const engine = prev && sameEngineState(prev.engine, nextEngine) ? prev.engine : nextEngine;
        return { live, engine };
      });
      setConnected(true);
    }
    const stream = new EventSource('/api/events');
    stream.onmessage = (e) => {
      try {
        receive(JSON.parse(e.data));
      } catch {
        markDisconnected();
      }
    };
    stream.onerror = () => {
      if (signal.aborted) return;
      markDisconnected();
      void api<Session>('session', undefined, signal)
        .then((s) => {
          if (!s.authenticated && !signal.aborted) endSession(Boolean(s.expired));
        })
        .catch(() => {});
    };
    void api<Snapshot>('snapshot', undefined, signal)
      .then(receive)
      .catch(() => {});
    return () => {
      controller.abort();
      stream.close();
    };
  }, []);
  return state ? (
    <EngineStateContext.Provider value={state.engine}>
      <LiveContext.Provider value={state.live}>{children}</LiveContext.Provider>
    </EngineStateContext.Provider>
  ) : (
    fallback(!connected)
  );
}

export function useLive() {
  const value = useContext(LiveContext);
  if (!value) throw new Error('LiveProvider is required');
  return value;
}

export function useEngineState() {
  const value = useContext(EngineStateContext);
  if (!value) throw new Error('LiveProvider is required');
  return value;
}

export function useRuns() {
  const s = useEngineState();
  return useQuery({
    queryKey: ['runs', s.run_id, s.alerts.includes('trace_gap')],
    queryFn: ({ signal }) => api<Runs>('runs', undefined, signal),
    staleTime: 30_000,
  });
}

export function useConfig() {
  const s = useEngineState();
  return useQuery({
    queryKey: ['config', s.run_id, s.revision],
    queryFn: ({ signal }) => api<Config>('config', undefined, signal),
    enabled: s.connected && s.admin && s.phase === 'idle',
  });
}
