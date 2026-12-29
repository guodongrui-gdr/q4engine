import { useQuery } from '@tanstack/react-query';
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { api, endSession } from './api';
import type { Sample, Snapshot, Runs, Config } from './types';

interface LiveState {
  snapshot: Snapshot;
  connected: boolean;
  samples: Sample[];
}
const LiveContext = createContext<LiveState | null>(null);

function append(samples: Sample[], s: Snapshot): Sample[] {
  if (!s.online || !s.api || s.phase !== 'idle' || s.alerts.includes('stale')) return samples;
  const { ts, run_id, model_id, architecture, metrics, gpu, rates } = s;
  // Store aggregate data only. A ring entry never retains the request list.
  const last = samples.at(-1);
  if (last?.ts === ts && last.run_id === run_id) return samples;
  return [...samples.slice(-1799), { ts, run_id, model_id, architecture, metrics, gpu, rates }];
}

export function LiveProvider({
  children,
  fallback,
}: {
  children: ReactNode;
  fallback: (error: boolean) => ReactNode;
}) {
  const [data, setData] = useState<LiveState | null>(null);
  const [connected, setConnected] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    function receive(snapshot: Snapshot) {
      if (signal.aborted) return;
      setData((prev) => {
        if (prev && prev.snapshot.ts > snapshot.ts) return prev;
        return { snapshot, connected: true, samples: append(prev?.samples ?? [], snapshot) };
      });
      setConnected(true);
    }
    const stream = new EventSource('/api/events');
    stream.onmessage = (e) => {
      try {
        receive(JSON.parse(e.data));
      } catch {
        setConnected(false);
      }
    };
    stream.onerror = () => {
      if (signal.aborted) return;
      setConnected(false);
      void api<{ authenticated: boolean }>('session', undefined, signal)
        .then((s) => {
          if (!s.authenticated && !signal.aborted) endSession();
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
  return data ? (
    <LiveContext.Provider value={{ ...data, connected }}>{children}</LiveContext.Provider>
  ) : (
    fallback(!connected)
  );
}

export function useLive() {
  const value = useContext(LiveContext);
  if (!value) throw new Error('LiveProvider is required');
  return value;
}

export function useRuns() {
  const { snapshot: s } = useLive();
  return useQuery({
    queryKey: ['runs', s.run_id, s.alerts.includes('trace_gap')],
    queryFn: ({ signal }) => api<Runs>('runs', undefined, signal),
    staleTime: 30_000,
  });
}

export function useConfig() {
  const { snapshot: s, connected } = useLive();
  return useQuery({
    queryKey: ['config', s.run_id, s.revision],
    queryFn: ({ signal }) => api<Config>('config', undefined, signal),
    enabled: connected && s.admin && s.phase === 'idle',
  });
}
