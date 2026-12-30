import type { Settings } from './types';

interface Instance {
  pid: number | null;
  run_id: string | null;
  revision: number | null;
}

export interface LaunchPreview extends Instance {
  confirmation: string;
  model_id: string | null;
  path?: string | null;
  architecture: string | null;
  dry_run: boolean;
  current: Settings | null;
  next: Settings;
  overrides: string[];
  current_overrides: string[];
  automatic: string[];
}

export function staleLaunch(preview: LaunchPreview, live: Instance) {
  return (
    preview.pid !== live.pid ||
    (preview.run_id !== null && preview.run_id !== live.run_id) ||
    (preview.revision !== null && preview.revision !== live.revision)
  );
}

export function launchRows(preview: LaunchPreview) {
  const { current, next, overrides, current_overrides, automatic } = preview;
  const keys = new Set([
    ...Object.keys(next),
    ...Object.keys(current ?? {}),
    ...current_overrides,
    ...overrides,
    ...automatic,
  ]);
  return [...keys]
    .map((key) => {
      const before = current?.[key];
      const after = next[key];
      const override = overrides.includes(key);
      const dropped = current_overrides.includes(key) && !override;
      // Some settings are only known after loading the model, including automatically sized caches.
      const changed = dropped || (before !== undefined && after !== undefined && before !== after);
      return { key, before, after, automatic: automatic.includes(key), override, dropped, changed };
    })
    .sort(
      (a, b) =>
        Number(b.dropped) - Number(a.dropped) ||
        Number(b.changed) - Number(a.changed) ||
        Number(b.override) - Number(a.override),
    );
}
