import type { Sample, NumberValue, Snapshot, Trace } from './types';
import i18n from './i18n';

export const dash = '—';
export const known = (value: NumberValue | undefined): value is number =>
  typeof value === 'number' && Number.isFinite(value);
const decimal = new Map<number, Intl.NumberFormat>();
export function num(value: NumberValue | undefined, digits = 0) {
  if (!known(value)) return dash;
  if (!decimal.has(digits))
    decimal.set(digits, new Intl.NumberFormat('en-US', { maximumFractionDigits: digits }));
  return decimal.get(digits)!.format(value);
}

export const precise = (value: NumberValue | undefined) =>
  known(value) && value > 0 && value < 0.01 ? '<0.01' : num(value, 2);
export const percent = (value: NumberValue | undefined, digits = 1) =>
  known(value) ? num(value * 100, digits) + '%' : dash;
export const ratio = (part: NumberValue | undefined, total: NumberValue | undefined) =>
  known(part) && known(total) && total > 0 ? part / total : null;
export const width = (ratio: NumberValue | undefined) =>
  num(Math.max(0, Math.min(1, ratio ?? 0)) * 100, 3) + '%';
export const gib = (bytes: NumberValue | undefined) => (known(bytes) ? num(bytes / 2 ** 30, 2) : dash);
export const ms = (v: NumberValue | undefined) => (known(v) ? precise(v) + ' ms' : dash);
export function duration(v: NumberValue | undefined) {
  if (!known(v)) return dash;
  if (v < 1000) return ms(v);
  if (v < 60_000) return num(v / 1000, 2) + ' s';
  if (v < 3600_000) return Math.floor(v / 60_000) + ' m ' + Math.floor((v % 60_000) / 1000) + ' s';
  return Math.floor(v / 3600_000) + ' h ' + Math.floor((v % 3600_000) / 60_000) + ' m';
}
export function bytes(value: NumberValue | undefined) {
  if (!known(value)) return dash;
  const n = Math.max(0, Math.min(Math.floor(Math.log2(value) / 10), 4));
  return num(value / 1024 ** n, 2) + ' ' + ['B', 'KiB', 'MiB', 'GiB', 'TiB'][n];
}

const two = (n: number) => String(n).padStart(2, '0');
export function clock(ts: NumberValue | undefined, date = false, seconds = true) {
  if (!known(ts)) return dash;
  const d = new Date(ts);
  return (
    (date ? two(d.getMonth() + 1) + '/' + two(d.getDate()) + ' ' : '') +
    two(d.getHours()) +
    ':' +
    two(d.getMinutes()) +
    (seconds ? ':' + two(d.getSeconds()) : '')
  );
}
export function exactTime(ts: NumberValue | undefined) {
  if (!known(ts)) return dash;
  const d = new Date(ts);
  return String(d.getFullYear()) + '/' + clock(ts, true) + '.' + String(d.getMilliseconds()).padStart(3, '0');
}
export function dateInput(ts: number) {
  const d = new Date(ts);
  return new Date(ts - d.getTimezoneOffset() * 60_000).toISOString().slice(0, 19);
}
export const metric = (p: Sample, name: string) => p.metrics['q4engine_' + name] ?? null;
type TraceId = Pick<Trace, 'run_id' | 'request_id'>;
export const sameTrace = (a: TraceId, b: TraceId) => a.run_id === b.run_id && a.request_id === b.request_id;
export const traceKey = (t: Trace) => t.run_id + ':' + t.request_id;
export function serviceState(s: Snapshot) {
  if (s.phase !== 'idle') return s.phase;
  if (s.ready) return 'online';
  if (s.process.state === 'stopped') return 'stopped';
  return s.online ? 'unready' : 'offline';
}
export function statusTone(s: Snapshot) {
  if (s.phase === 'failed') return 'red';
  if (s.phase !== 'idle') return 'amber';
  if (s.ready) return 'green';
  return s.online ? 'amber' : 'muted';
}
export function modelLabel(architecture: string | null | undefined) {
  const value = architecture?.toLowerCase() ?? '';
  if (value.includes('qwen')) return 'Qwen4';
  if (value.includes('muse')) return 'Muse-Glimmer';
  if (value.includes('hy')) return 'Hy4.1';
  if (value.includes('gpt_oss') || value.includes('gpt-oss') || value.includes('gptoss')) return 'GPT-OSS';
  return architecture && architecture !== 'unknown' ? architecture : dash;
}
export function managementHint(s: Snapshot) {
  if (s.alerts.includes('ownership_unverified')) return i18n.t('readOnly');
  if (!s.online) return i18n.t('noModel');
  return i18n.t('alert_admin_key');
}

export const modelName = (model: string | null) => model || i18n.t('noModel');
