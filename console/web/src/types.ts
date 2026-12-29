export type NumberValue = number | null;
export type Metrics = Record<string, number | undefined>;
export type Settings = Record<string, number | boolean | string>;

export interface GPU {
  name: string;
  used_bytes: NumberValue;
  total_bytes: NumberValue;
  utilization: NumberValue;
  temperature_c: NumberValue;
  power_w: NumberValue;
  clock_mhz: NumberValue;
}

export type Rates = Record<
  | 'prefill_tps'
  | 'decode_tps'
  | 'ttft_ms'
  | 'tpot_ms'
  | 'watermark_deferrals'
  | 'errors'
  | 'rejected'
  | 'mtp_accept_rate'
  | 'dflash_accept_rate'
  | 'prefix_hit_rate',
  NumberValue
>;

export interface Sample {
  architecture?: string | null;
  ts: number;
  run_id: string | null;
  model_id: string | null;
  metrics: Metrics;
  rates: Rates;
  gpu: GPU | null;
}

export interface Snapshot extends Sample {
  engine_url?: string;
  last_ok_ms: NumberValue;
  online: boolean;
  ready: boolean;
  architecture: string | null;
  dry_run: boolean | null;
  revision: NumberValue;
  persistent: boolean | null;
  phase:
    | 'idle'
    | 'draining'
    | 'applying'
    | 'rollback'
    | 'failed'
    | 'starting'
    | 'stopping'
    | 'switching'
    | 'restarting'
    | 'loading';
  admin: boolean;
  api: boolean;
  tracking: boolean;
  prometheus: boolean;
  process: ProcessInfo;
  alerts: string[];
  active: Trace[];
  last_completed: Trace[];
}

export interface ProcessInfo {
  managed: boolean;
  state: 'external' | 'stopped' | 'starting' | 'loading' | 'running' | 'stopping' | 'failed';
  model_id: string | null;
  target_model_id: string | null;
  last_good_model_id: string | null;
  pid: NumberValue;
  dry_run: boolean;
  error: string | null;
}

export type ProcessAction = 'start' | 'stop' | 'switch' | 'restart' | 'restore';

export interface Model {
  id: string;
  path: string;
  architecture: 'qwen4_moe' | 'muse_glimmer' | 'hy_v4_flash' | 'unknown';
  available: boolean;
  dry_run: boolean;
  error: string | null;
  options: Settings;
}

export interface Models {
  process: ProcessInfo;
  models: Model[];
  drafts: { id: string; path: string; architecture?: string }[];
}

export interface Config {
  run_id: string | null;
  architecture: string;
  model_id: string;
  dry_run: boolean;
  persistent: boolean;
  revision: number;
  settings: Settings;
  estimated_vram_bytes: number;
  speculation_available: boolean;
}

export interface Preview extends Config {
  mode: 'online' | 'drain' | 'rebuild';
  ticket: string;
}

export interface Trace {
  run_id: string;
  model_id: string;
  request_id: number;
  seq: NumberValue;
  started_at_ms: number;
  ended_at_ms: NumberValue;
  stream: boolean | null;
  phase:
    | 'received'
    | 'tokenize'
    | 'admission'
    | 'waiting_prefill'
    | 'prefill'
    | 'decode'
    | 'completed'
    | 'cancelled'
    | 'rejected'
    | 'timeout'
    | 'failed'
    | 'unknown';
  http_status: NumberValue;
  finish_reason: string | null;
  elapsed_ms: NumberValue;
  tokenize_ms: NumberValue;
  queue_wait_ms: NumberValue;
  prefill_wait_ms: NumberValue;
  prefill_ms: NumberValue;
  ttft_ms: NumberValue;
  decode_ms: NumberValue;
  tpot_ms: NumberValue;
  decode_tok_s: NumberValue;
  prompt_tokens: NumberValue;
  prefill_tokens: NumberValue;
  completion_tokens: NumberValue;
  prefix_matched_tokens: NumberValue;
  prefill_recompute_tokens: NumberValue;
  drafted_tokens: NumberValue;
  accepted_tokens: NumberValue;
  accept_rate: NumberValue;
  verify_steps: NumberValue;
}

export interface Run {
  architecture?: string | null;
  run_id: string;
  model_id: string;
  started_at_ms: number;
  last_seen_ms: number;
}

export interface Runs {
  runs: Run[];
  gaps: { ts: number; run_id: string; lost: number }[];
  retention: { raw_hours: number; summary_days: number; request_days: number; max_mb: number };
}

export type Source = 'sqlite' | 'prometheus';

export interface HistorySeries {
  source: Source;
  fallback: boolean;
  points: Sample[];
  earliest_ms: NumberValue;
  latest_ms: NumberValue;
}

export interface Requests {
  total: number;
  items: Trace[];
}

export type Page = 'overview' | 'models' | 'monitor' | 'requests' | 'cache' | 'config' | 'chat';
