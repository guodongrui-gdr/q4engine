import { useId } from 'react';
import i18n, { useText } from '../i18n';
import { modelLabel } from '../format';
import type { Model, Settings } from '../types';
import './settings.css';

interface Field {
  label: [string, string];
  type?: 'bool' | 'choice' | 'text' | 'float';
  min?: number;
  max?: number;
  hint?: [string, string];
}

const fields: Record<string, Field> = {
  temperature: {
    label: ['温度', 'Temperature'],
    type: 'float',
    min: 0,
    max: 100,
    hint: ['设为 0 使用贪心解码。', 'Set to zero for greedy decoding.'],
  },
  top_p: {
    label: ['Top P', 'Top P'],
    type: 'float',
    min: 0,
    max: 1,
    hint: ['取值大于 0，最大为 1。', 'Choose a value in (0, 1].'],
  },
  top_k: { label: ['Top K', 'Top K'], min: -1, max: 1000000 },
  max_batch_size: { label: ['最大并发数', 'Max concurrency'], min: 1, max: 64 },
  max_kv_pages: {
    label: ['最大 KV 页数', 'KV page limit'],
    min: 2,
    max: 65536,
    hint: ['固定页数将关闭基于显存比例的自动规划。', 'A fixed page count overrides automatic sizing.'],
  },
  gpu_memory_utilization: {
    label: ['显存使用比例', 'GPU memory fraction'],
    type: 'float',
    min: 0.1,
    max: 0.98,
    hint: ['可设为 0.10 至 0.98。', 'Range: 0.10 to 0.98.'],
  },
  max_resident_states: {
    label: ['常驻状态槽数', 'Resident state slots'],
    min: 2,
    max: 1024,
    hint: ['不得小于最大并发数。', 'Must cover the maximum concurrency.'],
  },
  kv_cache_dtype: { label: ['KV Cache 精度', 'KV cache precision'], type: 'choice' },
  kv_admission_watermark: {
    label: ['KV 准入水位', 'KV admission watermark'],
    type: 'float',
    min: 0,
    max: 1,
    hint: ['取值 0 至 1，设为 0 关闭水位限制。', 'Use a fraction from 0 to 1. Zero disables the limit.'],
  },
  scratch_bytes: {
    label: ['临时缓冲区 (bytes)', 'Scratch buffer (bytes)'],
    min: 0,
    max: 2 ** 35,
    hint: ['设为 0 由引擎规划。', 'Zero lets the engine choose the size.'],
  },
  enable_cuda_graphs: { label: ['CUDA Graph', 'CUDA Graphs'], type: 'bool' },
  dflash_block_size: { label: ['草稿分块大小', 'Draft block size'], min: 2, max: 8 },
  mtp_depth: { label: ['MTP 深度', 'MTP depth'], min: 0, max: 5 },
  dflash_model: { label: ['DFlash2 草稿模型', 'DFlash2 draft model'], type: 'choice' },
  speculation_enabled: { label: ['启用投机解码', 'Speculative decoding'], type: 'bool' },
  enable_tree_mtp: { label: ['树形 MTP', 'Tree MTP'], type: 'bool' },
  enable_mixed_mtp: { label: ['混合批 MTP', 'Mixed-batch MTP'], type: 'bool' },
  enable_tool_spec: { label: ['工具调用投机解码', 'Tool-call speculation'], type: 'bool' },
  enable_mixed_batch: { label: ['混合批处理', 'Mixed batching'], type: 'bool' },
  max_prefill_chunk: { label: ['最大 Prefill 分块', 'Maximum Prefill chunk'], min: 1, max: 8192 },
  max_prefill_chunk_with_decode: {
    label: ['混合批 Prefill 分块', 'Prefill chunk with Decode'],
    min: 0,
    max: 8192,
  },
  decode_steps_per_prefill_chunk: {
    label: ['每个 Prefill 块的 Decode 步数', 'Decode steps per Prefill chunk'],
    min: 0,
    max: 1024,
  },
  decode_recent_grace_steps: {
    label: ['近期 Decode 宽限步数', 'Recent Decode grace steps'],
    min: 0,
    max: 1024,
  },
  short_prefill_fast_tokens: {
    label: ['短 Prefill 快速处理阈值', 'Short Prefill threshold'],
    min: 0,
    max: 8192,
  },
  short_prefill_first: { label: ['短 Prefill 优先', 'Prioritize short Prefill'], type: 'bool' },
  prewarm_small_graphs: { label: ['预热小批次 CUDA Graph', 'Prewarm small CUDA Graphs'], type: 'bool' },
  prewarm_graphs: { label: ['预热 CUDA Graph', 'Prewarm CUDA Graphs'], type: 'bool' },
  enable_lpm_admission: { label: ['优先复用最长前缀', 'Prioritize longest prefix matches'], type: 'bool' },
  prefix_coalesce_min_tokens: {
    label: ['前缀合并最少 token 数', 'Minimum tokens to merge prefixes'],
    min: 0,
    max: 1048576,
  },
  max_connections: {
    label: ['HTTP 连接数上限', 'Maximum HTTP connections'],
    min: 1,
    max: Number.MAX_SAFE_INTEGER,
    hint: ['包括推理、监控与管理连接。', 'Includes inference, monitoring and management connections.'],
  },
  log_format: { label: ['日志格式', 'Log format'], type: 'choice' },
  cors_origin: { label: ['允许跨域访问的来源', 'Allowed CORS origin'], type: 'text' },
  max_body_bytes: {
    label: ['请求体大小上限 (bytes)', 'Request body limit (bytes)'],
    min: 16384,
    max: 2 ** 30,
  },
  read_timeout_ms: { label: ['读取超时 (ms)', 'Read timeout (ms)'], min: 0, max: 3600000 },
  write_timeout_ms: { label: ['写入超时 (ms)', 'Write timeout (ms)'], min: 0, max: 3600000 },
  shutdown_timeout_ms: { label: ['停机等待时间 (ms)', 'Shutdown timeout (ms)'], min: 0, max: 600000 },
};

export const groups = {
  vramSettings: [
    'max_batch_size',
    'max_kv_pages',
    'max_resident_states',
    'kv_cache_dtype',
    'kv_admission_watermark',
    'scratch_bytes',
    'enable_cuda_graphs',
  ],
  batchingSettings: [
    'enable_mixed_batch',
    'max_prefill_chunk',
    'max_prefill_chunk_with_decode',
    'decode_steps_per_prefill_chunk',
    'decode_recent_grace_steps',
    'short_prefill_fast_tokens',
    'short_prefill_first',
    'prewarm_small_graphs',
    'enable_lpm_admission',
    'prefix_coalesce_min_tokens',
  ],
  speculative: [
    'speculation_enabled',
    'dflash_block_size',
    'enable_tree_mtp',
    'enable_mixed_mtp',
    'enable_tool_spec',
  ],
  samplingSettings: ['temperature', 'top_p', 'top_k'],
  connectionSettings: [
    'log_format',
    'cors_origin',
    'max_body_bytes',
    'read_timeout_ms',
    'write_timeout_ms',
    'shutdown_timeout_ms',
  ],
};

const local = (labels: [string, string]) => labels[i18n.language === 'zh' ? 0 : 1];
export const fieldLabel = (key: string) => (fields[key] ? local(fields[key].label) : key);
export const displayValue = (v: Settings[string]) =>
  typeof v === 'boolean' ? i18n.t(v ? 'enabled' : 'disabled') : v === '' ? i18n.t('emptyString') : String(v);
export function makePatch(draft: Settings, base: Settings) {
  const changed: Settings = {};
  for (const [key, v] of Object.entries(draft)) {
    const n = fields[key];
    if (!n || !Object.hasOwn(base, key)) continue;
    // Preserve a cleared input so filtering it out cannot turn a blank into zero.
    const value = (n.type === undefined || n.type === 'float') && v !== '' ? Number(v) : v;
    if (value !== base[key]) changed[key] = value;
  }
  return changed;
}

function maximum(name: string, arch: string) {
  if (name === 'max_batch_size' && arch === 'Hy4.1') return 32;
  if (name === 'dflash_block_size' && arch === 'Muse-Glimmer') return 16;
  return fields[name].max;
}

export function isValidSetting(name: string, value: Settings[string], architecture: string) {
  const field = fields[name];
  if (field.type && field.type !== 'float') return true;
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    (field.type === 'float' || Number.isInteger(value)) &&
    (name !== 'top_p' || value > 0) &&
    value >= (field.min ?? -Infinity) &&
    value <= (maximum(name, modelLabel(architecture)) ?? Infinity)
  );
}

export function launchGroups(model: Pick<Model, 'architecture' | 'dry_run'>) {
  const qwen = model.architecture === 'qwen4_moe';
  const externalDraft = !model.dry_run && model.architecture !== 'hy_v4_flash';
  return {
    main: [
      'max_batch_size',
      'kv_cache_dtype',
      'max_kv_pages',
      'gpu_memory_utilization',
      ...(qwen ? ['max_resident_states', 'mtp_depth'] : []),
      ...(externalDraft ? ['dflash_model'] : []),
      'dflash_block_size',
    ],
    batchingSettings: [
      'enable_mixed_batch',
      'prewarm_graphs',
      'max_prefill_chunk',
      'max_prefill_chunk_with_decode',
      'decode_steps_per_prefill_chunk',
      'decode_recent_grace_steps',
      'short_prefill_fast_tokens',
      ...(qwen ? ['prefix_coalesce_min_tokens'] : []),
      'kv_admission_watermark',
    ],
    connectionSettings: ['max_connections', 'log_format', 'shutdown_timeout_ms'],
  };
}

// Saving replaces the profile. Keep configured values even when their section is collapsed.
export function settingsForLaunch(values: Settings, sections: ReturnType<typeof launchGroups>): Settings {
  const options: Settings = {};
  for (const key of Object.values(sections).flat()) {
    const value = values[key];
    if (value === undefined || value === '') continue;
    const type = fields[key].type;
    options[key] = !type || type === 'float' ? Number(value) : value;
  }
  return options;
}

export function Setting({
  name,
  value,
  onChange,
  architecture,
  optional = false,
  disabled = false,
  changed = false,
  choices,
}: {
  name: string;
  value?: Settings[string];
  onChange: (value: Settings[string]) => void;
  architecture: string;
  optional?: boolean;
  disabled?: boolean;
  changed?: boolean;
  choices?: string[];
}) {
  const t = useText();
  const id = useId();
  const field = fields[name];
  if (!field) return null;
  const arch = modelLabel(architecture);
  const max = maximum(name, arch);
  const options =
    choices ??
    (name === 'log_format'
      ? ['text', 'json']
      : arch === 'Qwen4'
        ? ['nvfp4']
        : arch === 'Hy4.1'
          ? ['bf16', 'fp8']
          : ['bf16', 'nvfp4']);
  const fixed = name === 'kv_cache_dtype' && arch === 'Qwen4';
  return (
    <div className={'setting' + (changed ? ' changed' : '')}>
      <label htmlFor={id}>
        {local(field.label)}
        {changed && <i className="dot accent" />}
      </label>
      <code>{name}</code>
      {field.type === 'bool' && !optional ? (
        <button
          type="button"
          className="switch"
          role="switch"
          aria-checked={!!value}
          aria-label={fieldLabel(name)}
          id={id}
          onClick={() => onChange(!value)}
          disabled={disabled}
        >
          <span />
        </button>
      ) : field.type === 'bool' || field.type === 'choice' ? (
        <select
          id={id}
          name={name}
          value={fixed ? 'nvfp4' : String(value ?? '')}
          disabled={disabled || fixed}
          onChange={(e) =>
            onChange(
              field.type === 'bool' && e.target.value !== '' ? e.target.value === 'true' : e.target.value,
            )
          }
        >
          {optional && !fixed && <option value="">{t('defaultOption')}</option>}
          {choices && value && !choices.includes(String(value)) && (
            <option disabled value={String(value)}>
              {String(value)} · {t('unavailable')}
            </option>
          )}
          {field.type === 'bool' ? (
            <>
              <option value="true">{t('enabled')}</option>
              <option value="false">{t('disabled')}</option>
            </>
          ) : (
            options.map((v) => (
              <option key={v} value={v}>
                {name === 'kv_cache_dtype' ? v.toUpperCase() : v}
              </option>
            ))
          )}
        </select>
      ) : (
        <input
          id={id}
          name={name}
          type={field.type === 'text' ? 'text' : 'number'}
          step={field.type === 'float' ? 'any' : 1}
          min={field.min}
          max={max}
          required={!optional && field.type !== 'text'}
          disabled={disabled}
          value={String(value ?? '')}
          placeholder={optional ? t('defaultOption') : undefined}
          onChange={(e) => onChange(e.target.value)}
        />
      )}
      {field.hint && <small>{local(field.hint)}</small>}
    </div>
  );
}
