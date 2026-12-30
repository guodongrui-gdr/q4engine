import { useId } from 'react';
import i18n, { useText } from '../i18n';
import { dash, modelLabel } from '../format';
import type { ArchCapabilities, Model, Settings } from '../types';
import { ByteInput, formatBytes } from './ByteInput';
import './settings.css';

export type ApplyMode = 'online' | 'drain' | 'rebuild';

interface Field {
  label: [string, string];
  type?: 'bool' | 'choice' | 'text' | 'float';
  min?: number;
  max?: number;
  hint?: [string, string];
  mode?: ApplyMode;
}

const modeText = {
  online: ['modeOnline', 'onlineHint'],
  drain: ['modeDrain', 'drainHint'],
  rebuild: ['modeRebuild', 'rebuildHint'],
} as const;

const fields: Record<string, Field> = {
  temperature: {
    label: ['温度', 'Temperature'],
    type: 'float',
    min: 0,
    max: 100,
    hint: ['设为 0 使用贪心解码。', 'Set to zero for greedy decoding.'],
    mode: 'online',
  },
  top_p: {
    label: ['Top P', 'Top P'],
    type: 'float',
    min: 0,
    max: 1,
    hint: ['取值大于 0，最大为 1。', 'Choose a value in (0, 1].'],
    mode: 'online',
  },
  top_k: { label: ['Top K', 'Top K'], min: -1, max: 1000000, mode: 'online' },
  max_batch_size: { label: ['最大并发数', 'Max concurrency'], min: 1, max: 64, mode: 'rebuild' },
  max_kv_pages: {
    label: ['最大 KV 页数', 'KV page limit'],
    min: 2,
    max: 65536,
    hint: ['固定页数将关闭基于显存比例的自动规划。', 'A fixed page count overrides automatic sizing.'],
    mode: 'rebuild',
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
    mode: 'rebuild',
  },
  kv_cache_dtype: { label: ['KV Cache 精度', 'KV cache precision'], type: 'choice', mode: 'rebuild' },
  kv_admission_watermark: {
    label: ['KV 准入水位', 'KV admission watermark'],
    type: 'float',
    min: 0,
    max: 1,
    hint: ['取值 0 至 1，设为 0 关闭水位限制。', 'Use a fraction from 0 to 1. Zero disables the limit.'],
    mode: 'online',
  },
  scratch_bytes: {
    label: ['临时缓冲区', 'Scratch buffer'],
    min: 0,
    max: 2 ** 35,
    hint: ['设为 0 由引擎规划。', 'Zero lets the engine choose the size.'],
    mode: 'rebuild',
  },
  enable_cuda_graphs: { label: ['CUDA Graph', 'CUDA Graphs'], type: 'bool', mode: 'rebuild' },
  dflash_block_size: { label: ['草稿分块大小', 'Draft block size'], min: 2, max: 8, mode: 'rebuild' },
  mtp_depth: { label: ['MTP 深度', 'MTP depth'], min: 0, max: 5 },
  dflash_model: { label: ['DFlash2 草稿模型', 'DFlash2 draft model'], type: 'choice' },
  speculation_enabled: { label: ['启用投机解码', 'Speculative decoding'], type: 'bool', mode: 'rebuild' },
  enable_tree_mtp: { label: ['树形 MTP', 'Tree MTP'], type: 'bool', mode: 'drain' },
  enable_mixed_mtp: { label: ['混合批 MTP', 'Mixed-batch MTP'], type: 'bool', mode: 'drain' },
  enable_tool_spec: { label: ['工具调用投机解码', 'Tool-call speculation'], type: 'bool', mode: 'drain' },
  enable_mixed_batch: { label: ['混合批处理', 'Mixed batching'], type: 'bool', mode: 'drain' },
  max_prefill_chunk: {
    label: ['最大 Prefill 分块', 'Maximum Prefill chunk'],
    min: 1,
    max: 8192,
    mode: 'drain',
  },
  max_prefill_chunk_with_decode: {
    label: ['混合批 Prefill 分块', 'Prefill chunk with Decode'],
    min: 0,
    max: 8192,
    mode: 'drain',
  },
  decode_steps_per_prefill_chunk: {
    label: ['每个 Prefill 块的 Decode 步数', 'Decode steps per Prefill chunk'],
    min: 0,
    max: 1024,
    mode: 'drain',
  },
  decode_recent_grace_steps: {
    label: ['近期 Decode 宽限步数', 'Recent Decode grace steps'],
    min: 0,
    max: 1024,
    mode: 'drain',
  },
  short_prefill_fast_tokens: {
    label: ['短 Prefill 快速处理阈值', 'Short Prefill threshold'],
    min: 0,
    max: 8192,
    mode: 'drain',
  },
  short_prefill_first: {
    label: ['短 Prefill 优先', 'Prioritize short Prefill'],
    type: 'bool',
    mode: 'drain',
  },
  prewarm_small_graphs: {
    label: ['预热小批次 CUDA Graph', 'Prewarm small CUDA Graphs'],
    type: 'bool',
    mode: 'drain',
  },
  prewarm_graphs: { label: ['预热 CUDA Graph', 'Prewarm CUDA Graphs'], type: 'bool' },
  enable_lpm_admission: {
    label: ['优先复用最长前缀', 'Prioritize longest prefix matches'],
    type: 'bool',
    mode: 'drain',
  },
  prefix_coalesce_min_tokens: {
    label: ['前缀合并最少 token 数', 'Minimum tokens to merge prefixes'],
    min: 0,
    max: 1048576,
    mode: 'drain',
  },
  max_connections: {
    label: ['HTTP 连接数上限', 'Maximum HTTP connections'],
    min: 1,
    max: Number.MAX_SAFE_INTEGER,
    hint: ['包括推理、监控与管理连接。', 'Includes inference, monitoring and management connections.'],
  },
  log_format: { label: ['日志格式', 'Log format'], type: 'choice', mode: 'online' },
  cors_origin: { label: ['允许跨域访问的来源', 'Allowed CORS origin'], type: 'text', mode: 'online' },
  max_body_bytes: {
    label: ['请求体大小上限', 'Request body limit'],
    min: 16384,
    max: 2 ** 30,
    mode: 'online',
  },
  read_timeout_ms: { label: ['读取超时 (ms)', 'Read timeout (ms)'], min: 0, max: 3600000, mode: 'online' },
  write_timeout_ms: { label: ['写入超时 (ms)', 'Write timeout (ms)'], min: 0, max: 3600000, mode: 'online' },
  shutdown_timeout_ms: {
    label: ['停机等待时间 (ms)', 'Shutdown timeout (ms)'],
    min: 0,
    max: 600000,
    mode: 'online',
  },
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
export const fieldApplyMode = (key: string): ApplyMode | undefined => fields[key]?.mode;
export function displayValue(v: Settings[string], key?: string) {
  if (typeof v === 'boolean') return i18n.t(v ? 'enabled' : 'disabled');
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return dash;
    if (key?.endsWith('_bytes')) return formatBytes(v);
  }
  return v === '' ? i18n.t('emptyString') : String(v);
}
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

const residentOnlyConfig = new Set([
  'max_resident_states',
  'enable_lpm_admission',
  'prefix_coalesce_min_tokens',
]);
const mtpOnlyConfig = new Set(['enable_tree_mtp', 'enable_mixed_mtp', 'enable_tool_spec']);
const qwenOnlyConfig = new Set([...residentOnlyConfig, ...mtpOnlyConfig]);

export function kvCacheDtypes(architecture: string, capabilities?: ArchCapabilities | null): string[] {
  if (capabilities?.kv_cache_dtypes?.length) return [...capabilities.kv_cache_dtypes];
  const arch = modelLabel(architecture);
  if (arch === 'Qwen4') return ['nvfp4'];
  if (arch === 'Hy4.1') return ['bf16', 'fp8'];
  if (arch === 'GPT-OSS') return ['bf16'];
  return ['bf16', 'nvfp4'];
}

export function configGroups(architecture: string, capabilities?: ArchCapabilities | null) {
  if (capabilities) {
    const hasSpec =
      capabilities.supports_mtp ||
      capabilities.supports_external_draft ||
      capabilities.supports_dflash_block_size;
    return (Object.entries(groups) as [keyof typeof groups, string[]][])
      .filter(([key]) => !(key === 'speculative' && !hasSpec))
      .map(
        ([key, names]) =>
          [
            key,
            names.filter((name) => {
              if (!capabilities.uses_resident_states && residentOnlyConfig.has(name)) return false;
              if (!capabilities.supports_mtp && mtpOnlyConfig.has(name)) return false;
              if (!capabilities.supports_dflash_block_size && name === 'dflash_block_size') return false;
              return true;
            }),
          ] as [keyof typeof groups, string[]],
      )
      .filter(([, names]) => names.length > 0);
  }
  const arch = modelLabel(architecture);
  const gptoss = arch === 'GPT-OSS';
  const nonQwen = arch !== 'Qwen4' && arch !== '—';
  return (Object.entries(groups) as [keyof typeof groups, string[]][])
    .filter(([key]) => !(gptoss && key === 'speculative'))
    .map(
      ([key, names]) =>
        [key, names.filter((name) => !(nonQwen && qwenOnlyConfig.has(name)))] as [
          keyof typeof groups,
          string[],
        ],
    )
    .filter(([, names]) => names.length > 0);
}

function maximum(name: string, arch: string, capabilities?: ArchCapabilities | null) {
  if (name === 'max_batch_size') {
    if (capabilities && capabilities.max_batch_size > 0) return capabilities.max_batch_size;
    if (arch === 'Hy4.1') return 32;
  }
  if (name === 'dflash_block_size') {
    if (capabilities && capabilities.max_dflash_block_size > 0) return capabilities.max_dflash_block_size;
    if (arch === 'Muse-Glimmer') return 16;
  }
  return fields[name].max;
}

export function isValidSetting(
  name: string,
  value: Settings[string],
  architecture: string,
  capabilities?: ArchCapabilities | null,
) {
  const field = fields[name];
  if (name === 'kv_cache_dtype') {
    return typeof value === 'string' && kvCacheDtypes(architecture, capabilities).includes(value);
  }
  if (field.type && field.type !== 'float') return true;
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    (field.type === 'float' || Number.isInteger(value)) &&
    (name !== 'top_p' || value > 0) &&
    value >= (field.min ?? -Infinity) &&
    value <= (maximum(name, modelLabel(architecture), capabilities) ?? Infinity)
  );
}

export function launchGroups(
  model: Pick<Model, 'architecture' | 'dry_run'> & { capabilities?: ArchCapabilities | null },
) {
  const cap = model.capabilities;
  const resident = cap ? cap.uses_resident_states : model.architecture === 'qwen4_moe';
  const mtp = cap ? cap.supports_mtp : model.architecture === 'qwen4_moe';
  const externalDraft =
    !model.dry_run &&
    (cap
      ? cap.supports_external_draft
      : model.architecture !== 'hy_v4_flash' && model.architecture !== 'gpt_oss');
  const dflashBlock = cap ? cap.supports_dflash_block_size : model.architecture !== 'gpt_oss';
  return {
    main: [
      'max_batch_size',
      'kv_cache_dtype',
      'max_kv_pages',
      'gpu_memory_utilization',
      ...(resident ? ['max_resident_states'] : []),
      ...(mtp ? ['mtp_depth'] : []),
      ...(externalDraft ? ['dflash_model'] : []),
      ...(dflashBlock ? ['dflash_block_size'] : []),
    ],
    batchingSettings: [
      'enable_mixed_batch',
      'prewarm_graphs',
      'max_prefill_chunk',
      'max_prefill_chunk_with_decode',
      'decode_steps_per_prefill_chunk',
      'decode_recent_grace_steps',
      'short_prefill_fast_tokens',
      ...(resident ? ['prefix_coalesce_min_tokens'] : []),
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
  capabilities,
  optional = false,
  disabled = false,
  changed = false,
  choices,
}: {
  name: string;
  value?: Settings[string];
  onChange: (value: Settings[string]) => void;
  architecture: string;
  capabilities?: ArchCapabilities | null;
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
  const max = maximum(name, arch, capabilities);
  const options =
    choices ?? (name === 'log_format' ? ['text', 'json'] : kvCacheDtypes(architecture, capabilities));
  const fixed = name === 'kv_cache_dtype' && options.length === 1;
  return (
    <div className={'setting' + (changed ? ' changed' : '')}>
      <label htmlFor={id}>
        <span>{local(field.label)}</span>
        {changed && <i className="dot accent" />}
        {!optional && field.mode && (
          <span className={'setting-mode ' + field.mode} title={t(modeText[field.mode][1])}>
            {t(modeText[field.mode][0])}
          </span>
        )}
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
          value={fixed ? options[0] : String(value ?? '')}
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
      ) : name.endsWith('_bytes') ? (
        <ByteInput
          id={id}
          name={name}
          label={fieldLabel(name)}
          value={value}
          min={field.min}
          max={max}
          optional={optional}
          disabled={disabled}
          onChange={onChange}
        />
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
