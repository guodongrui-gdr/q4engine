import { bytes, dash, modelLabel, num, width } from '../format';
import { useText } from '../i18n';
import type { Config } from '../types';
import { Label } from './UI';

function amount(config: Config, key: string) {
  const value = config.budget?.[key];
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

// Draft memory and recurrent state are already included in the six allocation groups.
export function allocationGroups(config: Config) {
  const state = modelLabel(config.architecture) === 'Qwen4' ? 'configState' : 'configSliding';
  const groups = [
    ['total_vram_weights_bytes', 'configWeights', 'accent'],
    ['kv_cache_bytes', 'cache', 'violet'],
    ['resident_state_bytes', state, 'blue'],
    ['scratch_arena_bytes', 'configScratch', 'amber'],
    ['ple_staging_device_bytes', 'configStaging', 'teal'],
    ['cuda_graph_overhead_bytes', 'configGraph', 'muted'],
  ] as const;
  const entries = groups.map(([key, title, color]) => ({ key, title, color, value: amount(config, key) }));
  const total = config.estimated_vram_bytes;
  const complete =
    total > 0 &&
    entries.every((e) => e.value !== null) &&
    entries.reduce((sum, e) => sum + (e.value ?? 0), 0) === total;
  return { entries, complete, total };
}

function quantity(value: number | null) {
  return value === null ? dash : <span title={num(value) + ' bytes'}>{bytes(value)}</span>;
}

export function ConfigBudget({ base, preview }: { base: Config; preview?: Config }) {
  const t = useText();
  const config = preview ?? base;
  const { entries, complete, total } = allocationGroups(config);
  const hasDraft = base.speculation_available || config.speculation_available;
  const draft = amount(config, 'draft_bytes');
  const gdn = amount(config, 'gdn_recurrent_state_bytes');
  function values(key: string, value: number | null) {
    return (
      <dd>
        {preview && <>{quantity(amount(base, key))} → </>}
        {quantity(value)}
      </dd>
    );
  }

  if (!base.budget && !preview?.budget) return <p className="caption">{t('configBudgetMissing')}</p>;
  return (
    <details className="config-budget">
      <summary>{t('configBudget')}</summary>
      {preview && <p className="caption">{t('configBudgetCompare')}</p>}
      {complete && (
        <div className="budget-meter" aria-hidden>
          {entries.map(({ key, color, value }) => (
            <span
              key={key}
              style={{ width: width((value ?? 0) / total), background: 'var(--' + color + ')' }}
            />
          ))}
        </div>
      )}
      <dl className="rows">
        {entries.map(({ key, title, color, value }) => (
          <div key={key}>
            <dt>
              <Label color={'var(--' + color + ')'}>{t(title)}</Label>
            </dt>
            {values(key, value)}
          </div>
        ))}
        {gdn !== null && (
          <div className="budget-subset">
            <dt>{t('configGdn')}</dt>
            {values('gdn_recurrent_state_bytes', gdn)}
          </div>
        )}
        {(hasDraft || !!draft) && (
          <div className="budget-subset">
            <dt>{t('configDraft')}</dt>
            {values('draft_bytes', draft)}
          </div>
        )}
      </dl>
      {hasDraft && draft === null && <p className="caption">{t('configDraftMissing')}</p>}
    </details>
  );
}
