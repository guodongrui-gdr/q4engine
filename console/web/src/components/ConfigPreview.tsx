import { ArrowRight, Check } from 'lucide-react';
import { gib, metric, num } from '../format';
import { useText } from '../i18n';
import { useLive } from '../live';
import type { Config, Settings, Preview } from '../types';
import { ConfigBudget } from './ConfigBudget';
import { displayValue, fieldLabel } from './Settings';
import { Badge, Dialog, Notice, Rows, Spinner } from './UI';

const modeText = {
  online: ['modeOnline', 'onlineHint'],
  drain: ['modeDrain', 'drainHint'],
  rebuild: ['modeRebuild', 'rebuildHint'],
} as const;

export function ConfigPreview({
  base,
  preview,
  patch = {},
  busy,
  onClose,
  onApply,
}: {
  base: Config;
  preview: Preview;
  patch?: Settings;
  busy: boolean;
  onClose: () => void;
  onApply: () => void;
}) {
  const t = useText();
  const { snapshot: s, connected } = useLive();
  const stale =
    s.run_id !== base.run_id ||
    s.revision !== base.revision ||
    preview.run_id !== base.run_id ||
    preview.revision !== base.revision ||
    preview.model_id !== base.model_id;
  const locked = !connected || !s.admin || s.phase !== 'idle';
  return (
    <Dialog
      className="config-preview-dialog"
      title={t('preflightTitle')}
      busy={busy}
      onClose={onClose}
      footer={
        <>
          <button className="button" onClick={onClose} disabled={busy}>
            {t('cancel')}
          </button>
          <button className="button primary" onClick={onApply} disabled={busy || locked || stale}>
            {busy ? <Spinner /> : <Check size={16} />}
            {busy ? t(s.phase === 'idle' ? 'applying' : s.phase) : t('apply')}
          </button>
        </>
      }
    >
      <Rows
        values={[
          [t('model'), base.model_id + ' · r' + base.revision],
          ...(base.run_id ? [[t('runId'), base.run_id] as const] : []),
          [
            t('mode'),
            <Badge tone={preview.mode === 'online' ? 'green' : 'amber'}>
              {t(modeText[preview.mode][0])}
            </Badge>,
          ],
          [
            t('vramEstimate'),
            gib(base.estimated_vram_bytes) + ' → ' + gib(preview.estimated_vram_bytes) + ' GiB',
          ],
          [t('active'), num(metric(s, 'scheduler_active_requests'))],
        ]}
      />
      <ConfigBudget base={base} preview={preview} />
      <Notice tone={preview.mode === 'online' ? 'blue' : 'amber'}>
        {t(modeText[preview.mode][1])} {t('estimateNote')}
      </Notice>
      {!preview.persistent && <Notice>{t('nonPersistent')}</Notice>}
      {stale && !busy && <Notice tone="red">{t('staleConfig')}</Notice>}
      <h3>{t('preflightChange')}</h3>
      <div className="change-list">
        {Object.keys(preview.settings)
          .filter((k) => Object.hasOwn(patch, k) || preview.settings[k] !== base.settings[k])
          .map((k) => (
            <div key={k}>
              <span>{fieldLabel(k)}</span>
              <strong>
                {displayValue(base.settings[k], k)}
                <ArrowRight size={13} />
                {displayValue(preview.settings[k], k)}
              </strong>
              {Object.hasOwn(patch, k) && preview.settings[k] !== patch[k] && (
                <small>
                  {t('requestedValue')} · {displayValue(patch[k], k)}
                </small>
              )}
            </div>
          ))}
      </div>
    </Dialog>
  );
}
