import { useState } from 'react';
import { dash, duration } from '../format';
import { useText } from '../i18n';
import { launchRows, type LaunchPreview } from '../launch';
import type { ProcessInfo } from '../types';
import { displayValue, fieldLabel } from './Settings';
import { Badge, Notice, Spinner } from './UI';
import './launch-preview.css';

export function LaunchComparison({ preview }: { preview: LaunchPreview }) {
  const t = useText();
  const [changesOnly, setChangesOnly] = useState(false);
  const rows = launchRows(preview);
  const changes = rows.filter((r) => r.changed);
  return (
    <section className="launch-comparison">
      {preview.pid !== null && !preview.current && <Notice>{t('modelNoCurrent')}</Notice>}
      {changes.length > 0 && (
        <label className="flex">
          <input type="checkbox" checked={changesOnly} onChange={(e) => setChangesOnly(e.target.checked)} />
          {t('modelShowChanges', { n: changes.length })}
        </label>
      )}
      {rows.length ? (
        <div role="region" aria-label={t('modelNextLaunch')} className="launch-table" tabIndex={0}>
          <table>
            <thead>
              <tr>
                <th scope="col">{t('modelParameter')}</th>
                {preview.current && <th scope="col">{t('modelCurrentValue')}</th>}
                <th scope="col">{t('modelNextLaunch')}</th>
              </tr>
            </thead>
            <tbody>
              {(changesOnly ? changes : rows).map((row) => (
                <tr key={row.key} data-setting={row.key} className={row.changed ? 'changed' : ''}>
                  <th scope="row">
                    {fieldLabel(row.key)}
                    {fieldLabel(row.key) !== row.key && <code>{row.key}</code>}
                  </th>
                  {preview.current && (
                    <td>{row.before === undefined ? dash : displayValue(row.before, row.key)}</td>
                  )}
                  <td>
                    {row.automatic
                      ? t('modelAutoSize')
                      : row.after === undefined
                        ? t('modelLaunchDefault')
                        : displayValue(row.after, row.key)}
                    {row.override && <Badge tone="blue">{t('modelSavedOverride')}</Badge>}
                    {row.dropped && <Badge tone="amber">{t('modelLostOverride')}</Badge>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <strong>{t('defaultProfile')}</strong>
      )}
      <small>{t('modelPreviewHint')}</small>
    </section>
  );
}

const progressLabels = {
  preparing: 'modelPreparing',
  stopping: 'waitingExit',
  waiting_gpu: 'modelWaitingGpu',
  spawning: 'modelSpawning',
  loading: 'modelLoading',
  checking_ready: 'launchBusy',
} as const;

export function LaunchProgress({ process, stopping }: { process: ProcessInfo; stopping: boolean }) {
  const t = useText();
  const stage =
    process.progress ??
    (stopping || process.state === 'stopping'
      ? 'stopping'
      : process.state === 'loading'
        ? 'loading'
        : 'preparing');
  return (
    <div className="operation launch-progress">
      <Spinner />
      <span role="status">{t(progressLabels[stage])}</span>
      {process.target_model_id && <span className="mono">{process.target_model_id}</span>}
      {process.elapsed_ms != null && (
        <span className="mono">{t('modelElapsed', { elapsed: duration(process.elapsed_ms) })}</span>
      )}
    </div>
  );
}
