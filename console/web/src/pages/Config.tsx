import { useEffect, useState, type FormEvent } from 'react';
import { useMutation } from '@tanstack/react-query';
import { ArrowRight, Check, CloudCog, RefreshCw, Search, Settings2, ShieldCheck } from 'lucide-react';
import { api, errorText, queries } from '../api';
import { useConfig, useLive } from '../live';
import { gib, managementHint, metric, num } from '../format';
import { useText } from '../i18n';
import type { Config as ConfigData, Settings, Preview } from '../types';
import {
  Badge,
  Dialog,
  Empty,
  Heading,
  Loading,
  Notice,
  Panel,
  Rows,
  Spinner,
  TextLink,
} from '../components/UI';
import { displayValue, fieldLabel, groups, isValidSetting, makePatch, Setting } from '../components/Settings';

const modeText = {
  online: ['modeOnline', 'onlineHint'],
  drain: ['modeDrain', 'drainHint'],
  rebuild: ['modeRebuild', 'rebuildHint'],
} as const;

export default function Config() {
  const t = useText();
  const { snapshot: s, connected } = useLive();
  const result = useConfig();
  const [base, setBase] = useState<ConfigData>();
  const [draft, setDraft] = useState<Settings>({});
  const [search, setSearch] = useState('');
  const [preview, setPreview] = useState<Preview | null>(null);
  const [discard, setDiscard] = useState(false);
  const [message, setMessage] = useState<{ text: string; success: boolean } | null>(null);
  const validate = useMutation({
    mutationFn: (patch: Settings) =>
      api<Preview>('config/validate', { patch, run_id: base!.run_id, revision: base!.revision }),
    onSuccess: (result) => setPreview(result),
  });
  const apply = useMutation({
    mutationFn: () => api<ConfigData>('config/reload', { ticket: preview!.ticket }),
    onSuccess: (next) => {
      load(next);
      setMessage({ success: true, text: t('applied') + ' · r' + next.revision });
      queries.setQueryData(['config', next.run_id, next.revision], next);
    },
    onError: (err) => {
      setMessage({ success: false, text: errorText(err) });
      setPreview(null);
    },
  });
  function load(data: ConfigData) {
    setBase(data);
    setDraft(data.settings);
    setPreview(null);
    setMessage(null);
    validate.reset();
  }
  useEffect(() => {
    if (!base && result.data) load(result.data);
  }, [result.data, base]);
  useEffect(() => {
    if ((!connected || !s.admin) && !apply.isPending) setPreview(null);
  }, [connected, s.admin, apply.isPending]);
  const patch = base ? makePatch(draft, base.settings) : {};
  const invalid = Object.keys(patch).filter((k) => !isValidSetting(k, patch[k], base!.architecture));
  const dirty =
    !!base && Object.keys(base.settings).some((key) => String(draft[key]) !== String(base.settings[key]));
  const stale = !!base && (s.run_id !== base.run_id || s.revision !== base.revision);
  const locked = !connected || !s.admin || s.phase !== 'idle';
  const waiting = validate.isPending || apply.isPending;
  function change(key: string, value: Settings[string]) {
    setDraft({ ...draft, [key]: value });
    setPreview(null);
    setMessage(null);
    validate.reset();
  }
  function submit(event: FormEvent) {
    event.preventDefault();
    if (!Object.keys(patch).length || invalid.length || waiting || locked || stale) return;
    setMessage(null);
    validate.mutate(patch);
  }
  async function reload() {
    setDiscard(false);
    const read = await result.refetch();
    if (read.data && !read.error) load(read.data);
  }
  const sections = Object.entries(groups).map(([key, names]) => {
    const fields = names.filter(
      (name) =>
        Object.hasOwn(draft, name) &&
        (name + ' ' + fieldLabel(name)).toLowerCase().includes(search.toLowerCase().trim()),
    );
    if (!fields.length) return null;
    return (
      <Panel key={key} title={t(key as keyof typeof groups)}>
        <div className="field-grid">
          {fields.map((name) => (
            <Setting
              key={name}
              name={name}
              value={draft[name]}
              architecture={base?.architecture ?? ''}
              disabled={locked || waiting || (name === 'speculation_enabled' && !base?.speculation_available)}
              changed={Object.hasOwn(patch, name)}
              onChange={(v) => change(name, v)}
            />
          ))}
        </div>
        {key === 'speculative' && !base?.speculation_available && (
          <p className="caption">{t('noDraftWarning')}</p>
        )}
      </Panel>
    );
  });
  const names = Object.keys(patch);
  return (
    <>
      <Heading title={t('config')}>
        <div className="search-field">
          <Search size={15} />
          <input
            type="search"
            aria-label={t('searchSetting')}
            placeholder={t('searchSetting')}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
        <button
          className="button"
          disabled={locked || waiting || result.isFetching}
          onClick={() => (dirty ? setDiscard(true) : void reload())}
        >
          <RefreshCw size={14} />
          {t('refreshConfig')}
        </button>
      </Heading>
      {result.error && <Notice tone="red">{errorText(result.error)}</Notice>}
      {message && (!message.success || !stale) && (
        <Notice tone={message.success ? 'green' : 'red'}>{message.text}</Notice>
      )}
      {stale && !waiting && <Notice>{t('staleConfig')}</Notice>}
      {base?.persistent === false && <Notice>{t('nonPersistent')}</Notice>}
      {!base && !s.admin ? (
        <Empty icon={CloudCog} title={managementHint(s)}>
          <TextLink href="#/models">{t('models')}</TextLink>
        </Empty>
      ) : !base ? (
        result.isFetching && <Loading />
      ) : (
        <form className="settings-layout" onSubmit={submit}>
          <div className="stack settings-content">
            {sections.some(Boolean) ? sections : <Empty icon={Search} title={t('filterNoResults')} />}
          </div>
          <div className="settings-preview stack">
            <Panel
              title={t('rootConfig')}
              icon={Settings2}
              action={<Badge tone="blue">r{base.revision}</Badge>}
            >
              <Rows
                values={[
                  [t('model'), base.model_id],
                  [t('vramEstimate'), gib(base.estimated_vram_bytes) + ' GiB'],
                  [t('persistent'), t(base.persistent ? 'enabled' : 'disabled')],
                  [t('active'), num(metric(s, 'scheduler_active_requests'))],
                ]}
              />
              <p className="caption">{t('batchNotice')}</p>
              <TextLink href="#/models">{t('models')}</TextLink>
            </Panel>
            <Panel
              title={t('unsavedChanges')}
              action={<Badge tone={names.length ? 'amber' : 'muted'}>{names.length}</Badge>}
            >
              <div className="stack">
                {names.length ? (
                  <div className="change-list">
                    {names.map((k) => (
                      <div key={k}>
                        <span>{fieldLabel(k)}</span>
                        <strong>
                          {displayValue(base.settings[k])} <ArrowRight size={13} /> {displayValue(patch[k])}
                        </strong>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="caption">{t('noChanges')}</p>
                )}
                {!!invalid.length && (
                  <Notice tone="red">
                    {invalid.map(fieldLabel).join(', ')} · {t('badSetting')}
                  </Notice>
                )}
                {validate.error && (
                  <Notice tone="red">
                    {t('preflightFail')} {errorText(validate.error)}
                  </Notice>
                )}
                <div className="actions">
                  <button
                    className="button"
                    type="button"
                    disabled={!dirty || waiting}
                    onClick={() => load(base)}
                  >
                    {t('reset')}
                  </button>
                  <button
                    type="submit"
                    disabled={!names.length || !!invalid.length || waiting || locked || stale}
                    className="button primary"
                  >
                    {validate.isPending ? <Spinner /> : <ShieldCheck size={15} />}
                    {t('validate')}
                  </button>
                </div>
              </div>
            </Panel>
          </div>
        </form>
      )}
      {discard && (
        <Dialog
          title={t('discardChanges')}
          onClose={() => setDiscard(false)}
          footer={
            <>
              <button className="button" onClick={() => setDiscard(false)}>
                {t('cancel')}
              </button>
              <button className="button danger" onClick={reload}>
                {t('discardChanges')}
              </button>
            </>
          }
        >
          <p>{t('discardHint')}</p>
        </Dialog>
      )}
      {preview && base && (
        <Dialog
          title={t('preflightTitle')}
          busy={apply.isPending}
          onClose={() => setPreview(null)}
          footer={
            <>
              <button className="button" onClick={() => setPreview(null)} disabled={apply.isPending}>
                {t('cancel')}
              </button>
              <button
                className="button primary"
                onClick={() => apply.mutate()}
                disabled={apply.isPending || locked || stale}
              >
                {apply.isPending ? <Spinner /> : <Check size={16} />}
                {apply.isPending ? t(s.phase === 'idle' ? 'applying' : s.phase) : t('apply')}
              </button>
            </>
          }
        >
          <Rows
            values={[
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
          <Notice tone={preview.mode === 'online' ? 'blue' : 'amber'}>
            {t(modeText[preview.mode][1])} {t('estimateNote')}
          </Notice>
          {!preview.persistent && <Notice>{t('nonPersistent')}</Notice>}
          {stale && !apply.isPending && <Notice tone="red">{t('staleConfig')}</Notice>}
          <h3>{t('preflightChange')}</h3>
          <div className="change-list">
            {Object.keys(preview.settings)
              .filter((k) => names.includes(k) || preview.settings[k] !== base.settings[k])
              .map((k) => (
                <div key={k}>
                  <span>{fieldLabel(k)}</span>
                  <strong>
                    {displayValue(base.settings[k])}
                    <ArrowRight size={13} />
                    {displayValue(preview.settings[k])}
                  </strong>
                  {Object.hasOwn(patch, k) && preview.settings[k] !== patch[k] && (
                    <small>
                      {t('requestedValue')} · {displayValue(patch[k])}
                    </small>
                  )}
                </div>
              ))}
          </div>
        </Dialog>
      )}
    </>
  );
}
