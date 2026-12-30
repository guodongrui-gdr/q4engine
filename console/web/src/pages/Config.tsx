import { useEffect, useState, type FormEvent } from 'react';
import { useMutation } from '@tanstack/react-query';
import { ArrowRight, CloudCog, RefreshCw, Search, Settings2, ShieldCheck } from 'lucide-react';
import { api, errorText, queries } from '../api';
import { useUnsavedGuard } from '../App';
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
import {
  configGroups,
  displayValue,
  fieldLabel,
  isValidSetting,
  makePatch,
  Setting,
} from '../components/Settings';

import { ConfigBudget } from '../components/ConfigBudget';
import { ConfigPreview } from '../components/ConfigPreview';
import { ConfigurationHistory } from '../components/Events';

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
    onSuccess: applied,
    onError: (err) => {
      setMessage({ success: false, text: errorText(err) });
      setPreview(null);
    },
  });
  function applied(next: ConfigData) {
    load(next);
    setMessage({ success: true, text: t('applied') + ' · r' + next.revision });
    queries.setQueryData(['config', next.run_id, next.revision], next);
    void queries.invalidateQueries({ queryKey: ['operations'] });
  }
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
  const invalid = Object.keys(patch).filter(
    (k) => !isValidSetting(k, patch[k], base!.architecture, s.capabilities),
  );
  const dirty =
    !!base && Object.keys(base.settings).some((key) => String(draft[key]) !== String(base.settings[key]));
  useUnsavedGuard(dirty);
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
  const sections = configGroups(base?.architecture ?? '', s.capabilities).map(([key, names]) => {
    const fields = names.filter(
      (name) =>
        Object.hasOwn(draft, name) &&
        (name + ' ' + fieldLabel(name)).toLowerCase().includes(search.toLowerCase().trim()),
    );
    if (!fields.length) return null;
    return (
      <Panel key={key} title={t(key)}>
        <div className="field-grid">
          {fields.map((name) => (
            <Setting
              key={name}
              name={name}
              value={draft[name]}
              architecture={base?.architecture ?? ''}
              capabilities={s.capabilities}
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
        <ConfigurationHistory
          onApplied={applied}
          disabled={!base || dirty || stale || locked || waiting || result.isFetching}
        />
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
              <ConfigBudget base={base} />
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
                          {displayValue(base.settings[k], k)} <ArrowRight size={13} />{' '}
                          {displayValue(patch[k], k)}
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
        <ConfigPreview
          base={base}
          preview={preview}
          patch={patch}
          busy={apply.isPending}
          onClose={() => setPreview(null)}
          onApply={() => apply.mutate()}
        />
      )}
    </>
  );
}
