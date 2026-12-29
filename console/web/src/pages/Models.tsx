import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Boxes,
  Box,
  Check,
  ChevronDown,
  Cpu,
  FolderSearch,
  Play,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Square,
  ArrowRightLeft,
} from 'lucide-react';
import { api, errorText, queries } from '../api';
import { useConfig, useLive } from '../live';
import { useText } from '../i18n';
import { dash, duration, gib, metric, modelLabel, num, serviceState, statusTone } from '../format';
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
import { launchGroups, Setting, settingsForLaunch } from '../components/Settings';
import type { Model, Models as Catalog, ProcessAction, ProcessInfo, Settings } from '../types';

interface Action {
  action: ProcessAction;
  model_id?: string;
  previous?: string | null;
  pid: number | null;
}

const actionNames = {
  start: 'startConfirm',
  stop: 'stopConfirm',
  restart: 'restartConfirm',
  switch: 'switch',
  restore: 'restore',
} as const;

function ProfileDialog({
  model,
  drafts,
  onClose,
  onSave,
  locked,
}: {
  model: Model;
  drafts: Catalog['drafts'];
  onClose: () => void;
  onSave: (updated: Model) => void;
  locked: boolean;
}) {
  const t = useText();
  const [values, setValues] = useState<Settings>(model.options);
  const sections = launchGroups(model);
  const options = settingsForLaunch(values, sections);
  const save = useMutation({
    mutationFn: () => api<Model>('models/save', { id: model.id, options }),
    onSuccess: onSave,
  });
  const draftIds = drafts.filter((d) => d.architecture === model.architecture).map((d) => d.id);
  function setting(name: string) {
    return (
      <Setting
        key={name}
        name={name}
        architecture={model.architecture}
        value={values[name]}
        optional
        choices={name === 'dflash_model' ? draftIds : undefined}
        disabled={locked || save.isPending || (name === 'dflash_model' && !draftIds.length && !values[name])}
        onChange={(v) => {
          setValues({ ...values, [name]: v });
          save.reset();
        }}
      />
    );
  }
  const conflict =
    values.max_kv_pages && values.gpu_memory_utilization
      ? 'optionConflict'
      : values.dflash_model && Number(values.mtp_depth) > 0
        ? 'draftConflict'
        : null;
  return (
    <Dialog
      title={t('launchSettings')}
      className="profile-dialog"
      onClose={onClose}
      busy={save.isPending}
      footer={
        <>
          {conflict && <Notice tone="red">{t(conflict)}</Notice>}
          {save.error && <Notice tone="red">{errorText(save.error)}</Notice>}
          <button
            className="button quiet"
            disabled={locked || save.isPending}
            onClick={() => {
              setValues({});
              save.reset();
            }}
          >
            {t('resetOptions')}
          </button>
          <button className="button" disabled={save.isPending} onClick={onClose}>
            {t('cancel')}
          </button>
          <button
            className="button primary"
            disabled={!!conflict || save.isPending || locked}
            type="submit"
            form="profile"
          >
            {save.isPending ? <Spinner /> : <Check size={15} />}
            {t('save')}
          </button>
        </>
      }
    >
      <h3 className="mono">{model.id}</h3>
      <p>
        {t('optionsNote')} {t('profileNote')}
      </p>
      <form
        id="profile"
        onInvalidCapture={(e) => {
          const section = (e.target as HTMLElement).closest('details');
          if (section) section.open = true;
        }}
        onSubmit={(e) => {
          e.preventDefault();
          if (!locked && !save.isPending && !conflict) save.mutate();
        }}
      >
        <div className="field-grid">{sections.main.map(setting)}</div>
        {(['batchingSettings', 'connectionSettings'] as const).map((section) => {
          const keys = sections[section];
          const count = keys.filter((k) => Object.hasOwn(options, k)).length;
          return (
            <details key={section} className="profile-section">
              <summary>
                {t(section)}
                <span className="caption">
                  {count ? t('customOptions', { n: count }) : t('defaultProfile')}
                </span>
                <ChevronDown size={16} />
              </summary>
              <div className="field-grid">{keys.map(setting)}</div>
            </details>
          );
        })}
      </form>
    </Dialog>
  );
}

export default function Models() {
  const t = useText();
  const { snapshot: s, connected } = useLive();
  const [profile, setProfile] = useState<Model | null>(null);
  const [action, setAction] = useState<Action | null>(null);
  const [saved, setSaved] = useState('');
  const process = s.process;
  const activeId = process.managed ? process.model_id : s.online ? s.model_id : null;
  const running = process.managed && !!process.pid;
  const { data: config } = useConfig();
  const list = useQuery({
    queryKey: ['models'],
    queryFn: ({ signal }) => api<Catalog>('models', undefined, signal),
  });
  const execute = useMutation({
    mutationFn: (cmd: Action) =>
      api<ProcessInfo>('models/action', { action: cmd.action, model_id: cmd.model_id }),
    onSettled: () => {
      setAction(null);
      void queries.invalidateQueries({ queryKey: ['models'] });
      void queries.invalidateQueries({ queryKey: ['config'] });
    },
  });
  function ask(kind: ProcessAction, model_id?: string) {
    execute.reset();
    setSaved('');
    setAction({ action: kind, model_id, previous: activeId, pid: process.pid });
  }

  const busy =
    execute.isPending ||
    process.state === 'starting' ||
    process.state === 'loading' ||
    process.state === 'stopping' ||
    (s.phase !== 'idle' && s.phase !== 'failed');
  const locked = busy || !connected || !process.managed;
  const stale = !!action && (action.pid !== process.pid || action.previous !== activeId);
  const models = list.data?.models ?? [];
  const restore = process.last_good_model_id;
  const targetId = action?.action === 'restore' ? restore : action?.model_id;
  const target = models.find((m) => m.id === targetId);
  const deadline = config?.settings.shutdown_timeout_ms;
  const stopping = action && ['restart', 'switch', 'stop'].includes(action.action);
  const lastError = execute.error ? errorText(execute.error) : process.error;
  const current = s.online && s.model_id;
  const architecture = modelLabel(s.architecture);
  return (
    <>
      <Heading title={t('models')}>
        <button className="button" onClick={() => void list.refetch()} disabled={list.isFetching}>
          {list.isFetching ? <Spinner /> : <FolderSearch size={16} />}
          {t('scan')}
        </button>
      </Heading>
      {!process.managed && <Notice tone="blue">{t('externalHint')}</Notice>}
      {lastError && <Notice tone="red">{lastError}</Notice>}
      {saved && (
        <Notice tone="green">
          {saved} · {t('optionsSaved')}
        </Notice>
      )}
      {execute.isSuccess && !lastError && (
        <Notice tone="green">{t(execute.data.state === 'stopped' ? 'stopOk' : 'startOk')}</Notice>
      )}
      <Panel
        title={t('instance')}
        icon={Cpu}
        className="process-panel"
        action={
          <div className="flex wrap">
            <Badge>{t(process.managed ? 'managed' : 'external')}</Badge>
            <Badge tone={statusTone(s)} dot>
              {t(serviceState(s))}
            </Badge>
          </div>
        }
      >
        <div className="process-strip">
          <div>
            <h3>{activeId || process.target_model_id || t('noModel')}</h3>
            <div className="caption flex wrap">
              {s.engine_url && (
                <span>
                  {t('serverEndpoint')} · {s.engine_url}
                </span>
              )}
              {!!process.pid && <span>PID {process.pid}</span>}
              {(process.dry_run || (s.dry_run && activeId)) && <Badge tone="amber">{t('simulated')}</Badge>}
            </div>
          </div>
          <div className="actions">
            {current && s.admin && (
              <a href="#/config" className="button">
                <SlidersHorizontal size={15} />
                {t('config')}
              </a>
            )}
            {running && (
              <>
                <button
                  className="button"
                  disabled={locked}
                  onClick={() => ask('restart', process.model_id!)}
                >
                  <RotateCcw size={15} />
                  {t('restart')}
                </button>
                <button
                  className="button danger"
                  disabled={locked}
                  onClick={() => ask('stop', process.model_id!)}
                >
                  <Square size={14} />
                  {t('stop')}
                </button>
              </>
            )}
            {!running && process.managed && restore && (
              <button className="button" disabled={locked} onClick={() => ask('restore')}>
                <RotateCcw size={15} />
                {t('restore')}
              </button>
            )}
          </div>
        </div>
        {(activeId || running) && (
          <div className="model-stats">
            <div>
              <span>{t('architecture')}</span>
              <strong>{architecture}</strong>
            </div>
            <div>
              <span>{t('active')}</span>
              <strong>{num(metric(s, 'scheduler_active_requests'))}</strong>
            </div>
            <div>
              <span>{t('cacheType')}</span>
              <strong>{String(config?.settings.kv_cache_dtype ?? dash).toUpperCase()}</strong>
            </div>
            <div>
              <span>{t('vramEstimate')}</span>
              <strong>{config ? gib(config.estimated_vram_bytes) + ' GiB' : dash}</strong>
            </div>
          </div>
        )}
        {busy && (
          <div className="operation">
            <Spinner />
            {t(process.state === 'stopping' ? 'waitingExit' : 'launchBusy')} {process.target_model_id}
          </div>
        )}
      </Panel>
      <div className="model-list-head">
        <h2>
          {t('localModels')} <Badge>{models.length}</Badge>
        </h2>
        {s.ready && <TextLink href="#/chat">{t('startChat')}</TextLink>}
      </div>
      {list.isPending ? (
        <Loading />
      ) : list.error ? (
        <Notice tone="red">{errorText(list.error)}</Notice>
      ) : !models.length ? (
        <Empty icon={Boxes} title={t('noDiscovered')}>
          <small>{t('discoveryHint')}</small>
        </Empty>
      ) : (
        <div className="model-list">
          {models.map((m) => {
            const current = activeId === m.id;
            const opts = Object.keys(m.options);
            return (
              <article
                key={m.id}
                className={'panel model-entry' + (current ? ' current-model' : '')}
                data-model={m.id}
              >
                <div className="model-entry-title">
                  <div className="model-icon">
                    <Box size={21} />
                  </div>
                  <div>
                    <h3>{m.id}</h3>
                    <div className="flex wrap">
                      {current && (
                        <Badge tone="green" dot>
                          {t('activeModel')}
                        </Badge>
                      )}
                      {m.dry_run && <Badge tone="amber">{t('simulated')}</Badge>}
                      {!m.available && <Badge tone="red">{t('unavailable')}</Badge>}
                      <span className="caption">{modelLabel(m.architecture)}</span>
                    </div>
                  </div>
                </div>
                <div className="model-path" title={m.path}>
                  {m.dry_run ? t('dryLaunch') : m.path}
                </div>
                {m.error && <span className="caption red">{m.error}</span>}
                {opts.length > 0 && (
                  <div className="model-options">
                    {opts.map((key) => (
                      <span key={key}>
                        {key} · {String(m.options[key])}
                      </span>
                    ))}
                  </div>
                )}
                <div className="model-entry-actions">
                  <span className="caption">
                    {opts.length ? t('customOptions', { n: opts.length }) : t('defaultProfile')}
                  </span>
                  <div className="actions">
                    {process.managed && (
                      <button
                        className="button"
                        onClick={() => {
                          setSaved('');
                          setProfile(m);
                        }}
                        disabled={locked || !m.available}
                      >
                        <Settings2 size={15} />
                        {t('launchSettings')}
                      </button>
                    )}
                    {!current && process.managed && (
                      <button
                        className="button primary"
                        onClick={() => ask(running ? 'switch' : 'start', m.id)}
                        disabled={locked || !m.available}
                      >
                        {running ? <ArrowRightLeft size={15} /> : <Play size={15} />}
                        {t(running ? 'switch' : 'start')}
                      </button>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
      {profile && (
        <ProfileDialog
          model={profile}
          drafts={list.data?.drafts ?? []}
          locked={locked}
          onClose={() => setProfile(null)}
          onSave={(updated) => {
            queries.setQueryData<Catalog>(
              ['models'],
              (previous) =>
                previous && {
                  ...previous,
                  models: previous.models.map((m) => (m.id === updated.id ? updated : m)),
                },
            );
            setSaved(updated.id);
            setProfile(null);
            void list.refetch();
          }}
        />
      )}
      {action && (
        <Dialog
          title={t(actionNames[action.action])}
          busy={execute.isPending}
          onClose={() => setAction(null)}
          footer={
            <>
              <button className="button" disabled={execute.isPending} onClick={() => setAction(null)}>
                {t('cancel')}
              </button>
              <button
                className={'button ' + (stopping ? 'danger' : 'primary')}
                disabled={locked || stale}
                onClick={() => execute.mutate(action)}
              >
                {execute.isPending && <Spinner />}
                {t('confirmService')}
              </button>
            </>
          }
        >
          <Rows
            values={[
              ...(stopping
                ? [
                    [t('activeModel'), action.previous] as const,
                    [t('active'), num(metric(s, 'scheduler_active_requests'))] as const,
                    [
                      t('shutdownDeadline'),
                      typeof deadline === 'number' ? duration(deadline) : dash,
                    ] as const,
                  ]
                : []),
              ...(action.action !== 'stop'
                ? [
                    [t('selectedModel'), targetId] as const,
                    [t('modelPath'), target?.dry_run ? t('dryLaunch') : target?.path || dash] as const,
                  ]
                : []),
            ]}
          />
          <Notice tone={stopping ? 'amber' : 'blue'}>
            {t(action.action === 'stop' ? 'stopHint' : stopping ? 'switchHint' : 'startHint')}
          </Notice>
          {stopping && s.persistent === false && <Notice>{t('nonPersistent')}</Notice>}
          {stale && !execute.isPending && <Notice>{t('staleConfig')}</Notice>}
          {execute.isPending && (
            <div className="operation">
              <Spinner />
              {t(
                process.state === 'stopping' || action.action === 'stop' ? 'waitingExit' : 'launchBusy',
              )}{' '}
              {process.target_model_id}
            </div>
          )}
        </Dialog>
      )}
    </>
  );
}
