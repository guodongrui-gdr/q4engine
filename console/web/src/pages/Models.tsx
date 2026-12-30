import { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Boxes,
  Box,
  Check,
  ChevronDown,
  Copy,
  Cpu,
  FileText,
  FolderSearch,
  Play,
  RefreshCw,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Square,
  ArrowRightLeft,
} from 'lucide-react';
import { api, ApiError, errorText, queries } from '../api';
import { staleLaunch, type LaunchPreview } from '../launch';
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
import { LaunchPresets } from '../components/LaunchPresets';
import { LaunchComparison, LaunchProgress } from '../components/LaunchPreview';
import type { EngineLog, Model, Models as Catalog, ProcessAction, ProcessInfo, Settings } from '../types';
import './models.css';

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

function EngineLogDialog({ onClose }: { onClose: () => void }) {
  const t = useText();
  const preRef = useRef<HTMLPreElement>(null);
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'error'>('idle');
  const log = useQuery({
    queryKey: ['models-log'],
    queryFn: ({ signal }) => api<EngineLog>('models/log', undefined, signal),
    staleTime: 0,
    gcTime: 0,
  });

  const lines = log.data?.lines ?? [];
  const text = lines.join('\n');

  useEffect(() => {
    if (preRef.current) {
      preRef.current.scrollTop = preRef.current.scrollHeight;
    }
  }, [text]);

  useEffect(() => {
    if (copyState === 'idle') return;
    const timer = window.setTimeout(() => setCopyState('idle'), 2000);
    return () => window.clearTimeout(timer);
  }, [copyState]);

  async function copyLog() {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopyState('copied');
    } catch {
      setCopyState('error');
    }
  }

  return (
    <Dialog
      title={t('engineLog')}
      className="log-dialog"
      onClose={onClose}
      footer={
        <>
          <button className="button" disabled={log.isFetching} onClick={() => void log.refetch()}>
            {log.isFetching ? <Spinner /> : <RefreshCw size={14} />}
            {t('refresh')}
          </button>
          <button
            className="button"
            disabled={!log.data?.enabled || !lines.length}
            onClick={() => void copyLog()}
          >
            {copyState === 'copied' ? <Check size={14} /> : <Copy size={14} />}
            {t(copyState === 'copied' ? 'copied' : copyState === 'error' ? 'copyError' : 'copy')}
          </button>
          <button className="button primary" onClick={onClose}>
            {t('close')}
          </button>
        </>
      }
    >
      <p className="caption">{t('engineLogReadonly')}</p>
      {log.isPending ? (
        <Loading />
      ) : log.error ? (
        <Notice tone="red">{errorText(log.error)}</Notice>
      ) : !log.data.enabled ? (
        <Notice tone="blue">{t('engineLogDisabled')}</Notice>
      ) : (
        <>
          <div className="log-meta flex wrap">
            <span className="caption">{t('engineLogLines', { n: lines.length })}</span>
            {log.data.truncated && <Badge tone="amber">{t('engineLogTruncated')}</Badge>}
          </div>
          {lines.length ? (
            <pre ref={preRef} className="engine-log-output" tabIndex={0}>
              {text}
            </pre>
          ) : (
            <Empty icon={FileText} title={t('engineLogEmpty')} />
          )}
        </>
      )}
    </Dialog>
  );
}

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
  const [presetBusy, setPresetBusy] = useState(false);
  const sections = launchGroups(model);
  const options = settingsForLaunch(values, sections);
  const save = useMutation({
    mutationFn: () => api<Model>('models/save', { id: model.id, options, expected_options: model.options }),
    onSuccess: onSave,
  });
  const busy = presetBusy || save.isPending;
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
        disabled={locked || busy || (name === 'dflash_model' && !draftIds.length && !values[name])}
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
      busy={busy}
      footer={
        <>
          {conflict && <Notice tone="red">{t(conflict)}</Notice>}
          {save.error && (
            <Notice tone="red">
              {save.error instanceof ApiError && save.error.status === 409
                ? t('modelSaveConflict')
                : errorText(save.error)}
            </Notice>
          )}
          <button
            className="button quiet"
            disabled={locked || busy}
            onClick={() => {
              setValues({});
              save.reset();
            }}
          >
            {t('resetOptions')}
          </button>
          <button className="button" disabled={busy} onClick={onClose}>
            {t('cancel')}
          </button>
          <button
            className="button primary"
            disabled={!!conflict || busy || locked}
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
      <LaunchPresets
        model={model}
        options={options}
        disabled={locked || save.isPending}
        conflict={!!conflict}
        onBusy={setPresetBusy}
        onLoad={(settings) => {
          setValues(settings);
          save.reset();
        }}
      />
      <form
        id="profile"
        onInvalidCapture={(e) => {
          const section = (e.target as HTMLElement).closest('details');
          if (section) section.open = true;
        }}
        onSubmit={(e) => {
          e.preventDefault();
          if (!locked && !busy && !conflict) save.mutate();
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
  const [logOpen, setLogOpen] = useState(false);
  const [saved, setSaved] = useState('');
  const process = s.process;
  const activeId = process.managed ? process.model_id : s.online ? s.model_id : null;
  const running = process.managed && !!process.pid;
  const { data: config } = useConfig();
  const list = useQuery({
    queryKey: ['models'],
    queryFn: ({ signal }) => api<Catalog>('models', undefined, signal),
  });
  const prepare = useMutation({
    mutationFn: (cmd: Action) =>
      api<LaunchPreview>('models/preview', { action: cmd.action, model_id: cmd.model_id }),
  });
  const execute = useMutation({
    mutationFn: ({ action, model_id, confirmation }: Action & { confirmation: string }) =>
      api<ProcessInfo>('models/action', { action, model_id, confirmation }),
    onSettled: () => {
      dismiss();
      void queries.invalidateQueries({ queryKey: ['models'] });
      void queries.invalidateQueries({ queryKey: ['config'] });
      void queries.invalidateQueries({ queryKey: ['operations'] });
    },
  });
  function ask(kind: ProcessAction, model_id?: string) {
    execute.reset();
    setSaved('');
    const cmd = { action: kind, model_id, previous: activeId, pid: process.pid };
    setAction(cmd);
    prepare.mutate(cmd);
  }
  function dismiss() {
    setAction(null);
    prepare.reset();
  }

  const changingProcess =
    !!process.progress ||
    process.state === 'starting' ||
    process.state === 'loading' ||
    process.state === 'stopping' ||
    ['starting', 'switching', 'restarting', 'stopping', 'loading'].includes(s.phase);
  const busy = execute.isPending || changingProcess || (s.phase !== 'idle' && s.phase !== 'failed');
  const locked = busy || !connected || !process.managed;
  const models = list.data?.models ?? [];
  const restore = process.last_good_model_id;
  const preview = prepare.data;
  const targetId = action?.action === 'restore' ? restore : action?.model_id;
  const target = models.find((m) => m.id === targetId);
  const stale =
    !!action &&
    (action.pid !== process.pid ||
      action.previous !== activeId ||
      (!!preview &&
        (preview.model_id !== targetId ||
          staleLaunch(preview, { pid: process.pid, run_id: s.run_id, revision: s.revision }))));
  const deadline = preview?.current?.shutdown_timeout_ms ?? config?.settings.shutdown_timeout_ms;
  const stopping = action && ['restart', 'switch', 'stop'].includes(action.action);
  const lastError =
    execute.error instanceof ApiError && execute.error.status === 0
      ? t('modelLaunchUnknown')
      : execute.error
        ? errorText(execute.error)
        : process.error;
  const current = s.online && s.model_id;
  const architecture = modelLabel(s.architecture);
  const benchmarking = s.phase === 'benchmarking';
  return (
    <>
      <Heading title={t('models')}>
        <button className="button" onClick={() => void list.refetch()} disabled={list.isFetching}>
          {list.isFetching ? <Spinner /> : <FolderSearch size={16} />}
          {t('scan')}
        </button>
      </Heading>
      {!process.managed && <Notice tone="blue">{t('externalHint')}</Notice>}
      {benchmarking && (
        <Notice tone="blue" action={<TextLink href="#/benchmark">{t('benchmark')}</TextLink>}>
          {t('modelBenchmarkingHint')}
        </Notice>
      )}
      {(lastError || process.state === 'failed') && (
        <Notice
          tone="red"
          action={
            <button className="button small" disabled={!connected} onClick={() => setLogOpen(true)}>
              <FileText size={14} />
              {t('engineLog')}
            </button>
          }
        >
          {lastError || t('failed')}
          {execute.error instanceof ApiError && execute.error.status === 409 && ' ' + t('modelConflict')}
        </Notice>
      )}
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
            <button className="button" disabled={!connected} onClick={() => setLogOpen(true)}>
              <FileText size={15} />
              {t('engineLog')}
            </button>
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
        {busy &&
          !action &&
          (changingProcess ? (
            <LaunchProgress process={process} stopping={s.phase === 'stopping'} />
          ) : benchmarking ? (
            <div className="operation">
              <Spinner />
              <span>{t('benchmarking')}</span>
              <TextLink href="#/benchmark">{t('benchmark')}</TextLink>
            </div>
          ) : (
            <div className="operation">
              <Spinner />
              {t(s.phase)}
            </div>
          ))}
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
                      {!!m.presets?.length && (
                        <span className="caption">{t('modelPresetCount', { n: m.presets.length })}</span>
                      )}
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
                    {t('modelNextLaunch')} ·{' '}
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
      {logOpen && <EngineLogDialog onClose={() => setLogOpen(false)} />}
      {profile && (
        <ProfileDialog
          model={{ ...profile, presets: models.find((m) => m.id === profile.id)?.presets }}
          drafts={list.data?.drafts ?? []}
          locked={locked}
          onClose={() => setProfile(null)}
          onSave={(updated) => {
            queries.setQueryData<Catalog>(
              ['models'],
              (previous) =>
                previous && {
                  ...previous,
                  models: previous.models.map((m) => (m.id === updated.id ? { ...m, ...updated } : m)),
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
          className="launch-dialog"
          busy={execute.isPending}
          onClose={dismiss}
          footer={
            <>
              <button className="button" disabled={execute.isPending} onClick={dismiss}>
                {t('cancel')}
              </button>
              <button
                className={'button ' + (stopping ? 'danger' : 'primary')}
                disabled={locked || stale || !preview?.confirmation}
                onClick={() => {
                  if (preview && !stale && !locked)
                    execute.mutate({ ...action, confirmation: preview.confirmation });
                }}
              >
                {(execute.isPending || prepare.isPending) && <Spinner />}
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
                    [t('queuedOne'), num(metric(s, 'admission_waiting_requests'))] as const,
                    [t('queuedTwo'), num(metric(s, 'scheduler_waiting_requests'))] as const,
                    ...(preview?.run_id ? [[t('runId'), preview.run_id] as const] : []),
                    ...(preview?.revision != null ? [[t('revision'), 'r' + preview.revision] as const] : []),
                    [
                      t('shutdownDeadline'),
                      typeof deadline === 'number' ? duration(deadline) : dash,
                    ] as const,
                  ]
                : []),
              ...(action.action !== 'stop'
                ? [
                    [t('selectedModel'), targetId] as const,
                    [
                      t('modelPath'),
                      (preview?.dry_run ?? target?.dry_run)
                        ? t('dryLaunch')
                        : preview?.path || target?.path || dash,
                    ] as const,
                  ]
                : []),
            ]}
          />
          <Notice tone={stopping ? 'amber' : 'blue'}>
            {t(action.action === 'stop' ? 'stopHint' : stopping ? 'switchHint' : 'startHint')}
          </Notice>
          {stopping && s.persistent === false && <Notice>{t('nonPersistent')}</Notice>}
          {prepare.error && (
            <Notice
              tone="red"
              action={
                <button className="button" disabled={locked || stale} onClick={() => prepare.mutate(action)}>
                  {t('retry')}
                </button>
              }
            >
              {errorText(prepare.error)}
            </Notice>
          )}
          {stale && !execute.isPending && <Notice>{t('modelConflict')}</Notice>}
          {execute.isPending ? (
            <LaunchProgress process={process} stopping={action.action === 'stop'} />
          ) : (
            preview && !stale && action.action !== 'stop' && <LaunchComparison preview={preview} />
          )}
        </Dialog>
      )}
    </>
  );
}
