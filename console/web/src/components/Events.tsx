import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { ArrowRight, ChevronLeft, ChevronRight, History, RefreshCw, Undo2 } from 'lucide-react';
import { api, errorText, queries } from '../api';
import {
  benchmarkModes,
  eligibleForRestore,
  getOperations,
  operationWindow,
  useEvents,
  useEventTitle,
  type EventFilter,
  type Operation,
} from '../events';
import { clock, exactTime, known } from '../format';
import type { Historical } from '../history';
import { useText } from '../i18n';
import { useConfig, useEngineState } from '../live';
import type { Config, Preview } from '../types';
import { ConfigPreview } from './ConfigPreview';
import { displayValue, fieldLabel } from './Settings';
import { Badge, Dialog, IconButton, Notice, Panel, Rows, Spinner } from './UI';
import './events.css';

interface RestoreOptions {
  disabled?: boolean;
  onApplied?: (config: Config) => void;
}

const results = {
  applied: ['eventApplied', 'green'],
  verified: ['eventVerified', 'green'],
  unchanged: ['eventUnchanged', 'muted'],
  unconfirmed: ['eventUnconfirmed', 'amber'],
  conflict: ['eventConflict', 'amber'],
  restart_required: ['eventRestart', 'red'],
  failed: ['failed', 'red'],
  raised: ['eventRaised', 'amber'],
  resolved: ['eventResolved', 'green'],
} as const;

function Outcome({ result }: { result: string }) {
  const t = useText();
  const [key, tone] = Object.hasOwn(results, result)
    ? results[result as keyof typeof results]
    : (['unknown', 'muted'] as const);
  return (
    <Badge tone={tone} dot>
      {t(key)}
    </Badge>
  );
}

function EventList({ items, select }: { items: Operation[]; select: (event: Operation) => void }) {
  const t = useText();
  const title = useEventTitle();
  if (!items.length) return <div className="caption">{t('eventEmpty')}</div>;
  return (
    <div className="event-list">
      {items.map((event) => {
        const summary = [
          event.model_id,
          event.target_model_id !== event.model_id && event.target_model_id,
          ...Object.keys(event.changes),
        ]
          .filter(Boolean)
          .join(' · ');
        return (
          <button className="event-row" type="button" key={event.id} onClick={() => select(event)}>
            <span className="mono caption" title={exactTime(event.ts)}>
              {clock(event.ts, true)}
            </span>
            <span className="event-message">
              <span>{title(event)}</span>
              {summary && (
                <small className="truncate" title={summary}>
                  {summary}
                </small>
              )}
            </span>
            <Outcome result={event.result} />
            <ChevronRight size={14} className="muted" />
          </button>
        );
      })}
    </div>
  );
}

function Restore({ event, disabled, onApplied }: RestoreOptions & { event: Operation }) {
  const t = useText();
  const s = useEngineState();
  const { data: current } = useConfig();
  const [preview, setPreview] = useState<{ base: Config; next: Preview }>();
  const check = useMutation({
    mutationFn: (base: Config) =>
      api<Preview>('operations/preview', {
        id: event.id,
        run_id: base.run_id,
        revision: base.revision,
      }),
    onSuccess: (next, base) => setPreview({ base, next }),
  });
  const apply = useMutation({
    mutationFn: (ticket: string) => api<Config>('config/reload', { ticket }),
    onSuccess: (data) => {
      queries.setQueryData(['config', data.run_id, data.revision], data);
      onApplied?.(data);
    },
    onSettled: () => {
      setPreview(undefined);
      void queries.invalidateQueries({ queryKey: ['operations'] });
    },
  });
  const eligible =
    !disabled && s.connected && s.admin && s.phase === 'idle' && eligibleForRestore(event, current);
  if (apply.isSuccess)
    return (
      <Notice tone="green">
        {t('applied')} · r{apply.data.revision}
      </Notice>
    );
  return (
    <div className="stack">
      {(check.error || apply.error) && <Notice tone="red">{errorText(check.error ?? apply.error)}</Notice>}
      <small>{t(eligible ? 'eventRestoreScope' : 'eventRestoreHint')}</small>
      <button
        type="button"
        className="button event-restore"
        disabled={!eligible || check.isPending || apply.isPending}
        onClick={() => {
          apply.reset();
          if (current && eligible) check.mutate(current);
        }}
      >
        {check.isPending ? <Spinner /> : <Undo2 size={15} />}
        {t('eventPreview')}
      </button>
      {preview && (
        <ConfigPreview
          base={preview.base}
          preview={preview.next}
          patch={Object.fromEntries(Object.entries(event.changes).map(([k, v]) => [k, v.old]))}
          busy={apply.isPending}
          onClose={() => setPreview(undefined)}
          onApply={() => {
            if (eligible && !apply.isPending) apply.mutate(preview.next.ticket);
          }}
        />
      )}
    </div>
  );
}

const modes = { online: 'modeOnline', drain: 'modeDrain', rebuild: 'modeRebuild' } as const;

export function EventDetails({
  event,
  events,
  onClose,
  ...options
}: RestoreOptions & { event: Operation; events?: Operation[]; onClose: () => void }) {
  const t = useText();
  const title = useEventTitle();
  const [selected, setSelected] = useState(event);
  const changes = Object.entries(selected.changes);
  const applied = selected.result === 'applied' || selected.result === 'verified';
  const revision = [selected.previous_revision, selected.revision]
    .filter(known)
    .map((n) => 'r' + n)
    .join(' → ');
  return (
    <Dialog title={t('eventDetail')} className="event-details" onClose={onClose}>
      {events && events.length > 1 && (
        <select
          aria-label={t('eventHistory')}
          value={selected.id}
          onChange={(e) => {
            const next = events.find((item) => item.id === e.target.value);
            if (next) setSelected(next);
          }}
        >
          {events.map((item) => (
            <option key={item.id} value={item.id}>
              {clock(item.ts, true)} · {title(item)}
            </option>
          ))}
        </select>
      )}
      <div className="spread wrap">
        <h3>{title(selected)}</h3>
        <Outcome result={selected.result} />
      </div>
      <Rows
        values={[
          [t('eventTime'), exactTime(selected.ts)],
          ...(selected.model_id ? [[t('model'), selected.model_id] as const] : []),
          ...(selected.target_model_id ? [[t('selectedModel'), selected.target_model_id] as const] : []),
          ...(selected.run_id ? [[t('runId'), selected.run_id] as const] : []),
          ...(revision ? [[t('revision'), revision] as const] : []),
          ...(selected.kind === 'config' && Object.hasOwn(modes, selected.mode)
            ? [[t('mode'), t(modes[selected.mode as keyof typeof modes])] as const]
            : []),
          ...(selected.kind === 'benchmark' && selected.mode
            ? [
                [
                  t('benchMode'),
                  Object.hasOwn(benchmarkModes, selected.mode)
                    ? t(benchmarkModes[selected.mode as keyof typeof benchmarkModes])
                    : selected.mode,
                ] as const,
              ]
            : []),
        ]}
      />
      {!!changes.length && (
        <>
          <h3>{t(applied ? 'eventDiff' : 'eventProposed')}</h3>
          <div className="change-list">
            {changes.map(([key, value]) => (
              <div key={key}>
                <span>
                  {fieldLabel(key)} <small className="mono">{key}</small>
                </span>
                <strong>
                  {displayValue(value.old, key)} <ArrowRight size={13} /> {displayValue(value.new, key)}
                </strong>
              </div>
            ))}
          </div>
        </>
      )}
      {selected.kind === 'config' && applied && <Restore key={selected.id} event={selected} {...options} />}
      {selected.kind === 'benchmark' && (
        <a className="text-link" href="#/benchmark" onClick={onClose}>
          {t('eventBenchmarkView')} <ChevronRight size={14} />
        </a>
      )}
      <a className="text-link" href={operationWindow(selected)} onClick={onClose}>
        {t('eventCompare')} <ChevronRight size={14} />
      </a>
    </Dialog>
  );
}

const pageSize = 15;

function EventBrowser({
  scope,
  onClose,
  ...options
}: RestoreOptions & { scope: EventFilter; onClose: () => void }) {
  const t = useText();
  const [selected, setSelected] = useState<Operation>();
  const [kind, setKind] = useState(scope.kind);
  const [page, setPage] = useState(0);
  const result = useQuery({
    queryKey: ['operations', 'history', scope, kind, page],
    queryFn: ({ signal }) =>
      getOperations({ ...scope, kind, limit: pageSize, offset: page * pageSize }, signal),
    staleTime: 0,
  });
  const pages = Math.max(1, Math.ceil((result.data?.total ?? 0) / pageSize));
  const labels = {
    config: t('eventConfig'),
    alert: t('eventAlert'),
    cache: t('cacheReset'),
    model: t('models'),
    benchmark: t('eventBenchmark'),
  };
  return (
    <>
      <Dialog
        className="event-browser"
        title={t(scope.kind === 'config' ? 'eventConfigHistory' : 'eventHistory')}
        onClose={onClose}
        footer={
          <>
            <IconButton
              icon={ChevronLeft}
              label={t('previousPage')}
              disabled={!page || result.isFetching}
              onClick={() => setPage(page - 1)}
            />
            <span className="caption">
              {result.data ? t('pageNumber', { page: page + 1, total: pages }) : '—'}
            </span>
            <IconButton
              icon={ChevronRight}
              label={t('nextPage')}
              disabled={page + 1 >= pages || result.isFetching}
              onClick={() => setPage(page + 1)}
            />
          </>
        }
      >
        <div className="spread">
          {scope.kind === 'config' ? (
            <span className="caption">{t('eventRecorded')}</span>
          ) : (
            <select
              value={kind ?? ''}
              aria-label={t('eventType')}
              onChange={(e) => {
                setKind((e.target.value as Operation['kind']) || undefined);
                setPage(0);
              }}
            >
              <option value="">{t('all')}</option>
              {Object.entries(labels).map(([name, label]) => (
                <option key={name} value={name}>
                  {label}
                </option>
              ))}
            </select>
          )}
          <IconButton
            icon={RefreshCw}
            label={t('refresh')}
            disabled={result.isFetching}
            onClick={() => void result.refetch()}
          />
        </div>
        {scope.start_ms && scope.end_ms && (
          <span className="caption">
            {clock(scope.start_ms, true)} – {clock(scope.end_ms, true)} {scope.model_id} {scope.run_id}
          </span>
        )}
        {result.isFetching && <Spinner />}
        {result.error && <Notice tone="red">{errorText(result.error)}</Notice>}
        {result.data && <EventList items={result.data.items} select={setSelected} />}
      </Dialog>
      {selected && <EventDetails event={selected} onClose={() => setSelected(undefined)} {...options} />}
    </>
  );
}

export function ConfigurationHistory(options: RestoreOptions) {
  const t = useText();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="button config-history-button" onClick={() => setOpen(true)}>
        <History size={15} /> {t('eventConfigHistory')}
      </button>
      {open && <EventBrowser scope={{ kind: 'config' }} onClose={() => setOpen(false)} {...options} />}
    </>
  );
}

export function RecentEvents({ history }: { history: Historical }) {
  const t = useText();
  const [scope, setScope] = useState<EventFilter>();
  const [selected, setSelected] = useState<Operation>();
  const { data, error, isPending } = useEvents(history);
  const { range, filter } = history;
  const recent = data?.items.filter((e) => e.ts >= range.start_ms && e.ts <= range.end_ms).slice(0, 5);
  return (
    <Panel
      title={t('eventRecent')}
      icon={History}
      action={
        <button
          type="button"
          className="text-link"
          onClick={() => setScope({ ...range, model_id: filter.model_id, run_id: filter.run_id })}
        >
          {t('seeAll')} <ChevronRight size={14} />
        </button>
      }
    >
      {isPending && <Spinner />}
      {error && <Notice tone="red">{errorText(error)}</Notice>}
      {recent && <EventList items={recent} select={setSelected} />}
      {selected && <EventDetails event={selected} onClose={() => setSelected(undefined)} />}
      {scope && <EventBrowser scope={scope} onClose={() => setScope(undefined)} />}
    </Panel>
  );
}
