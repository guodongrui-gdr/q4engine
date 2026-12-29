import { useState } from 'react';
import { CalendarDays, ListFilter, RefreshCw } from 'lucide-react';
import { useLive, useRuns } from '../live';
import { clock, dateInput, exactTime } from '../format';
import { rangeOf, periods, type Filter, type Historical, type Range } from '../history';
import { useText } from '../i18n';
import { errorText } from '../api';
import { Dialog, IconButton, Notice, Spinner } from './UI';

type Filters = {
  filter: Filter;
  setFilter: (change: Partial<Filter>) => void;
};

export function RangePicker({ filter, setFilter }: Filters) {
  const { snapshot: s } = useLive();
  const [custom, setCustom] = useState<ReturnType<typeof rangeOf> | null>(null);
  const t = useText();
  const invalid =
    custom &&
    (!Number.isFinite(custom.start_ms) ||
      !Number.isFinite(custom.end_ms) ||
      custom.end_ms <= custom.start_ms);
  return (
    <>
      <div className="range-select">
        <CalendarDays size={15} />
        <select
          value={filter.period}
          aria-label={t('range')}
          onChange={(e) => {
            const period = periods.find((p) => p === Number(e.target.value));
            if (period) setFilter({ period, range: null });
            else setCustom(rangeOf(filter, s.ts));
          }}
        >
          {periods.map((p) => (
            <option key={p} value={p}>
              {t(('recent' + p) as `recent${typeof p}`)}
            </option>
          ))}
          <option value="custom">{t('custom')}</option>
        </select>
      </div>
      {filter.range && (
        <button className="button date-summary" onClick={() => setCustom(rangeOf(filter, s.ts))}>
          {clock(filter.range.start_ms, true)} – {clock(filter.range.end_ms, true)}
        </button>
      )}
      {custom && (
        <Dialog
          title={t('custom') + ' · ' + t('range')}
          onClose={() => setCustom(null)}
          footer={
            <>
              <button type="button" className="button" onClick={() => setCustom(null)}>
                {t('cancel')}
              </button>
              <button
                type="button"
                className="button primary"
                disabled={!!invalid}
                onClick={() => {
                  setFilter({ period: 'custom', range: custom });
                  setCustom(null);
                }}
              >
                {t('applyRange')}
              </button>
            </>
          }
        >
          {(['start_ms', 'end_ms'] as const).map((field) => (
            <label className="field" key={field}>
              {t(field === 'start_ms' ? 'from' : 'to')}
              <input
                type="datetime-local"
                step="1"
                value={Number.isFinite(custom[field]) ? dateInput(custom[field]) : ''}
                onChange={(e) => setCustom({ ...custom, [field]: Date.parse(e.target.value) })}
              />
            </label>
          ))}
          {invalid && <Notice>{t('badRange')}</Notice>}
        </Dialog>
      )}
    </>
  );
}

export function RunSelectors({ filter, setFilter }: Filters) {
  const { snapshot: s } = useLive();
  const { data, error } = useRuns();
  const t = useText();
  const models = Array.from(
    new Set(
      [s.model_id, filter.model_id, ...(data?.runs ?? []).map((r) => r.model_id)].filter(
        (m): m is string => !!m,
      ),
    ),
  );
  const runs = (data?.runs ?? []).filter((run) => !filter.model_id || run.model_id === filter.model_id);
  return (
    <>
      <select
        aria-label={t('model')}
        value={filter.model_id}
        onChange={(e) => setFilter({ model_id: e.target.value, run_id: '' })}
      >
        <option value="">{t('allModels')}</option>
        {models.map((model) => (
          <option key={model} value={model}>
            {model}
          </option>
        ))}
      </select>
      <select
        aria-label={t('run')}
        value={filter.run_id}
        onChange={(e) => setFilter({ run_id: e.target.value })}
      >
        <option value="">{t('allRuns')}</option>
        {filter.run_id && !runs.some((r) => r.run_id === filter.run_id) && (
          <option value={filter.run_id}>{filter.run_id}</option>
        )}
        {runs.map((run) => (
          <option key={run.run_id} value={run.run_id}>
            {clock(run.started_at_ms, true)} · {run.model_id} · {run.run_id.slice(-8)}
          </option>
        ))}
      </select>
      {error && <span className="caption red">{errorText(error)}</span>}
    </>
  );
}

export function HistoryTools({ history: h }: { history: Historical }) {
  const { snapshot: s } = useLive();
  const [open, setOpen] = useState(false);
  const t = useText();
  const filtered = h.filter.model_id || h.filter.run_id;
  return (
    <>
      <button className={'button' + (filtered ? ' accent' : '')} onClick={() => setOpen(true)}>
        <ListFilter size={15} />
        {t('filters')}
        {!!filtered && <i className="dot" />}
      </button>
      <RangePicker filter={h.filter} setFilter={h.setFilter} />
      {s.prometheus && (
        <select
          className="source-select"
          value={h.source}
          aria-label={t('source')}
          onChange={(e) => h.setFilter({ source: e.target.value === 'prometheus' ? 'prometheus' : 'sqlite' })}
        >
          <option value="sqlite">SQLite</option>
          <option value="prometheus">Prometheus</option>
        </select>
      )}
      <IconButton
        icon={RefreshCw}
        disabled={h.result.isFetching}
        label={t('refresh')}
        onClick={() => void h.result.refetch()}
      />
      {open && <FilterDialog h={h} close={() => setOpen(false)} />}
    </>
  );
}

function FilterDialog({ h, close }: { h: Historical; close: () => void }) {
  const t = useText();
  const [draft, setDraft] = useState(h.filter);
  const { data } = useRuns();
  const earliest = h.result.data?.earliest_ms;
  const latest = h.result.data?.latest_ms;
  const retention = data?.retention;
  return (
    <Dialog
      title={t('filters')}
      onClose={close}
      footer={
        <>
          <button className="button quiet" onClick={() => setDraft({ ...draft, model_id: '', run_id: '' })}>
            {t('reset')}
          </button>
          <button
            className="button primary"
            onClick={() => {
              h.setFilter(draft);
              close();
            }}
          >
            {t('confirm')}
          </button>
        </>
      }
    >
      <div className="field">
        <span className="field-label">
          {t('model')} · {t('run')}
        </span>
        <RunSelectors filter={draft} setFilter={(changes) => setDraft({ ...draft, ...changes })} />
      </div>
      <div>
        <span className="field-label">
          {t('dataRange')} · {h.activeSource === 'prometheus' ? 'Prometheus' : 'SQLite'}
        </span>
        <p className="caption">
          {earliest && latest ? clock(earliest, true) + ' – ' + clock(latest, true) : t('noData')}
        </p>
        {retention && (
          <small>
            {t('retention', {
              hours: retention.raw_hours,
              days: retention.summary_days,
              requests: retention.request_days,
              mb: retention.max_mb,
            })}
          </small>
        )}
      </div>
    </Dialog>
  );
}

export function HistoryNotice({ history: h }: { history: Historical }) {
  const t = useText();
  return (
    <>
      {h.result.error && <Notice tone="red">{errorText(h.result.error)}</Notice>}
      {h.result.data?.fallback && (
        <Notice>{t(h.filter.run_id || h.filter.model_id ? 'sourceLocalFilter' : 'sourceFallback')}</Notice>
      )}
      {(h.filter.model_id || h.filter.run_id) && (
        <Notice
          tone="blue"
          action={
            <button className="text-link" onClick={() => h.setFilter({ model_id: '', run_id: '' })}>
              {t('reset')}
            </button>
          }
        >
          {t('filterApplied')} · {h.filter.model_id} {h.filter.run_id}
        </Notice>
      )}
    </>
  );
}

export function HistoryMeta({ history: h, visible }: { history: Historical; visible: Range }) {
  const t = useText();
  const last = h.points.at(-1)?.ts;
  const date = visible.end_ms - visible.start_ms >= 86400_000;
  const seconds = visible.end_ms - visible.start_ms < 300000;
  return (
    <span className="chart-meta" title={exactTime(visible.start_ms) + ' – ' + exactTime(visible.end_ms)}>
      {h.result.isFetching && <Spinner />}
      {h.activeSource === 'prometheus' ? 'Prometheus' : 'SQLite'}
      <span>
        {clock(visible.start_ms, date, seconds)} – {clock(visible.end_ms, date, seconds)}
      </span>
      {last && (
        <>
          {' '}
          · {t('lastUpdate')} {clock(last, Date.now() - last > 86400_000)}
        </>
      )}
    </span>
  );
}
