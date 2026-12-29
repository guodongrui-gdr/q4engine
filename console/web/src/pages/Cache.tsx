import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Database, Layers, RotateCcw } from 'lucide-react';
import { api, errorText } from '../api';
import { useConfig, useLive } from '../live';
import { Badge, Dialog, Heading, Meter, Notice, Panel, Rows, Spinner } from '../components/UI';
import { useHistory } from '../history';
import { useText } from '../i18n';
import { CacheUsage, pageStats, usesResidentStates } from '../components/Performance';
import { HistoryNotice, HistoryTools } from '../components/Range';
import { Chart, gauge, rate, type Line } from '../components/Chart';
import { bytes, dash, managementHint, metric, num, percent, ratio } from '../format';

function TierInfo() {
  const { snapshot: s } = useLive();
  const t = useText();
  const [open, setOpen] = useState(false);
  if (metric(s, 'kv_tier_enabled') !== 1) return null;
  const m = (key: string) => metric(s, 'kv_tier_' + key);
  const remote = m('l4_enabled') === 1;
  return (
    <Panel
      icon={Layers}
      title={t('tiered')}
      action={
        <button className="text-link" aria-expanded={open} onClick={() => setOpen(!open)}>
          {t(open ? 'close' : 'expand')}
        </button>
      }
    >
      {open && (
        <div className="grid-three">
          <div className="stack">
            <h3>L2 · {t('hostRam')}</h3>
            <Rows
              values={[
                [t('memoryHost'), bytes(m('l2_used_bytes')) + ' / ' + bytes(m('l2_capacity_bytes'))],
                [t('hit'), num(m('l2_hits_total'))],
                [t('miss'), num(m('l2_misses_total'))],
                [t('evict'), num(m('l2_evictions_total'))],
              ]}
            />
            <Meter value={ratio(m('l2_used_bytes'), m('l2_capacity_bytes'))} />
          </div>
          <div className="stack">
            <div className="spread">
              <h3>L4 · {t('l4Remote')}</h3>
              {remote ? (
                <Badge tone={m('l4_circuit_open') ? 'amber' : 'green'}>
                  {t(m('l4_circuit_open') ? 'paused' : 'enabled')}
                </Badge>
              ) : (
                <Badge>{t('disabled')}</Badge>
              )}
            </div>
            {remote && (
              <Rows
                values={[
                  [t('hit'), num(m('l4_hits_total'))],
                  [t('ioErrors'), num(m('l4_io_errors_total'))],
                ]}
              />
            )}
          </div>
          <div className="stack">
            <h3>{t('tierSummary')}</h3>
            <Rows
              values={[
                [t('restored'), num(m('promote_hits_total'))],
                [t('writeQueued'), num(m('pending_writes'))],
                [t('writeCompleted'), num(m('write_through_completed_total'))],
                [t('writeDropped'), num(m('write_through_dropped_total'))],
              ]}
            />
          </div>
        </div>
      )}
    </Panel>
  );
}

function residentLine(key: string, title: string, color: string, counter = false): Line {
  const line = gauge(key, title, color, counter);
  return { ...line, value: (p, prev) => (usesResidentStates(p) ? line.value(p, prev) : null) };
}

export default function Cache() {
  const t = useText();
  const h = useHistory('cache');
  const { snapshot: s, connected } = useLive();
  const { data } = useConfig();
  const [target, setTarget] = useState<{ run_id: string | null; revision: number } | null>(null);
  const reset = useMutation({
    mutationFn: () => api('cache/reset', target),
    onSettled: () => {
      setTarget(null);
      void h.result.refetch();
    },
  });
  const versionChanged = target && (target.run_id !== s.run_id || target.revision !== s.revision);
  const locked = !connected || !s.admin || s.phase !== 'idle' || !data;
  const m = (key: string) => metric(s, key);
  const residentHistory = h.points.some(usesResidentStates);
  return (
    <>
      <Heading title={t('cache')}>
        <HistoryTools history={h} />
      </Heading>
      <HistoryNotice history={h} />
      {reset.isSuccess && <Notice tone="green">{t('cacheResetOk')}</Notice>}
      {reset.error && (
        <Notice tone="red">
          {errorText(reset.error)} {t('cacheResetFailed')}
        </Notice>
      )}
      <div className="grid-two">
        <CacheUsage extended />
        <Panel
          title={t('prefixStats')}
          icon={Database}
          action={<span className="caption">{t('totalsSinceLaunch')}</span>}
        >
          <Rows
            values={[
              [t('cacheType'), String(data?.settings.kv_cache_dtype ?? dash).toUpperCase()],
              [t('prefixRate'), percent(ratio(m('prefix_hit_tokens_total'), m('prompt_tokens_total')))],
              [t('prefixHits'), num(m('session_prefix_hits_total'))],
              [t('prefixTokens'), num(m('session_prefix_tokens_matched_total'))],
              [t('prefixEvicts'), num(m('session_prefix_evictions_total'))],
              [t('idleEvicts'), num(m('session_idle_page_evictions_total'))],
              ...(usesResidentStates(s)
                ? [[t('stateEvicts'), num(m('session_idle_state_evictions_total'))] as const]
                : []),
            ]}
          />
        </Panel>
      </div>
      <TierInfo />
      <div className="grid-two">
        <Chart
          title={t('pageStats')}
          history={h}
          unit={t('pages')}
          lines={[
            { key: 'live', title: t('livePages'), color: 'accent', value: (p) => pageStats(p).busy },
            gauge('kv_pages_reclaimable_idle', t('reclaimable'), 'violet'),
            { key: 'free', title: t('freePages'), color: 'blue', value: (p) => pageStats(p).free },
          ]}
        />
        <Chart
          title={t('prefixRate')}
          history={h}
          unit="%"
          lines={[rate('prefix_hit_rate', t('prefixRate'), 'blue', 100)]}
        />
        <Chart
          title={t('evictionTrend')}
          history={h}
          unit={t('count')}
          lines={[
            gauge('session_prefix_evictions_total', t('prefixEvicts'), 'amber', true),
            gauge('session_idle_page_evictions_total', t('idleEvicts'), 'violet', true),
            ...(residentHistory
              ? [residentLine('session_idle_state_evictions_total', t('stateEvicts'), 'blue', true)]
              : []),
          ]}
        />
        {residentHistory && (
          <Chart
            title={t('resident')}
            history={h}
            unit={t('count')}
            lines={[
              residentLine('resident_states_used', t('allocated'), 'accent'),
              residentLine('resident_states_total', t('capacity'), 'violet'),
            ]}
          />
        )}
      </div>
      <Panel
        title={t('cacheReset')}
        sub={t('cacheResetHint')}
        action={
          <button
            className="button danger"
            disabled={locked}
            title={s.admin ? undefined : managementHint(s)}
            onClick={() => {
              reset.reset();
              if (data) setTarget({ run_id: data.run_id, revision: data.revision });
            }}
          >
            <RotateCcw size={15} />
            {t('cacheReset')}
          </button>
        }
      >
        {!s.admin && <small>{managementHint(s)}</small>}
      </Panel>
      {target && (
        <Dialog
          title={t('cacheReset')}
          busy={reset.isPending}
          onClose={() => setTarget(null)}
          footer={
            <>
              <button
                type="button"
                className="button"
                disabled={reset.isPending}
                onClick={() => setTarget(null)}
              >
                {t('cancel')}
              </button>
              <button
                type="button"
                className="button danger"
                disabled={locked || !!versionChanged || reset.isPending}
                onClick={() => reset.mutate()}
              >
                {reset.isPending && <Spinner />}
                {t('cacheReset')}
              </button>
            </>
          }
        >
          <p>{t('cacheResetHint')}</p>
          <Rows
            values={[
              [t('model'), s.model_id],
              [t('active'), num(m('scheduler_active_requests'))],
            ]}
          />
          {versionChanged && <Notice>{t('staleConfig')}</Notice>}
        </Dialog>
      )}
    </>
  );
}
