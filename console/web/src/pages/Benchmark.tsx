import { Fragment, useRef, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Check, Cpu, FlaskConical, RefreshCw, ShieldCheck, Square, Timer } from 'lucide-react';
import { api, errorText, queries } from '../api';
import {
  benchModeKey,
  benchStage,
  benchStageKey,
  benchStatusKey,
  benchStepKey,
  benchSteps,
  initialPlan,
  planProblem,
  switchMode,
  type BenchData,
  type BenchJob,
  type BenchModel,
  type BenchPlan,
} from '../benchmark';
import { BenchmarkResults } from '../components/BenchmarkResults';
import { Badge, Dialog, Heading, Loading, Notice, Panel, Rows, Spinner, TextLink } from '../components/UI';
import { clock, duration, modelLabel, num } from '../format';
import { useText } from '../i18n';
import { useLive } from '../live';
import './benchmark.css';

const queryKey = ['benchmarks'] as const;
type Action = { action: 'start'; body: BenchPlan } | { action: 'cancel'; body: { id: string } };

function Setup() {
  const t = useText();
  return (
    <Panel
      title={t('benchSetup')}
      icon={FlaskConical}
      className="bench-setup"
      action={<Badge tone="blue">{t('benchReadonly')}</Badge>}
    >
      <div className="stack">
        <p className="sub">{t('benchSetupHint')}</p>
        <code>
          q4_console --server-bin ./build/q4_serve --bench-bin ./build/q4_bench --model-root /var/models
        </code>
        <p className="caption">{t('benchGuard')}</p>
      </div>
    </Panel>
  );
}

function Conditions({ plan }: { plan: BenchPlan | BenchJob }) {
  const t = useText();
  return (
    <Rows
      values={[
        [t('model'), plan.model_id],
        [t('benchMode'), t(benchModeKey[plan.mode])],
        ...(plan.kv_cache_dtype ? [[t('cacheType'), plan.kv_cache_dtype.toUpperCase()] as const] : []),
        ...(plan.draft_id ? [[t('benchDraft'), plan.draft_id] as const] : []),
        ...(plan.mode === 'mtp' && plan.mtp_depth != null
          ? [[t('benchMtpDepth'), num(plan.mtp_depth)] as const]
          : []),
        ...(plan.mode === 'dflash' && plan.dflash_block_size != null
          ? [[t('benchDflashBlock'), num(plan.dflash_block_size)] as const]
          : []),
        [t('benchContext'), num(plan.prompt_len)],
        [t('benchBatch'), num(plan.batch_size)],
        ...(plan.mode === 'cold' ? [] : [[t('benchSteps'), num(plan.decode_steps)] as const]),
      ]}
    />
  );
}

interface Controls {
  locked: boolean;
  pending: boolean;
  send: (action: Action) => void;
}

function Active({ job, pending, send }: { job: BenchJob } & Omit<Controls, 'locked'>) {
  const t = useText();
  const { snapshot: s } = useLive();
  const [cancel, setCancel] = useState(false);
  const stage = benchStage(job);
  const steps = benchSteps(job);
  const stopping = job.status === 'cancelling' || stage === 'cancelling';
  return (
    <Panel
      title={t('benchActive')}
      icon={Timer}
      className="bench-active"
      action={<Badge tone={stopping ? 'amber' : 'blue'}>{t(benchStatusKey[job.status])}</Badge>}
    >
      <ol className="bench-steps" aria-label={t('benchStage')}>
        {steps.map((step, index) => (
          <Fragment key={step.key}>
            {index > 0 && (
              <li className="bench-step-sep" aria-hidden>
                →
              </li>
            )}
            <li
              className={'bench-step ' + step.state}
              aria-current={step.state === 'active' ? 'step' : undefined}
            >
              <span className="bench-step-index" aria-hidden>
                {step.state === 'done' ? (
                  <Check size={12} />
                ) : step.state === 'active' ? (
                  <Spinner />
                ) : (
                  index + 1
                )}
              </span>
              <span>{t(benchStepKey[step.key])}</span>
            </li>
          </Fragment>
        ))}
      </ol>
      <div className="grid-two">
        <Conditions plan={job} />
        <div className="stack">
          <Rows
            values={[
              [t('benchStage'), t(benchStageKey[stage])],
              [t('from'), clock(job.started_at_ms, true)],
              [t('elapsed'), duration(Math.max(0, s.ts - job.started_at_ms))],
            ]}
          />
          <p className="caption">{t('benchActivate')}</p>
          <div className="actions">
            <button className="button danger" disabled={pending || stopping} onClick={() => setCancel(true)}>
              {stopping ? <Spinner /> : <Square size={14} />}
              {t(stopping ? 'benchCancelling' : 'benchCancel')}
            </button>
          </div>
        </div>
      </div>
      {cancel && !stopping && (
        <Dialog
          title={t('benchCancel')}
          busy={pending}
          onClose={() => setCancel(false)}
          footer={
            <>
              <button className="button" disabled={pending} onClick={() => setCancel(false)}>
                {t('benchKeep')}
              </button>
              <button
                className="button danger"
                disabled={pending}
                onClick={() => {
                  setCancel(false);
                  send({ action: 'cancel', body: { id: job.id } });
                }}
              >
                {t('benchCancel')}
              </button>
            </>
          }
        >
          <Conditions plan={job} />
          <Notice>{t('benchCancelHint')}</Notice>
        </Dialog>
      )}
    </Panel>
  );
}

function Settings({
  models,
  model,
  select,
  locked,
  pending,
  send,
}: Controls & { models: BenchModel[]; model: BenchModel; select: (id: string) => void }) {
  const t = useText();
  const [plan, setPlan] = useState(() => initialPlan(model));
  const [review, setReview] = useState(false);
  const problem = planProblem(model, plan);
  const disabled = locked || pending || !!problem;
  const cold = plan.mode === 'cold';
  const kvChoices = model.kv_cache_dtypes && model.kv_cache_dtypes.length > 1 ? model.kv_cache_dtypes : null;
  const mtpDepths = plan.mode === 'mtp' && model.mtp_depths?.length ? model.mtp_depths : null;
  const dflashBlocks =
    plan.mode === 'dflash' && model.dflash_block_sizes?.length ? model.dflash_block_sizes : null;
  return (
    <>
      <form
        id="benchmark"
        className="grid-main"
        onSubmit={(e) => {
          e.preventDefault();
          if (!disabled) setReview(true);
        }}
      >
        <Panel
          title={t('benchSettings')}
          icon={FlaskConical}
          action={<Badge>{modelLabel(model.architecture)}</Badge>}
        >
          <div className="stack">
            <label className="field">
              {t('model')}
              <select name="model_id" value={model.id} onChange={(e) => select(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </label>
            <div className="field">
              <span className="field-label">{t('benchMode')}</span>
              <div className="bench-modes" role="group" aria-label={t('benchMode')}>
                {model.modes.map((mode) => (
                  <button
                    key={mode}
                    data-mode={mode}
                    type="button"
                    className="button"
                    aria-pressed={mode === plan.mode}
                    onClick={() => {
                      if (mode !== plan.mode) setPlan(switchMode(model, plan, mode));
                    }}
                  >
                    {t(benchModeKey[mode])}
                  </button>
                ))}
              </div>
              <small>
                {t(cold ? 'benchColdHint' : plan.mode === 'decode' ? 'benchDecodeHint' : 'benchCompareHint')}
              </small>
            </div>
            <div className="field-grid">
              <label className="field">
                {t('benchContext')}
                <select
                  name="prompt_len"
                  value={plan.prompt_len}
                  onChange={(e) => setPlan({ ...plan, prompt_len: Number(e.target.value) })}
                >
                  {model.contexts.map((n) => (
                    <option key={n} value={n}>
                      {num(n)}
                      {n % 1024 === 0 ? ' (' + n / 1024 + 'K)' : ''}
                    </option>
                  ))}
                </select>
              </label>
              {!cold && (
                <>
                  <label className="field">
                    {t('benchBatch')}
                    <select
                      name="batch_size"
                      value={plan.batch_size}
                      onChange={(e) => setPlan({ ...plan, batch_size: Number(e.target.value) })}
                    >
                      {model.batches.map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    {t('benchSteps')}
                    <input
                      type="number"
                      name="decode_steps"
                      min="2"
                      max="512"
                      step="1"
                      required
                      value={plan.decode_steps || ''}
                      aria-invalid={problem === 'benchBadSteps'}
                      onChange={(e) => setPlan({ ...plan, decode_steps: Number(e.target.value) })}
                    />
                  </label>
                </>
              )}
              {kvChoices && (
                <label className="field">
                  {t('cacheType')}
                  <select
                    name="kv_cache_dtype"
                    value={plan.kv_cache_dtype ?? model.kv_cache_dtype}
                    onChange={(e) => setPlan({ ...plan, kv_cache_dtype: e.target.value })}
                  >
                    {kvChoices.map((dtype) => (
                      <option key={dtype} value={dtype}>
                        {dtype.toUpperCase()}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {mtpDepths && (
                <label className="field">
                  {t('benchMtpDepth')}
                  <select
                    name="mtp_depth"
                    value={plan.mtp_depth ?? mtpDepths[0]}
                    onChange={(e) => setPlan({ ...plan, mtp_depth: Number(e.target.value) })}
                  >
                    {mtpDepths.map((depth) => (
                      <option key={depth} value={depth}>
                        {depth}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {plan.mode === 'dflash' && (
                <label className="field">
                  {t('benchDraft')}
                  <select
                    name="draft_id"
                    value={plan.draft_id}
                    onChange={(e) => setPlan({ ...plan, draft_id: e.target.value })}
                  >
                    {model.drafts.map((draft) => (
                      <option key={draft} value={draft}>
                        {draft}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {dflashBlocks && (
                <label className="field">
                  {t('benchDflashBlock')}
                  <select
                    name="dflash_block_size"
                    value={plan.dflash_block_size ?? dflashBlocks[0]}
                    onChange={(e) => setPlan({ ...plan, dflash_block_size: Number(e.target.value) })}
                  >
                    {dflashBlocks.map((size) => (
                      <option key={size} value={size}>
                        {size}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
            {problem && <Notice tone="red">{t(problem)}</Notice>}
          </div>
        </Panel>
        <Panel title={t('benchSafety')} icon={ShieldCheck} className="bench-safety">
          <Rows
            values={[
              [t('cacheType'), (plan.kv_cache_dtype ?? model.kv_cache_dtype).toUpperCase()],
              [t('benchSingleLimit'), num(model.max_context) + ' tokens'],
              [t('benchBatchLimit'), num(model.max_total_tokens)],
            ]}
          />
          <div className="stack">
            <div className="bench-guard">
              <h3 className="flex">
                <Cpu size={16} />
                {t('benchLiveCheck')}
              </h3>
              <p className="caption">{t('benchGuard')}</p>
            </div>
            <button className="button primary" type="submit" disabled={disabled}>
              {pending && <Spinner />}
              {t('benchReview')}
            </button>
          </div>
        </Panel>
      </form>
      {review && (
        <Dialog
          title={t('benchConfirm')}
          busy={pending}
          onClose={() => setReview(false)}
          footer={
            <>
              <button className="button" disabled={pending} onClick={() => setReview(false)}>
                {t('cancel')}
              </button>
              <button
                className="button primary"
                disabled={disabled}
                onClick={() => {
                  setReview(false);
                  send({ action: 'start', body: plan });
                }}
              >
                {t('benchStart')}
              </button>
            </>
          }
        >
          <Conditions plan={plan} />
          <Notice>{t('benchActivate')}</Notice>
          <p>{t('benchGuard')}</p>
        </Dialog>
      )}
    </>
  );
}

export default function Benchmark() {
  const t = useText();
  const { connected, snapshot: s } = useLive();
  const [selected, select] = useState('');
  const cached = useRef(false);
  const result = useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      const data = await api<BenchData>(
        cached.current ? 'benchmarks?catalog=false' : 'benchmarks',
        undefined,
        signal,
      );
      cached.current = true;
      return data;
    },
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.active ? 1500 : 10000),
  });
  const command = useMutation({
    mutationFn: ({ action, body }: Action) => api<BenchJob>('benchmarks/' + action, body),
    onSuccess: async (job) => {
      await queries.cancelQueries({ queryKey });
      queries.setQueryData<BenchData>(queryKey, (previous) => {
        if (!previous) return previous;
        return job.ended_at_ms === null
          ? { ...previous, active: job }
          : { ...previous, active: null, history: [job, ...previous.history.filter((j) => j.id !== job.id)] };
      });
    },
    onSettled: () => queries.invalidateQueries({ queryKey }),
  });
  const data = result.data;
  const model = data?.models.find((m) => m.id === selected) ?? data?.models[0];
  const engineRunning = s.online || s.process.state !== 'stopped';
  const blocked = data?.blocked ?? (engineRunning ? 'engine_running' : null);
  return (
    <>
      <Heading title={t('benchmark')}>
        <button
          className="button"
          disabled={result.isFetching || command.isPending}
          onClick={() => {
            cached.current = false;
            command.reset();
            void result.refetch();
          }}
        >
          <RefreshCw size={14} />
          {t('refresh')}
        </button>
      </Heading>
      {result.isPending && <Loading />}
      {result.error && <Notice tone="red">{errorText(result.error)}</Notice>}
      {command.error && <Notice tone="red">{errorText(command.error)}</Notice>}
      {data && (
        <>
          {data.active ? (
            <Active
              key={data.active.id}
              job={data.active}
              pending={command.isPending}
              send={command.mutate}
            />
          ) : !data.enabled || blocked === 'disabled' ? (
            <Setup />
          ) : (
            <>
              {blocked === 'engine_running' && (
                <Notice action={<TextLink href="#/models">{t('models')}</TextLink>}>
                  {t('benchRunning')}
                </Notice>
              )}
              {blocked === 'busy' && <Notice>{t('benchBusy')}</Notice>}
              {model ? (
                <Settings
                  key={JSON.stringify(model)}
                  models={data.models}
                  model={model}
                  select={select}
                  locked={!!blocked || !connected || !!result.error}
                  pending={command.isPending}
                  send={command.mutate}
                />
              ) : (
                <Notice action={<TextLink href="#/models">{t('models')}</TextLink>}>
                  {t('benchNoModels')}
                </Notice>
              )}
            </>
          )}
          <BenchmarkResults history={data.history} />
        </>
      )}
    </>
  );
}
