import {
  lazy,
  memo,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import {
  ArrowDown,
  ArrowUp,
  Braces,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Code2,
  Ellipsis,
  MessageSquarePlus,
  Columns2,
  Waypoints,
  RotateCcw,
  SlidersHorizontal,
  Square,
  UserRound,
} from 'lucide-react';
import {
  parseTools,
  resolveReasoningEffort,
  snippet,
  supportedReasoningEfforts,
  validSampling,
  type ChatSettings,
} from '../chat';
import { answer, decodeRate, selectVersion, type ChatProfile, type Turn } from '../conversation';
import { runChat } from '../chatRun';
import { useChatStore } from '../chatStore';
import { CompareSetup, PromptTemplates, SamplingFields } from '../components/ChatControls';
import { ReplyCompare } from '../components/ReplyCompare';
import { ChatTelemetry } from '../components/ChatTelemetry';
import { TraceDrawer } from '../components/TraceTable';
import { useEngineState } from '../live';
import { dash, modelName, duration, ms, num } from '../format';
import { useText } from '../i18n';
import { CodeCopy, MessageCopy } from '../components/CodeCopy';
import { Badge, Dialog, Heading, Notice, Panel, Rows, Segments, Spinner, TextLink } from '../components/UI';
import './playground.css';

const Markdown = lazy(() => import('../components/Markdown'));
const STREAM_MARKDOWN_INTERVAL_MS = 150;

const StreamingMarkdown = memo(function StreamingMarkdown({
  value,
  streaming,
}: {
  value: string;
  streaming: boolean;
}) {
  const [rendered, setRendered] = useState(value);
  const latest = useRef(value);
  const timer = useRef<number | null>(null);
  const lastUpdate = useRef(0);
  latest.current = value;

  useEffect(() => {
    if (!streaming) {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
        timer.current = null;
      }
      lastUpdate.current = 0;
      setRendered(value);
      return;
    }
    const now = performance.now();
    const remaining = STREAM_MARKDOWN_INTERVAL_MS - (now - lastUpdate.current);
    if (remaining <= 0) {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
        timer.current = null;
      }
      lastUpdate.current = now;
      setRendered(value);
      return;
    }
    if (timer.current === null) {
      timer.current = window.setTimeout(() => {
        timer.current = null;
        lastUpdate.current = performance.now();
        setRendered(latest.current);
      }, remaining);
    }
  }, [value, streaming]);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    [],
  );

  const shown = streaming ? rendered : value;
  return (
    <Suspense fallback={<div className="plain">{shown}</div>}>
      <Markdown value={shown} />
    </Suspense>
  );
});

function pretty(value: string) {
  try {
    return JSON.stringify(JSON.parse(value), null, 2);
  } catch {
    return value;
  }
}

const Response = memo(function Response({
  turn,
  index,
  model,
  pending,
  onRetry,
  onSelect,
  onCompare,
  onTrace,
}: {
  turn: Turn;
  index: number;
  model: string;
  pending: boolean;
  onRetry?: (index: number) => void;
  onSelect?: (index: number, version: number) => void;
  onCompare?: (index: number) => void;
  onTrace: (reference: { run_id: string; request_id: number }) => void;
}) {
  const attempt = answer(turn);
  const r = attempt.response;
  const trace = attempt.trace;
  const total = turn.versions.length;
  const rate = decodeRate(attempt, pending);
  const t = useText();
  const traceLabel = t(trace ? 'chatTrace' : 'chatTraceMissing');
  return (
    <>
      <section className="chat-message">
        <div className="chat-avatar">
          <UserRound size={15} />
        </div>
        <div>
          <h3>{t('messageUser')}</h3>
          <div className="plain">{turn.input}</div>
          <div className="chat-actions">
            <MessageCopy text={turn.input} label={t('copyQuestion')} />
          </div>
        </div>
      </section>
      <section className="chat-message" key={turn.selected}>
        <div className="chat-avatar assistant">
          <img src="/q4.svg" width={19} alt="" />
        </div>
        <div>
          <h3>{model}</h3>
          {r.reasoning && (
            <details className="reasoning">
              <summary>
                <ChevronDown size={14} />
                {t('showThinking')}
              </summary>
              <div className="plain">{r.reasoning}</div>
              <MessageCopy text={r.reasoning} label={t('copyReasoning')} />
            </details>
          )}
          {r.content && <StreamingMarkdown value={r.content} streaming={pending} />}
          {r.tools.map((call, index) => (
            <details className="tool-preview" key={index} open>
              <summary>
                <Braces size={14} />
                {t('toolCall')} · {call.name}
              </summary>
              <pre>{pretty(call.arguments)}</pre>
              <MessageCopy text={call.arguments} label={t('copyArguments')} />
            </details>
          ))}
          {pending && (
            <div className="caption flex">
              <Ellipsis size={17} />
              {t(attempt.first === null ? 'waitingToken' : 'generating')}
            </div>
          )}
          {attempt.failed && <Notice tone="red">{t(attempt.failure ?? 'chatFailed')}</Notice>}
          {attempt.stopped && <div className="caption">{t('chatStopped')}</div>}
          {!pending &&
            !attempt.failed &&
            !attempt.stopped &&
            !r.content &&
            !r.reasoning &&
            !r.tools.length && <div className="caption">{t('responseEmpty')}</div>}
          <div className="chat-actions" data-reply={index}>
            {r.content && <MessageCopy text={r.content} label={t('copyReply')} />}
            <button
              type="button"
              className="chat-action chat-retry"
              aria-label={t('retry')}
              title={t('retryHint')}
              onClick={() => onRetry?.(index)}
              disabled={!onRetry}
            >
              <RotateCcw size={16} aria-hidden />
            </button>
            {attempt.profile && (
              <button
                type="button"
                className="chat-action chat-compare"
                title={t(total > 1 ? 'replyCompareTitle' : 'replyDetailsTitle')}
                aria-label={t(total > 1 ? 'replyCompareTitle' : 'replyDetailsTitle')}
                onClick={() => onCompare?.(index)}
                disabled={!onCompare}
              >
                {total > 1 ? <Columns2 size={16} /> : <SlidersHorizontal size={16} />}
              </button>
            )}
            {(trace || (!pending && !attempt.failed)) && (
              <button
                type="button"
                className="chat-action chat-trace"
                title={traceLabel}
                aria-label={traceLabel}
                disabled={!trace}
                onClick={() => trace && onTrace(trace)}
              >
                <Waypoints size={16} />
              </button>
            )}
            {total > 1 && (
              <div className="chat-versions" role="group" aria-label={t('replyVersions')}>
                <button
                  type="button"
                  className="chat-action version-prev"
                  aria-label={t('previousReply')}
                  title={t('previousReply')}
                  onClick={() => onSelect?.(index, turn.selected - 1)}
                  disabled={!onSelect || turn.selected === 0}
                >
                  <ChevronLeft size={15} />
                </button>
                <span aria-live="polite" title={t('versionHint')}>
                  {turn.selected + 1} / {total}
                </span>
                <button
                  type="button"
                  className="chat-action version-next"
                  aria-label={t('nextReply')}
                  title={t('nextReply')}
                  onClick={() => onSelect?.(index, turn.selected + 1)}
                  disabled={!onSelect || turn.selected === total - 1}
                >
                  <ChevronRight size={15} />
                </button>
              </div>
            )}
            {r.usage && (
              <div className="chat-metrics">
                {rate !== null && (
                  <strong title={t(pending ? 'liveDecode' : 'meanDecode')}>{num(rate, 1)} tok/s</strong>
                )}
                <span>{num(r.usage.completion_tokens)} tokens</span>
                {attempt.first !== null && <span>TTFT {ms(Math.round(attempt.first))}</span>}
                <span>{duration(attempt.elapsed)}</span>
              </div>
            )}
          </div>
        </div>
      </section>
    </>
  );
});

function Conversation({ model }: { model: string }) {
  const t = useText();
  const s = useEngineState();
  const {
    turns,
    system,
    toolInput,
    sampling,
    input,
    runId,
    setTurns,
    setSystem,
    setToolInput,
    setSampling,
    setInput,
    clearChat,
    resetOptions,
  } = useChatStore();
  const [setup, setSetup] = useState(false);
  const [compare, setCompare] = useState<number | null>(null);
  const [trace, setTrace] = useState<{ run_id: string; request_id: number } | null>(null);
  const [step, setStep] = useState<'A' | 'B' | 'single' | null>(null);
  const sending = step !== null;
  const [options, setOptions] = useState(true);
  const [example, setExample] = useState<'curl' | 'Python' | null>(null);
  const [showScroll, setShowScroll] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const output = useRef<HTMLDivElement>(null);
  const anchor = useRef<{ index: number; top: number; previous: boolean } | null>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const prevRunId = useRef<string | null>(runId);
  const tools = useMemo(() => parseTools(toolInput), [toolInput]);
  const efforts = useMemo(
    () => supportedReasoningEfforts(s.architecture, s.capabilities),
    [s.architecture, s.capabilities],
  );
  const ready = s.connected && s.ready && s.api && s.phase === 'idle';
  const last = turns.length ? answer(turns[turns.length - 1]) : undefined;
  const response = last?.response;
  const tokenCount = response?.usage?.completion_tokens;
  const speed = decodeRate(last, sending);
  const settings = useMemo<ChatSettings>(() => {
    const reasoning_effort = resolveReasoningEffort(sampling.reasoning_effort, efforts);
    return {
      ...sampling,
      reasoning_effort,
      enable_thinking: reasoning_effort
        ? reasoning_effort !== 'off' && reasoning_effort !== 'no_think'
        : sampling.enable_thinking,
    };
  }, [sampling, efforts]);
  const valid = validSampling(settings);
  const code = example ? snippet(example, s.engine_url || 'http://127.0.0.1:31004', model, settings) : '';
  const canSend = ready && valid && tools !== null && !sending;

  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => {
    if (runId && prevRunId.current && runId !== prevRunId.current) {
      abort.current?.abort();
      setSetup(false);
      setCompare(null);
      setTrace(null);
      setExample(null);
      setShowScroll(false);
    }
    if (runId) prevRunId.current = runId;
  }, [runId]);
  useLayoutEffect(() => {
    const log = output.current;
    if (!log) return;
    const position = anchor.current;
    if (!position) {
      if (!showScroll) log.scrollTop = log.scrollHeight;
      return;
    }
    // Switching an earlier reply can restore a long conversation below it.
    anchor.current = null;
    const actions = log.querySelector<HTMLElement>(`[data-reply="${position.index}"]`);
    if (!actions) return;
    log.scrollTop += actions.getBoundingClientRect().top - position.top;
    const direction = position.previous ? '.version-prev' : '.version-next';
    const target =
      actions.querySelector<HTMLButtonElement>(direction + ':enabled') ??
      actions.querySelector<HTMLButtonElement>('.chat-versions button:enabled');
    target?.focus({ preventScroll: true });
    setShowScroll(log.scrollHeight - log.scrollTop - log.clientHeight > 90);
  }, [turns, showScroll]);

  const chooseVersion = useCallback(
    (index: number, version: number) => {
      if (abort.current) return;
      const actions = output.current?.querySelector<HTMLElement>(`[data-reply="${index}"]`);
      if (actions) {
        anchor.current = {
          index,
          top: actions.getBoundingClientRect().top,
          previous: document.activeElement?.classList.contains('version-prev') ?? false,
        };
      }
      setTurns((current) => selectVersion(current, index, version));
    },
    [setTurns],
  );

  const generate = useCallback(
    async (prompt: string, retryIndex?: number, alternate?: ChatSettings) => {
      if (!canSend || abort.current || !prompt.trim()) return;
      const controller = new AbortController();
      abort.current = controller;
      if (retryIndex === undefined) setInput('');
      setShowScroll(false);
      let secondStarted = false;
      try {
        await runChat({
          turns,
          prompt,
          retryIndex,
          alternate,
          profile: { settings, system, toolInput },
          signal: controller.signal,
          publish: (next, currentStep) => {
            setTurns(next);
            setStep(currentStep);
            if (currentStep === 'B' && !secondStarted) {
              secondStarted = true;
              setCompare(next.length - 1);
            }
          },
        });
      } finally {
        abort.current = null;
        setStep(null);
        if (retryIndex === undefined && !secondStarted) textarea.current?.focus({ preventScroll: true });
      }
    },
    [canSend, turns, system, settings, toolInput, setInput, setTurns],
  );
  function restore(profile: ChatProfile) {
    setSampling(profile.settings);
    setSystem(profile.system);
    setToolInput(profile.toolInput);
    setOptions(true);
  }
  const retry = useCallback(
    (index: number) => {
      if (turns[index]) void generate(turns[index].input, index);
    },
    [generate, turns],
  );
  function send(event: FormEvent) {
    event.preventDefault();
    void generate(input);
  }
  return (
    <>
      <Heading title={t('chat')}>
        <button
          className="button"
          type="button"
          onClick={() => {
            clearChat();
            setShowScroll(false);
          }}
          disabled={sending || !turns.length}
        >
          <MessageSquarePlus size={16} />
          {t('clearChat')}
        </button>
        <button className="button" disabled={!valid} onClick={() => setExample('curl')}>
          <Code2 size={16} />
          {t('snippets')}
        </button>
        <button
          className="button"
          title={t('chatControls')}
          aria-label={t('chatControls')}
          aria-pressed={options}
          onClick={() => setOptions(!options)}
        >
          <SlidersHorizontal size={16} />
        </button>
      </Heading>
      {!ready && !s.alerts.includes('ownership_unverified') && (
        <Notice action={<TextLink href="#/models">{t('models')}</TextLink>}>{t('chatUnavailable')}</Notice>
      )}
      <div className={'chat-layout' + (options ? ' open' : '')}>
        <section className="panel chat-panel">
          <div
            className="chat-log"
            ref={output}
            role="log"
            aria-label={t('chat')}
            aria-live="off"
            tabIndex={0}
            onScroll={(e) => {
              const el = e.currentTarget;
              setShowScroll(el.scrollHeight - el.scrollTop - el.clientHeight > 90);
            }}
          >
            {!turns.length ? (
              <div className="chat-empty">
                <img src="/q4.svg" alt="" width={44} />
                <h2>{model}</h2>
                <p>{t('chatHint')}</p>
              </div>
            ) : (
              turns.map((turn, index) => (
                <Response
                  key={index}
                  index={index}
                  turn={turn}
                  model={model}
                  pending={sending && index === turns.length - 1}
                  onRetry={canSend ? retry : undefined}
                  onSelect={sending ? undefined : chooseVersion}
                  onCompare={sending ? undefined : setCompare}
                  onTrace={setTrace}
                />
              ))
            )}
          </div>
          <form className="composer" id="chat" onSubmit={send}>
            {showScroll && (
              <button
                type="button"
                className="jump-latest"
                aria-label={t('latestMessage')}
                onClick={() => setShowScroll(false)}
              >
                <ArrowDown size={16} />
              </button>
            )}
            <div className="chat-compose-tools">
              <PromptTemplates
                disabled={sending}
                toolInput={toolInput}
                insert={(text, tool) => {
                  setInput((draft) => (draft ? draft + '\n\n' + text : text));
                  if (tool) {
                    setToolInput(tool);
                    setOptions(true);
                  }
                  textarea.current?.focus({ preventScroll: true });
                }}
              />
              <button
                type="button"
                className="button small chat-ab"
                onClick={() => setSetup(true)}
                disabled={!input.trim() || !canSend}
                title={t('chatCompareTitle')}
                aria-label={t('chatCompareTitle')}
              >
                <Columns2 size={14} /> A/B
              </button>
              {(step === 'A' || step === 'B') && (
                <span className="caption" role="status">
                  {t('generating')} · {step}
                </span>
              )}
            </div>
            <div className="input-box">
              <textarea
                name="prompt"
                ref={textarea}
                autoComplete="off"
                rows={3}
                spellCheck={false}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={t('introPrompt')}
                aria-label={t('introPrompt')}
                onKeyDown={(e) => {
                  if (!e.nativeEvent.isComposing && e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }}
              />
              {sending ? (
                <button
                  key="stop"
                  type="button"
                  className="button danger"
                  title={t('abort')}
                  onClick={(event) => {
                    // An abort can restore the submit button before the click finishes.
                    event.preventDefault();
                    abort.current?.abort();
                  }}
                >
                  <Square size={14} />
                  {t('abort')}
                </button>
              ) : (
                <button
                  key="send"
                  type="submit"
                  className="button primary"
                  aria-label={t('send')}
                  title={t('send')}
                  disabled={!input.trim() || !canSend}
                >
                  <ArrowUp size={20} />
                </button>
              )}
            </div>
            <div className="spread caption">
              <span>{t('chatTemporary')}</span>
              <span>{t('enterSend')}</span>
            </div>
          </form>
        </section>
        <div className="chat-options stack" hidden={!options}>
          <Panel
            title={t('chatConfig')}
            action={
              <button className="text-link" disabled={sending} onClick={resetOptions}>
                {t('reset')}
              </button>
            }
          >
            <div className="stack">
              <label className="field">
                {t('system')}
                <textarea
                  disabled={sending}
                  value={system}
                  rows={3}
                  onChange={(e) => setSystem(e.target.value)}
                  spellCheck={false}
                  autoComplete="off"
                />
              </label>
              <SamplingFields settings={settings} efforts={efforts} change={setSampling} disabled={sending} />
              <details>
                <summary>{t('tools')}</summary>
                <p className="caption">{t('toolsHint')}</p>
                <textarea
                  spellCheck={false}
                  disabled={sending}
                  placeholder="[]"
                  value={toolInput}
                  autoComplete="off"
                  aria-label={t('tools')}
                  rows={4}
                  onChange={(e) => setToolInput(e.target.value)}
                  aria-invalid={tools === null}
                />
              </details>
              {tools === null && <Notice tone="red">{t('toolsError')}</Notice>}
            </div>
          </Panel>
          <Panel
            title={t('responseStats')}
            sub={t('responseTiming')}
            action={
              sending && (
                <Badge tone="blue">
                  <Spinner />
                  {t('generating')}
                </Badge>
              )
            }
          >
            <Rows
              values={[
                [t('totalInput'), num(response?.usage?.prompt_tokens)],
                [t('totalOutput'), num(tokenCount)],
                ['TTFT', ms(last?.first)],
                [t('decodeRateSingle'), speed === null ? dash : num(speed, 1) + ' tok/s'],
                [t('elapsed'), duration(last?.elapsed)],
                [t('outcome'), response?.finish || dash],
              ]}
            />
            <ChatTelemetry attempt={last} limit={s.max_model_len} />
          </Panel>
        </div>
      </div>
      {setup && (
        <CompareSetup
          settings={settings}
          efforts={efforts}
          close={() => setSetup(false)}
          ready={canSend && !!input.trim()}
          start={(alternate) => {
            setSetup(false);
            void generate(input, undefined, alternate);
          }}
        />
      )}
      {compare !== null && turns[compare] && !trace && !example && (
        <ReplyCompare
          turn={turns[compare]}
          pending={sending}
          close={() => setCompare(null)}
          onRestore={restore}
          onSelect={(version) => chooseVersion(compare, version)}
          onStop={() => abort.current?.abort()}
        />
      )}
      {trace && <TraceDrawer selected={trace} close={() => setTrace(null)} />}
      {example && (
        <Dialog title={t('snippets')} className="code-dialog" onClose={() => setExample(null)}>
          <CodeCopy
            key={example}
            title={
              <Segments
                label={t('snippets')}
                options={[
                  ['curl', 'curl'],
                  ['Python', 'Python'],
                ]}
                value={example}
                onChange={setExample}
              />
            }
          >
            {code}
          </CodeCopy>
          <p className="caption">{t('snippetHint')}</p>
        </Dialog>
      )}
    </>
  );
}

export default function Playground() {
  const s = useEngineState();
  return <Conversation model={modelName(s.model_id)} />;
}
