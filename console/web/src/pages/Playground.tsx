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
  RotateCcw,
  SlidersHorizontal,
  Square,
  UserRound,
} from 'lucide-react';
import { request } from '../api';
import { consumeCompletion, parseTools, snippet, type ChatSettings } from '../chat';
import {
  answer,
  begin,
  DecodeWindow,
  decodeRate,
  messagesFor,
  selectVersion,
  updateLast,
  type Turn,
} from '../conversation';
import { useLive } from '../live';
import { dash, modelName, duration, ms, num } from '../format';
import { useText } from '../i18n';
import { CodeCopy, MessageCopy } from '../components/CodeCopy';
import { Badge, Dialog, Heading, Notice, Panel, Rows, Segments, Spinner, TextLink } from '../components/UI';
import './playground.css';

const Markdown = lazy(() => import('../components/Markdown'));
const defaults: ChatSettings = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 20,
  max_tokens: 1024,
  enable_thinking: true,
};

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
}: {
  turn: Turn;
  index: number;
  model: string;
  pending: boolean;
  onRetry?: (index: number) => void;
  onSelect?: (index: number, version: number) => void;
}) {
  const attempt = answer(turn);
  const r = attempt.response;
  const total = turn.versions.length;
  const rate = decodeRate(attempt, pending);
  const t = useText();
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
          {r.content && (
            <Suspense fallback={<div className="plain">{r.content}</div>}>
              {pending ? <div className="plain">{r.content}</div> : <Markdown value={r.content} />}
            </Suspense>
          )}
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
          {attempt.failed && <Notice tone="red">{t('chatFailed')}</Notice>}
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
  const { snapshot: s, connected } = useLive();
  const [settings, setSettings] = useState(defaults);
  const [system, setSystem] = useState('');
  const [toolInput, setToolInput] = useState('');
  const [input, setInput] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [sending, setSending] = useState(false);
  const [options, setOptions] = useState(true);
  const [example, setExample] = useState<'curl' | 'Python' | null>(null);
  const [showScroll, setShowScroll] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const output = useRef<HTMLDivElement>(null);
  const anchor = useRef<{ index: number; top: number; previous: boolean } | null>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const tools = useMemo(() => parseTools(toolInput), [toolInput]);
  const ready = connected && s.ready && s.api && s.phase === 'idle';
  const last = turns.length ? answer(turns[turns.length - 1]) : undefined;
  const response = last?.response;
  const tokenCount = response?.usage?.completion_tokens;
  const speed = decodeRate(last, sending);
  const valid =
    Object.values(settings).every((value) => typeof value === 'boolean' || Number.isFinite(value)) &&
    settings.temperature >= 0 &&
    settings.temperature <= 100 &&
    settings.top_p >= 0.000001 &&
    settings.top_p <= 1 &&
    Number.isInteger(settings.max_tokens) &&
    settings.max_tokens > 0 &&
    Number.isInteger(settings.top_k) &&
    settings.top_k >= -1 &&
    settings.top_k <= 1000000;
  const code = example ? snippet(example, s.engine_url || 'http://127.0.0.1:31004', model, settings) : '';
  const canSend = ready && valid && tools !== null && !sending;

  useEffect(() => () => abort.current?.abort(), []);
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

  const chooseVersion = useCallback((index: number, version: number) => {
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
  }, []);

  const generate = useCallback(
    async (prompt: string, retryIndex?: number) => {
      if (!canSend || abort.current || !prompt.trim()) return;
      const branch = begin(turns, prompt, retryIndex);
      if (branch === turns) return;
      const messages = messagesFor(branch, system);
      const controller = new AbortController();
      abort.current = controller;
      const turn = { ...answer(branch[branch.length - 1]) };
      const meter = new DecodeWindow();
      const started = performance.now();
      if (retryIndex === undefined) setInput('');
      setSending(true);
      setShowScroll(false);
      const publish = () => setTurns(updateLast(branch, turn));
      setTurns(branch);
      let frame = 0;
      try {
        const res = await request('chat', { messages, ...settings, tools }, controller.signal);
        if (!res.body || !res.headers.get('content-type')?.includes('text/event-stream'))
          throw new Error('Invalid reply');
        await consumeCompletion(res.body, (reply, token) => {
          const elapsed = performance.now() - started;
          if (reply.usage !== turn.response.usage) {
            turn.liveRate = meter.sample(reply.usage) ?? turn.liveRate;
          }
          if (
            token ||
            (reply.usage?.completion_tokens && reply.usage.decode_ms !== undefined && turn.first === null)
          ) {
            turn.first ??= elapsed;
            turn.duration = elapsed - turn.first;
          }
          turn.elapsed = elapsed;
          turn.response = reply;
          if (!frame)
            frame = requestAnimationFrame(() => {
              frame = 0;
              publish();
            });
        });
      } catch {
        turn.stopped = controller.signal.aborted;
        turn.failed = !turn.stopped;
      } finally {
        cancelAnimationFrame(frame);
        turn.elapsed = performance.now() - started;
        publish();
        abort.current = null;
        setSending(false);
        if (retryIndex === undefined) textarea.current?.focus({ preventScroll: true });
      }
    },
    [canSend, turns, system, settings, tools],
  );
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
            setTurns([]);
            setInput('');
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
              <button
                className="text-link"
                disabled={sending}
                onClick={() => {
                  setSettings(defaults);
                  setSystem('');
                  setToolInput('');
                }}
              >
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
              <div className="field-grid">
                {(
                  [
                    ['temperature', 'Temperature', 0, 100, 'any'],
                    ['top_p', 'Top P', 0.000001, 1, 'any'],
                    ['top_k', 'Top K', -1, 1000000, 1],
                    ['max_tokens', t('maxTokens'), 1, undefined, 1],
                  ] as const
                ).map(([key, title, min, max, step]) => (
                  <label className="field" key={key}>
                    {title}
                    <input
                      type="number"
                      name={key}
                      form="chat"
                      disabled={sending}
                      min={min}
                      max={max}
                      step={step}
                      required
                      value={Number.isFinite(settings[key]) ? settings[key] : ''}
                      onChange={(e) => setSettings({ ...settings, [key]: e.target.valueAsNumber })}
                    />
                  </label>
                ))}
              </div>
              <label className="flex">
                <input
                  type="checkbox"
                  disabled={sending}
                  checked={settings.enable_thinking}
                  onChange={(e) => setSettings({ ...settings, enable_thinking: e.target.checked })}
                />
                {t('enableThinking')}
              </label>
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
              {!valid && <Notice>{t('invalidSampling')}</Notice>}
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
          </Panel>
        </div>
      </div>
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
  const { snapshot: s } = useLive();
  return <Conversation key={s.run_id ?? 'unavailable'} model={modelName(s.model_id)} />;
}
