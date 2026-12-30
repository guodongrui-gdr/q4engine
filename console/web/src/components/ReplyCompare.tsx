import { lazy, Suspense, useMemo, useState } from 'react';
import { Square } from 'lucide-react';
import { diffLines, effortLabelKey, type DiffLine } from '../chat';
import { decodeRate, type Attempt, type ChatProfile, type Turn } from '../conversation';
import { dash, duration, ms, num } from '../format';
import { useText } from '../i18n';
import { Badge, Dialog, Rows, Segments, Spinner } from './UI';
import './replyCompare.css';

const Markdown = lazy(() => import('./Markdown'));
type ReplyView = 'markdown' | 'plain' | 'diff';

function ReplySettings({ profile, other }: { profile: ChatProfile; other?: ChatProfile }) {
  const t = useText();
  const { settings, system, toolInput } = profile;
  const effort = settings.reasoning_effort;
  const fields = [
    ['temperature', 'Temperature', settings.temperature],
    ['top_p', 'Top P', settings.top_p],
    ['top_k', 'Top K', settings.top_k],
    ['max_tokens', t('maxTokens'), settings.max_tokens],
    effort
      ? (['reasoning_effort', t('reasoningEffort'), t(effortLabelKey(effort))] as const)
      : ([
          'enable_thinking',
          t('enableThinking'),
          t(settings.enable_thinking ? 'enabled' : 'disabled'),
        ] as const),
  ] as const;
  function label(name: string, changed: boolean) {
    return (
      <span className={changed ? 'reply-setting changed' : 'reply-setting'}>
        {name}
        {changed && <small>{t('replyDifferent')}</small>}
      </span>
    );
  }
  return (
    <div className="reply-settings">
      <dl className="rows">
        {fields.map(([key, name, value]) => (
          <div key={key}>
            <dt>{label(name, !!other && other.settings[key] !== settings[key])}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {(
        [
          [t('system'), system, other?.system],
          [t('tools'), toolInput, other?.toolInput],
        ] as const
      ).map(([name, text, otherText]) =>
        text || otherText ? (
          <details key={name}>
            <summary>{label(name, !!other && text !== otherText)}</summary>
            <div className="plain">{text || dash}</div>
          </details>
        ) : null,
      )}
    </div>
  );
}

function ReplyOutput({
  attempt,
  live,
  label,
  view,
  diff,
  diffSide,
  identical,
}: {
  attempt: Attempt;
  live: boolean;
  label: string;
  view: ReplyView;
  diff?: readonly DiffLine[];
  diffSide?: 'left' | 'right';
  identical?: boolean;
}) {
  const t = useText();
  const { content, reasoning, tools } = attempt.response;
  const visibleDiff =
    view === 'diff' && diff && diffSide && !live
      ? diff.filter((line) => line.type === 'same' || line.type === (diffSide === 'left' ? 'remove' : 'add'))
      : null;
  return (
    <div className="reply-body" role="region" aria-label={label} tabIndex={0}>
      {reasoning && (
        <details>
          <summary>{t('showThinking')}</summary>
          <div className="plain">{reasoning}</div>
        </details>
      )}
      {visibleDiff ? (
        <div className="diff-view">
          {identical && content && <div className="caption">{t('replyDiffSame')}</div>}
          {visibleDiff.map((line, i) => (
            <div key={i} className={'diff-line ' + line.type}>
              <span className="diff-mark" aria-hidden>
                {line.type === 'remove' ? '−' : line.type === 'add' ? '+' : ' '}
              </span>
              <span className="diff-text">{line.text || '\u00a0'}</span>
            </div>
          ))}
        </div>
      ) : content ? (
        view === 'markdown' && !live ? (
          <Suspense fallback={<div className="plain">{content}</div>}>
            <Markdown value={content} />
          </Suspense>
        ) : (
          <div className="plain">{content}</div>
        )
      ) : null}
      {tools.map((call, index) => (
        <details key={index}>
          <summary>
            {t('toolCall')} · {call.name}
          </summary>
          <div className="plain">{call.arguments}</div>
        </details>
      ))}
      {live ? (
        <span className="caption flex" role="status">
          <Spinner /> {t(attempt.first === null ? 'waitingToken' : 'generating')}
        </span>
      ) : attempt.failed ? (
        <span className="red">{t(attempt.failure ?? 'chatFailed')}</span>
      ) : attempt.stopped ? (
        <span className="caption">{t('chatStopped')}</span>
      ) : !content && !reasoning && !tools.length ? (
        <span className="caption">{t('responseEmpty')}</span>
      ) : null}
    </div>
  );
}

interface CompareProps {
  turn: Turn;
  pending: boolean;
  close: () => void;
  onSelect: (version: number) => void;
  onRestore: (profile: ChatProfile) => void;
  onStop?: () => void;
}

export function ReplyCompare({ turn, pending, close, onSelect, onRestore, onStop }: CompareProps) {
  const t = useText();
  const { versions, selected } = turn;
  const last = versions.length - 1;
  const pair = last > 0;
  const [choices, setChoices] = useState([selected === last ? Math.max(0, last - 1) : selected, last]);
  const [view, setView] = useState<ReplyView>('markdown');
  const activeView: ReplyView = !pair && view === 'diff' ? 'markdown' : view;
  const diff = useMemo(() => {
    if (!pair || activeView !== 'diff') return null;
    const left = versions[choices[0]]?.attempt.response.content ?? '';
    const right = versions[choices[1]]?.attempt.response.content ?? '';
    const lines = diffLines(left, right);
    return { lines, identical: lines.every((line) => line.type === 'same') };
  }, [pair, activeView, versions, choices]);
  function choose(side: number, version: number) {
    // Selecting the opposite column's version swaps the two replies.
    const next = [...choices];
    if (next[1 - side] === version) next[1 - side] = next[side];
    next[side] = version;
    setChoices(next);
  }
  const viewOptions = pair
    ? ([
        ['markdown', t('replyViewMarkdown')],
        ['plain', t('replyViewPlain')],
        ['diff', t('replyViewDiff')],
      ] as const)
    : ([
        ['markdown', t('replyViewMarkdown')],
        ['plain', t('replyViewPlain')],
      ] as const);
  return (
    <Dialog
      className={'reply-compare' + (pair ? ' paired' : '')}
      title={t(pair ? 'replyCompareTitle' : 'replyDetailsTitle')}
      onClose={close}
      footer={
        <>
          <span className="caption">{t('responseTiming')}</span>
          {pending && onStop && (
            <button type="button" className="button danger reply-stop" onClick={onStop}>
              <Square size={14} /> {t('abort')}
            </button>
          )}
        </>
      }
    >
      <div className="reply-view-bar">
        <Segments label={t('replyViewMode')} options={viewOptions} value={activeView} onChange={setView} />
      </div>
      <div className={pair ? 'grid-two' : 'stack'}>
        {choices.slice(0, pair ? 2 : 1).map((version, side) => {
          const { attempt } = versions[version];
          const { profile, response } = attempt;
          const live = pending && version === selected;
          const speed = decodeRate(attempt, live);
          const column = side === 0 ? 'A' : 'B';
          const name = t('replyVersionN', { n: version + 1 });
          return (
            <section className="reply-column" key={side} aria-label={name}>
              {pair && (
                <div className="spread">
                  <label className="flex">
                    <strong>{column}</strong>
                    <select
                      className="reply-choice"
                      value={version}
                      aria-label={column + ' · ' + t('replyVersions')}
                      onChange={(e) => choose(side, Number(e.target.value))}
                    >
                      {versions.map((_, i) => (
                        <option key={i} value={i}>
                          {t('replyVersionN', { n: i + 1 })}
                        </option>
                      ))}
                    </select>
                  </label>
                  {version === selected && <Badge tone="green">{t('current')}</Badge>}
                </div>
              )}
              <ReplyOutput
                key={version}
                attempt={attempt}
                live={live}
                label={name + ' · ' + t('output')}
                view={activeView}
                diff={diff?.lines}
                diffSide={side === 0 ? 'left' : 'right'}
                identical={diff?.identical}
              />
              <Rows
                values={[
                  [
                    t('tokensColumn'),
                    num(response.usage?.prompt_tokens) + ' / ' + num(response.usage?.completion_tokens),
                  ],
                  ['TTFT', ms(attempt.first)],
                  [t(live ? 'liveDecode' : 'meanDecode'), speed === null ? dash : num(speed, 1) + ' tok/s'],
                  [t('elapsed'), duration(attempt.elapsed)],
                  [t('outcome'), response.finish || dash],
                ]}
              />
              {profile && (
                <ReplySettings
                  key={'settings-' + version}
                  profile={profile}
                  other={pair ? versions[choices[1 - side]].attempt.profile : undefined}
                />
              )}
              <div className="flex wrap">
                {profile && (
                  <button
                    type="button"
                    className="button reply-restore"
                    disabled={pending}
                    title={t('replyRestoreHint')}
                    onClick={() => {
                      onRestore(profile);
                      close();
                    }}
                  >
                    {t('replyRestore')}
                  </button>
                )}
                {pair && (
                  <button
                    type="button"
                    className="button primary reply-select"
                    disabled={pending || version === selected}
                    title={t('versionHint')}
                    onClick={() => {
                      onSelect(version);
                      close();
                    }}
                  >
                    {t('replyUse')}
                  </button>
                )}
              </div>
            </section>
          );
        })}
      </div>
    </Dialog>
  );
}
