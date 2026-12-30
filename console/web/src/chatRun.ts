import { ApiError, request } from './api';
import {
  ChatStreamError,
  chatFailure,
  consumeCompletion,
  parseTools,
  traceReference,
  validSampling,
  type ChatSettings,
  type Prompt,
} from './chat';
import {
  begin,
  DecodeWindow,
  emptyAttempt,
  messagesFor,
  updateLast,
  type Attempt,
  type ChatProfile,
  type Turn,
} from './conversation';

interface ChatRun {
  turns: Turn[];
  prompt: string;
  profile: ChatProfile;
  alternate?: ChatSettings;
  retryIndex?: number;
  signal: AbortSignal;
  publish: (turns: Turn[], step: 'A' | 'B' | 'single') => void;
}

async function complete(
  profile: ChatProfile,
  messages: Prompt[],
  tools: object[] | undefined,
  signal: AbortSignal,
  publish: (attempt: Attempt) => void,
) {
  const { enable_thinking, reasoning_effort, ...settings } = profile.settings;
  const turn: Attempt = { ...emptyAttempt(), profile };
  const meter = new DecodeWindow();
  const started = performance.now();
  let frame = 0;
  try {
    const reasoning = reasoning_effort ? { reasoning_effort } : { enable_thinking };
    const res = await request('chat', { messages, ...settings, ...reasoning, tools }, signal);
    if (!res.body || !res.headers.get('content-type')?.includes('text/event-stream'))
      throw new Error('Invalid reply');
    turn.trace = traceReference(res.headers);
    if (turn.trace) publish(turn);
    await consumeCompletion(res.body, (reply, token) => {
      signal.throwIfAborted();
      const elapsed = performance.now() - started;
      if (reply.usage !== turn.response.usage) {
        const rate = meter.sample(reply.usage);
        if (rate !== undefined && reply.usage?.decode_ms !== undefined) {
          turn.liveRate = rate;
          turn.rates = [...(turn.rates ?? []).slice(-119), { ms: reply.usage.decode_ms, rate }];
        }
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
          publish(turn);
        });
    });
  } catch (err) {
    if (signal.aborted) turn.stopped = true;
    else {
      turn.failed = true;
      turn.failure =
        err instanceof ChatStreamError
          ? err.code
          : err instanceof ApiError
            ? chatFailure(err.message, err.status)
            : 'chat_interrupted';
    }
  } finally {
    cancelAnimationFrame(frame);
    turn.elapsed = performance.now() - started;
    publish(turn);
  }
  return turn;
}

export async function runChat({ turns, prompt, profile, alternate, retryIndex, signal, publish }: ChatRun) {
  const tools = parseTools(profile.toolInput);
  if (
    !prompt.trim() ||
    signal.aborted ||
    tools === null ||
    !validSampling(profile.settings) ||
    (alternate && !validSampling(alternate))
  )
    return;
  const branch = begin(turns, prompt, retryIndex);
  if (branch === turns) return;
  // A and B share one frozen question and history. Neither response enters the other's prompt.
  const messages = messagesFor(branch, profile.system);
  const step = alternate ? 'A' : 'single';
  publish(branch, step);
  const first = await complete(profile, messages, tools, signal, (attempt) =>
    publish(updateLast(branch, attempt), step),
  );
  if (!alternate || first.failed || first.stopped || signal.aborted) return;
  const next = begin(updateLast(branch, first), prompt, branch.length - 1);
  publish(next, 'B');
  await complete({ ...profile, settings: alternate }, messages, tools, signal, (attempt) =>
    publish(updateLast(next, attempt), 'B'),
  );
}
