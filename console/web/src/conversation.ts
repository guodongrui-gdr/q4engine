import { blankReply, type Prompt, type Reply, type ChatSettings, type ChatFailure } from './chat';

export interface ChatProfile {
  settings: ChatSettings;
  system: string;
  toolInput: string;
}

export interface Attempt {
  response: Reply;
  stopped?: boolean;
  failed?: boolean;
  failure?: ChatFailure;
  trace?: { run_id: string; request_id: number };
  profile?: ChatProfile;
  rates?: { ms: number; rate: number }[];
  first: number | null;
  elapsed: number | null;
  duration: number | null;
  liveRate?: number;
}

interface Version {
  attempt: Attempt;
  // Only inactive versions store their follow-up turns here.
  continuation?: Turn[];
}

export interface Turn {
  input: string;
  versions: Version[];
  selected: number;
}

export function emptyAttempt(): Attempt {
  return { response: blankReply(), first: null, elapsed: null, duration: null };
}

function emptyVersion(): Version {
  return { attempt: emptyAttempt() };
}

export function answer(turn: Turn): Attempt {
  return turn.versions[turn.selected].attempt;
}

function activate(turns: Turn[], index: number, selected: number): Turn[] {
  const turn = turns[index];
  const versions = turn.versions.slice();
  const next = versions[selected] ?? emptyVersion();
  // Move the visible tail into the old version and restore the chosen tail.
  versions[turn.selected] = { attempt: answer(turn), continuation: turns.slice(index + 1) };
  versions[selected] = { attempt: next.attempt };
  return [...turns.slice(0, index), { ...turn, versions, selected }, ...(next.continuation ?? [])];
}

export function begin(turns: Turn[], input: string, retryIndex?: number): Turn[] {
  if (retryIndex === undefined) {
    return [...turns, { input, versions: [emptyVersion()], selected: 0 }];
  }
  const turn = turns[retryIndex];
  return turn ? activate(turns, retryIndex, turn.versions.length) : turns;
}

export function selectVersion(turns: Turn[], turnIndex: number, versionIndex: number): Turn[] {
  const turn = turns[turnIndex];
  if (!turn?.versions[versionIndex] || turn.selected === versionIndex) return turns;
  return activate(turns, turnIndex, versionIndex);
}

export function updateLast(turns: Turn[], attempt: Attempt): Turn[] {
  const last = turns.at(-1);
  if (!last) return turns;
  const versions = last.versions.slice();
  versions[last.selected] = { attempt: { ...attempt } };
  return [...turns.slice(0, -1), { ...last, versions }];
}

export function messagesFor(turns: Turn[], system: string): Prompt[] {
  const last = turns.at(-1);
  if (!last) return [];
  const messages: Prompt[] = system.trim() ? [{ role: 'system', content: system }] : [];
  for (let i = 0; i < turns.length - 1; i++) {
    const turn = turns[i];
    const { failed, stopped, response } = answer(turn);
    if (failed || stopped || !response.content) continue;
    messages.push({ role: 'user', content: turn.input }, { role: 'assistant', content: response.content });
  }
  messages.push({ role: 'user', content: last.input });
  return messages;
}

// Samples use the engine's Decode clock so network buffering cannot inflate the rate.
export class DecodeWindow {
  private samples: { time: number; count: number }[] = [];
  private refreshed = 0;

  sample(usage: Reply['usage']) {
    if (!usage || usage.decode_ms === undefined || usage.completion_tokens < 1) return;
    const { decode_ms: time, completion_tokens: count } = usage;
    const last = this.samples.at(-1);
    if (last && (time <= last.time || count < last.count)) return;
    if (!last && time > 0) this.samples.push({ time: 0, count: 1 });
    this.samples.push({ time, count });
    while (this.samples.length > 1 && this.samples[1].time <= time - 2000) this.samples.shift();
    if (time - this.refreshed < 500) return;
    this.refreshed = time;
    const start = this.samples[0];
    if (time > start.time) return ((count - start.count) * 1000) / (time - start.time);
  }
}

export function decodeRate(attempt: Attempt | undefined, pending: boolean) {
  if (!attempt) return null;
  if (pending) return attempt.liveRate ?? null;
  if (attempt.failed || attempt.stopped) return null;
  const usage = attempt.response.usage;
  const elapsed = usage?.decode_ms ?? attempt.duration;
  return usage && usage.completion_tokens > 1 && elapsed && elapsed > 0
    ? ((usage.completion_tokens - 1) * 1000) / elapsed
    : null;
}
