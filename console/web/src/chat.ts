import { modelLabel } from './format';
import type { ArchCapabilities } from './types';

export const REASONING_EFFORTS = ['off', 'no_think', 'low', 'medium', 'high', 'xhigh'] as const;
export type ReasoningEffort = (typeof REASONING_EFFORTS)[number];

export interface ChatSettings {
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  enable_thinking: boolean;
  reasoning_effort?: ReasoningEffort;
}

export const DEFAULT_CHAT_SETTINGS: ChatSettings = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 20,
  max_tokens: 1024,
  enable_thinking: true,
};

const effortSet = new Set<string>(REASONING_EFFORTS);

export function isReasoningEffort(value: unknown): value is ReasoningEffort {
  return typeof value === 'string' && effortSet.has(value);
}

export function supportedReasoningEfforts(
  architecture?: string | null,
  capabilities?: Pick<ArchCapabilities, 'reasoning_efforts'> | null,
): ReasoningEffort[] {
  if (capabilities && Array.isArray(capabilities.reasoning_efforts)) {
    return capabilities.reasoning_efforts.filter(isReasoningEffort);
  }
  switch (modelLabel(architecture)) {
    case 'Qwen4':
      return ['off', 'low', 'high', 'xhigh'];
    case 'Muse-Glimmer':
      return ['low', 'medium', 'high', 'xhigh'];
    case 'Hy4.1':
      return ['high', 'no_think'];
    case 'GPT-OSS':
      return ['low', 'medium', 'high'];
    default:
      return [];
  }
}

export function defaultReasoningEffort(efforts: readonly ReasoningEffort[]): ReasoningEffort | undefined {
  if (!efforts.length) return undefined;
  if (efforts.includes('medium')) return 'medium';
  if (efforts.includes('high')) return 'high';
  return efforts[0];
}

export function resolveReasoningEffort(
  current: ReasoningEffort | undefined,
  efforts: readonly ReasoningEffort[],
): ReasoningEffort | undefined {
  if (!efforts.length) return undefined;
  if (current && efforts.includes(current)) return current;
  return defaultReasoningEffort(efforts);
}

export function effortLabelKey(effort: ReasoningEffort) {
  switch (effort) {
    case 'off':
      return 'effortOff' as const;
    case 'no_think':
      return 'effortNoThink' as const;
    case 'low':
      return 'effortLow' as const;
    case 'medium':
      return 'effortMedium' as const;
    case 'high':
      return 'effortHigh' as const;
    case 'xhigh':
      return 'effortXHigh' as const;
  }
}

export interface DiffLine {
  type: 'same' | 'remove' | 'add';
  text: string;
}

const MAX_LCS_CELLS = 250_000;

export function diffLines(left: string, right: string): DiffLine[] {
  if (left === right) {
    return left === '' ? [] : left.split('\n').map((text) => ({ type: 'same', text }));
  }
  const a = left === '' ? [] : left.split('\n');
  const b = right === '' ? [] : right.split('\n');
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA--;
    endB--;
  }
  const prefix: DiffLine[] = a.slice(0, start).map((text) => ({ type: 'same', text }));
  const suffix: DiffLine[] = a.slice(endA).map((text) => ({ type: 'same', text }));
  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);
  const m = midA.length;
  const n = midB.length;
  const middle: DiffLine[] = [];
  if (m === 0) {
    for (const text of midB) middle.push({ type: 'add', text });
  } else if (n === 0) {
    for (const text of midA) middle.push({ type: 'remove', text });
  } else if (m * n > MAX_LCS_CELLS) {
    for (const text of midA) middle.push({ type: 'remove', text });
    for (const text of midB) middle.push({ type: 'add', text });
  } else {
    const stride = n + 1;
    const dp = new Int32Array((m + 1) * stride);
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        dp[i * stride + j] =
          midA[i] === midB[j]
            ? dp[(i + 1) * stride + (j + 1)] + 1
            : Math.max(dp[(i + 1) * stride + j], dp[i * stride + (j + 1)]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (midA[i] === midB[j]) {
        middle.push({ type: 'same', text: midA[i] });
        i++;
        j++;
      } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
        middle.push({ type: 'remove', text: midA[i] });
        i++;
      } else {
        middle.push({ type: 'add', text: midB[j] });
        j++;
      }
    }
    while (i < m) middle.push({ type: 'remove', text: midA[i++] });
    while (j < n) middle.push({ type: 'add', text: midB[j++] });
  }
  return [...prefix, ...middle, ...suffix];
}
export interface Prompt {
  role: 'user' | 'assistant' | 'system';
  content: string;
}
export interface ToolCall {
  name: string;
  arguments: string;
}
export interface Reply {
  content: string;
  reasoning: string;
  tools: ToolCall[];
  finish: string | null;
  usage: { prompt_tokens: number; completion_tokens: number; decode_ms?: number } | null;
}
export const blankReply = (): Reply => ({ content: '', reasoning: '', tools: [], finish: null, usage: null });

export type ChatFailure =
  | 'chat_invalid'
  | 'chat_context'
  | 'chat_busy'
  | 'chat_timeout'
  | 'chat_auth'
  | 'chat_unavailable'
  | 'chat_size'
  | 'chat_interrupted'
  | 'chat_network';

// Map only documented failure codes. A proxy error or a model's text must never
// become the message shown in the Console.
export function chatFailure(detail: unknown, status?: number): ChatFailure {
  switch (detail) {
    case 'chat_invalid':
    case 'chat_context':
    case 'chat_busy':
    case 'chat_timeout':
    case 'chat_auth':
    case 'chat_unavailable':
    case 'chat_size':
    case 'chat_interrupted':
      return detail;
  }
  switch (status) {
    case 0:
      return 'chat_network';
    case 400:
    case 422:
      return 'chat_invalid';
    case 408:
    case 504:
      return 'chat_timeout';
    case 413:
      return 'chat_size';
    case 429:
      return 'chat_busy';
    case 503:
      return 'chat_unavailable';
    default:
      return 'chat_interrupted';
  }
}

export class ChatStreamError extends Error {
  constructor(readonly code: ChatFailure) {
    super('Chat stream error');
  }
}

export function traceReference(headers: Headers) {
  const run_id = headers.get('X-Q4-Run-Id');
  const id = headers.get('X-Q4-Request-Id');
  if (!run_id || !/^[0-9a-f]{32}$/.test(run_id) || !id || !/^[1-9]\d*$/.test(id)) return;
  const request_id = Number(id);
  if (Number.isSafeInteger(request_id)) return { run_id, request_id };
}

export function validSampling(settings: ChatSettings) {
  return (
    Number.isFinite(settings.temperature) &&
    Number.isFinite(settings.top_p) &&
    settings.temperature >= 0 &&
    settings.temperature <= 100 &&
    settings.top_p >= 0.000001 &&
    settings.top_p <= 1 &&
    Number.isSafeInteger(settings.max_tokens) &&
    settings.max_tokens > 0 &&
    Number.isInteger(settings.top_k) &&
    settings.top_k >= -1 &&
    settings.top_k <= 1000000 &&
    (settings.reasoning_effort === undefined || isReasoningEffort(settings.reasoning_effort))
  );
}

class ThinkParser {
  private pending = '';
  private thought = false;

  consume(text: string, target: Reply, final = false) {
    this.pending += text;
    while (this.pending) {
      const tag = this.thought ? '</think>' : '<think>';
      const at = this.pending.indexOf(tag);
      const key = this.thought ? 'reasoning' : 'content';
      if (at < 0) {
        let keep = final ? 0 : Math.min(tag.length - 1, this.pending.length);
        while (keep && !this.pending.endsWith(tag.slice(0, keep))) keep--;
        const end = this.pending.length - keep;
        target[key] += this.pending.slice(0, end);
        this.pending = this.pending.slice(end);
        return;
      }
      target[key] += this.pending.slice(0, at);
      this.pending = this.pending.slice(at + tag.length);
      this.thought = !this.thought;
    }
  }
}

async function* frames(stream: ReadableStream<Uint8Array>) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      if (done) buffer += '\n\n';
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? '';
      for (const frame of parts) {
        const data = frame
          .split(/\r?\n/)
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
          .join('\n');
        if (data) yield data;
      }
      if (done) break;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export async function consumeCompletion(
  stream: ReadableStream<Uint8Array>,
  progress: (reply: Reply, token: boolean) => void,
) {
  const parser = new ThinkParser();
  const state = blankReply();
  const calls = new Map<number, ToolCall>();
  for await (const value of frames(stream)) {
    if (value.trim() === '[DONE]') {
      parser.consume('', state, true);
      progress({ ...state }, false);
      return state;
    }
    const event = JSON.parse(value);
    if (!event || event.error) throw new ChatStreamError(chatFailure(event?.error?.code));
    const choice = event.choices?.[0];
    const delta = choice?.delta;
    const content = typeof delta?.content === 'string' ? delta.content : '';
    const reasoning = delta?.reasoning_content ?? delta?.reasoning;
    if (typeof reasoning === 'string') state.reasoning += reasoning;
    if (content) parser.consume(content, state);
    if (Array.isArray(delta?.tool_calls)) {
      for (const item of delta.tool_calls) {
        const index = item?.index ?? 0;
        const call = calls.get(index) ?? { name: '', arguments: '' };
        if (typeof item?.function?.name === 'string') call.name += item.function.name;
        if (typeof item?.function?.arguments === 'string') call.arguments += item.function.arguments;
        calls.set(index, call);
      }
      state.tools = Array.from(calls.values(), (call) => ({ ...call }));
    }
    if (typeof choice?.finish_reason === 'string') state.finish = choice.finish_reason;
    if (
      Number.isSafeInteger(event.usage?.prompt_tokens) &&
      event.usage.prompt_tokens >= 0 &&
      Number.isSafeInteger(event.usage?.completion_tokens) &&
      event.usage.completion_tokens >= 0
    ) {
      state.usage = {
        prompt_tokens: event.usage.prompt_tokens,
        completion_tokens: event.usage.completion_tokens,
        decode_ms:
          Number.isFinite(event.usage.decode_ms) && event.usage.decode_ms >= 0
            ? event.usage.decode_ms
            : undefined,
      };
    }
    progress({ ...state }, Boolean(content || reasoning || delta?.tool_calls?.length));
  }
  throw new Error('Missing end of stream');
}

export function parseTools(text: string) {
  if (!text.trim()) return undefined;
  try {
    const value: unknown = JSON.parse(text);
    if (
      Array.isArray(value) &&
      value.every((item) => item && typeof item === 'object' && !Array.isArray(item))
    )
      return value;
  } catch {
    /* Show a single validation message without reproducing the input. */
  }
  return null;
}

export function snippet(type: 'curl' | 'Python', endpoint: string, model: string, settings: ChatSettings) {
  const { enable_thinking, reasoning_effort, ...parameters } = settings;
  const reasoningBody = reasoning_effort
    ? { reasoning_effort }
    : { chat_template_kwargs: { enable_thinking } };
  const body = JSON.stringify(
    {
      model,
      messages: [{ role: 'user', content: '<prompt>' }],
      ...parameters,
      ...reasoningBody,
      stream: true,
      stream_options: { include_usage: true },
    },
    null,
    2,
  );
  const url = endpoint.replace(/\/$/, '') + '/v1/chat/completions';
  if (type === 'Python')
    return [
      'import json',
      'import os',
      'import urllib.request',
      '',
      'payload = {',
      '    "model": ' + JSON.stringify(model) + ',',
      '    "messages": [{"role": "user", "content": "<prompt>"}],',
      ...Object.entries(parameters).map(([key, value]) => '    "' + key + '": ' + value + ','),
      reasoning_effort
        ? '    "reasoning_effort": ' + JSON.stringify(reasoning_effort) + ','
        : '    "chat_template_kwargs": {"enable_thinking": ' + (enable_thinking ? 'True' : 'False') + '},',
      '    "stream": True,',
      '    "stream_options": {"include_usage": True},',
      '}',
      'body = json.dumps(payload).encode("utf-8")',
      'headers = {"Content-Type": "application/json"}',
      'if key := os.getenv("Q4_API_KEY"):',
      '    headers["Authorization"] = f"Bearer {key}"',
      'request = urllib.request.Request(' + JSON.stringify(url) + ', data=body, headers=headers)',
      'with urllib.request.urlopen(request) as response:',
      '    for line in response:',
      '        print(line.decode("utf-8"), end="")',
    ].join('\n');
  const quote = (s: string) => "'" + s.replaceAll("'", "'\\''") + "'";
  return [
    'curl -N ' + quote(url) + ' \\',
    '  -H "Authorization: Bearer $Q4_API_KEY" \\',
    '  -H "Content-Type: application/json" \\',
    '  --data-binary ' + quote(body),
  ].join('\n');
}
