export interface ChatSettings {
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  enable_thinking: boolean;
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
    if (!event || event.error) throw new Error('Chat stream error');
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
  const { enable_thinking, ...parameters } = settings;
  const body = JSON.stringify(
    {
      model,
      messages: [{ role: 'user', content: '<prompt>' }],
      ...parameters,
      chat_template_kwargs: { enable_thinking },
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
      '    "chat_template_kwargs": {"enable_thinking": ' + (enable_thinking ? 'True' : 'False') + '},',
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
