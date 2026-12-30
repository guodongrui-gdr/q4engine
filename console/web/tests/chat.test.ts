import { describe, expect, it } from 'vitest';
import {
  consumeCompletion,
  defaultReasoningEffort,
  diffLines,
  effortLabelKey,
  parseTools,
  REASONING_EFFORTS,
  resolveReasoningEffort,
  snippet,
  supportedReasoningEfforts,
} from '../src/chat';

// Split multibyte characters and SSE delimiters at every possible byte.
function bytes(input: string) {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const byte of new TextEncoder().encode(input)) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  });
}

function frame(delta: unknown, finish_reason: string | null = null) {
  return 'data: ' + JSON.stringify({ choices: [{ delta, finish_reason }] }) + '\r\n\r\n';
}

describe('chat event stream', () => {
  it('separates fragmented reasoning tags, preserves incomplete markup and reads usage', async () => {
    const input =
      ':heartbeat\n\n' +
      frame({ content: '<th' }) +
      frame({ content: 'ink>测试</t' }) +
      frame({ content: 'hink>回答<th' }, 'length') +
      'data: {"choices":[],\ndata: "usage":{"prompt_tokens":3,"completion_tokens":6}}\n\n' +
      'data: [DONE]';
    const reply = await consumeCompletion(bytes(input), () => {});
    expect(reply).toEqual({
      content: '回答<th',
      reasoning: '测试',
      tools: [],
      finish: 'length',
      usage: { prompt_tokens: 3, completion_tokens: 6 },
    });
  });

  it('collects named reasoning and incremental tool arguments by tool index', async () => {
    const call = (index: number, name: string, args: string) => ({
      index,
      function: { name, arguments: args },
    });
    const input =
      frame({ reasoning_content: 'first' }) +
      frame({ reasoning: ' second' }) +
      frame({ tool_calls: [call(0, 'lookup', '{"port":'), call(1, 'time', '{}')] }) +
      frame({ tool_calls: [call(0, '', '4000}')] }, 'tool_calls') +
      'data: [DONE]\n\n';
    const reply = await consumeCompletion(bytes(input), () => {});
    expect(reply.reasoning).toBe('first second');
    expect(reply.tools).toEqual([
      { name: 'lookup', arguments: '{"port":4000}' },
      { name: 'time', arguments: '{}' },
    ]);
    expect(reply.finish).toBe('tool_calls');
  });

  it('requires the terminal frame and does not reproduce upstream errors', async () => {
    await expect(consumeCompletion(bytes(frame({ content: 'hello' })), () => {})).rejects.toThrow(
      'Missing end',
    );
    await expect(consumeCompletion(bytes('data: {"error":"private"}\n\n'), () => {})).rejects.toThrow(
      /^Chat stream error$/,
    );
  });

  it('accepts an optional array of tools and rejects malformed payloads', () => {
    expect(parseTools(' ')).toBeUndefined();
    expect(parseTools('[{"type":"function"}]')).toEqual([{ type: 'function' }]);
    for (const invalid of ['[', '1', '{}', '[null]', '[[]]']) expect(parseTools(invalid)).toBeNull();
  });
});

it('uses placeholders and quotes model ids in exported snippets', () => {
  const options = { top_k: 11, top_p: 0.98, temperature: 0, max_tokens: 32, enable_thinking: true };
  const args = ['http://127.0.0.1:31004/', "model's name", options] as const;
  const shell = snippet('curl', ...args);
  const python = snippet('Python', ...args);
  for (const code of [shell, python]) {
    expect(code).toContain('Q4_API_KEY');
    expect(code).toContain('<prompt>');
    expect(code).toContain('http://127.0.0.1:31004/v1/chat/completions');
  }
  expect(shell).toContain("model'\\''s name");
  expect(python).toContain('"enable_thinking": True');
  expect(python).toContain('"top_k": 11');
});

it('exports reasoning_effort instead of enable_thinking for gpt_oss snippets', () => {
  const options = {
    top_k: 20,
    top_p: 0.9,
    temperature: 0.7,
    max_tokens: 1024,
    enable_thinking: true,
    reasoning_effort: 'high' as const,
  };
  const shell = snippet('curl', 'http://127.0.0.1:31004', 'gpt-oss-120b', options);
  const python = snippet('Python', 'http://127.0.0.1:31004', 'gpt-oss-120b', options);
  for (const code of [shell, python]) {
    expect(code).toContain('"reasoning_effort": "high"');
    expect(code).not.toContain('enable_thinking');
  }
});

describe('architecture reasoning effort support', () => {
  it('reads efforts from capabilities when provided and falls back by architecture', () => {
    expect(supportedReasoningEfforts('qwen4_moe')).toEqual(['off', 'low', 'high', 'xhigh']);
    expect(supportedReasoningEfforts('muse_glimmer')).toEqual(['low', 'medium', 'high', 'xhigh']);
    expect(supportedReasoningEfforts('hy_v4_flash')).toEqual(['high', 'no_think']);
    expect(supportedReasoningEfforts('gpt_oss')).toEqual(['low', 'medium', 'high']);
    expect(supportedReasoningEfforts('unknown')).toEqual([]);
    expect(
      supportedReasoningEfforts('qwen4_moe', { reasoning_efforts: ['low', 'invalid', 'xhigh'] }),
    ).toEqual(['low', 'xhigh']);
    expect(supportedReasoningEfforts('qwen4_moe', { reasoning_efforts: [] })).toEqual([]);
  });

  it('resolves defaults and label keys for every supported effort level', () => {
    expect(defaultReasoningEffort([])).toBeUndefined();
    expect(defaultReasoningEffort(['off', 'low', 'high', 'xhigh'])).toBe('high');
    expect(defaultReasoningEffort(['low', 'medium', 'high'])).toBe('medium');
    expect(defaultReasoningEffort(['high', 'no_think'])).toBe('high');
    expect(resolveReasoningEffort('xhigh', ['off', 'low', 'high', 'xhigh'])).toBe('xhigh');
    expect(resolveReasoningEffort('medium', ['high', 'no_think'])).toBe('high');
    expect(resolveReasoningEffort('high', [])).toBeUndefined();
    expect(REASONING_EFFORTS.map(effortLabelKey)).toEqual([
      'effortOff',
      'effortNoThink',
      'effortLow',
      'effortMedium',
      'effortHigh',
      'effortXHigh',
    ]);
  });

  it('exports extended reasoning_effort values in curl and Python snippets', () => {
    for (const effort of ['off', 'no_think', 'xhigh'] as const) {
      const options = {
        top_k: 20,
        top_p: 0.9,
        temperature: 0.7,
        max_tokens: 1024,
        enable_thinking: effort === 'xhigh',
        reasoning_effort: effort,
      };
      expect(snippet('curl', 'http://127.0.0.1:31004', 'qwen4', options)).toContain(
        `"reasoning_effort": "${effort}"`,
      );
      expect(snippet('Python', 'http://127.0.0.1:31004', 'qwen4', options)).toContain(
        `"reasoning_effort": "${effort}"`,
      );
    }
  });
});

describe('line diff helper', () => {
  it('handles empty, identical, modified, inserted and deleted lines', () => {
    expect(diffLines('', '')).toEqual([]);
    expect(diffLines('a\nb', 'a\nb')).toEqual([
      { type: 'same', text: 'a' },
      { type: 'same', text: 'b' },
    ]);
    expect(diffLines('head\nold\ntail', 'head\nnew\ntail')).toEqual([
      { type: 'same', text: 'head' },
      { type: 'remove', text: 'old' },
      { type: 'add', text: 'new' },
      { type: 'same', text: 'tail' },
    ]);
    expect(diffLines('a\nb', 'a\nb\nc')).toEqual([
      { type: 'same', text: 'a' },
      { type: 'same', text: 'b' },
      { type: 'add', text: 'c' },
    ]);
    expect(diffLines('a\nb\nc', 'a\nc')).toEqual([
      { type: 'same', text: 'a' },
      { type: 'remove', text: 'b' },
      { type: 'same', text: 'c' },
    ]);
  });

  it('falls back cleanly without allocating huge DP tables on very large diffs', () => {
    const left = Array.from({ length: 600 }, (_, i) => 'left-' + i).join('\n');
    const right = Array.from({ length: 600 }, (_, i) => 'right-' + i).join('\n');
    const result = diffLines(left, right);
    expect(result).toHaveLength(1200);
    expect(result.slice(0, 600).every((line) => line.type === 'remove')).toBe(true);
    expect(result.slice(600).every((line) => line.type === 'add')).toBe(true);
  });
});
