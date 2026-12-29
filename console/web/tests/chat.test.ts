import { describe, expect, it } from 'vitest';
import { consumeCompletion, parseTools, snippet } from '../src/chat';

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
