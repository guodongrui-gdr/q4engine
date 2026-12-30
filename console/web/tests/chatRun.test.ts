import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { endSession, queries } from '../src/api';
import { chatFailure, traceReference, validSampling, type ChatSettings } from '../src/chat';
import { runChat } from '../src/chatRun';
import { answer, begin, emptyAttempt, selectVersion, updateLast, type Turn } from '../src/conversation';

const modelRun = 'd'.repeat(32);
const sample = { top_k: 32, temperature: 0.2, top_p: 0.8, max_tokens: 1024, enable_thinking: true };
const profile = { settings: sample, system: 'Temporary system', toolInput: '[{"type":"function"}]' };
const alternate = { ...sample, temperature: 0.9 };
const previous = emptyAttempt();
previous.response.content = 'First reply';
const previousTurns = updateLast(begin([], 'First prompt'), previous);
const payload = () => ({
  turns: previousTurns,
  prompt: 'Second prompt',
  profile,
  signal: new AbortController().signal,
  publish: vi.fn(),
});

function stream(id: number, options: { content?: string; samples?: number; failure?: string } = {}) {
  const events: unknown[] = [
    { choices: [{ delta: { content: options.content ?? 'Answer ' + id } }] },
    ...Array.from({ length: options.samples ?? 3 }, (_, i) => ({
      choices: [],
      usage: { prompt_tokens: 50, completion_tokens: 1 + i * 25, decode_ms: 500 * i },
    })),
  ];
  if (options.failure) events.push({ error: { code: options.failure, message: 'Private failure' } });
  const body = events.map((event) => 'data: ' + JSON.stringify(event) + '\n\n').join('') + 'data: [DONE]\n\n';
  return new Response(body, {
    headers: {
      'content-type': 'text/event-stream',
      'X-Q4-Run-Id': modelRun,
      'X-Q4-Request-Id': String(id),
    },
  });
}

const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  vi.stubGlobal('fetch', fetchMock.mockReset());
});

afterEach(() => vi.unstubAllGlobals());

it('requires a safe, paired run and request identifier', () => {
  const headers = new Headers({ 'X-Request-Id': '42', 'X-Q4-Request-Id': '42' });
  expect(traceReference(headers)).toBeUndefined();
  headers.set('X-Q4-Run-Id', modelRun);
  expect(traceReference(headers)).toEqual({ run_id: modelRun, request_id: 42 });
  for (const value of ['0', '1.5', '-1', '1e3', '2/2', '9007199254740992']) {
    headers.set('X-Q4-Request-Id', value);
    expect(traceReference(headers)).toBeUndefined();
  }
  headers.set('X-Q4-Request-Id', '42');
  headers.set('X-Q4-Run-Id', 'abc');
  expect(traceReference(headers)).toBeUndefined();
});

describe('sequential sampling comparisons', () => {
  it('uses identical conversation history, independent settings, telemetry and trace ids', async () => {
    fetchMock.mockResolvedValueOnce(stream(12, { samples: 151 })).mockResolvedValueOnce(stream(13));
    const input = payload();
    await runChat({ ...input, alternate });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const sent = fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
    expect(sent[0].messages).toEqual([
      { role: 'system', content: profile.system },
      { role: 'user', content: 'First prompt' },
      { role: 'assistant', content: 'First reply' },
      { role: 'user', content: 'Second prompt' },
    ]);
    expect(sent[1]).toEqual({ ...sent[0], temperature: alternate.temperature });
    expect(sent[0].tools).toEqual([{ type: 'function' }]);
    expect(sent[0]).not.toHaveProperty('reasoning_effort');
    const final = input.publish.mock.lastCall?.[0] as Turn[];
    expect(final).toHaveLength(2);
    const b = answer(final[1]);
    const a = answer(selectVersion(final, 1, 0)[1]);
    expect(b.profile?.settings).toEqual(alternate);
    expect(a.profile).toEqual(profile);
    expect(a.response.content).toBe('Answer 12');
    expect(b.response.content).toBe('Answer 13');
    expect(a.trace).toEqual({ run_id: modelRun, request_id: 12 });
    expect(b.trace).toEqual({ run_id: modelRun, request_id: 13 });
    expect(a.rates).toHaveLength(120);
    expect(a.rates?.at(-1)).toEqual({ ms: 75000, rate: 50 });
    expect(b.rates).toEqual([
      { ms: 500, rate: 50 },
      { ms: 1000, rate: 50 },
    ]);
    expect(previousTurns).toHaveLength(1);
  });

  it('keeps GPT-OSS effort separate from other models’ thinking control', async () => {
    const input = payload();
    const settings: ChatSettings = { ...sample, reasoning_effort: 'high' };
    fetchMock.mockResolvedValueOnce(stream(1)).mockResolvedValueOnce(stream(2));
    await runChat({
      ...input,
      profile: { ...profile, settings },
      alternate: { ...settings, reasoning_effort: 'low' },
    });
    const sent = fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
    expect(sent.map((body) => body.reasoning_effort)).toEqual(['high', 'low']);
    for (const body of sent) expect(body).not.toHaveProperty('enable_thinking');
  });

  it('never sends B after an error or a stop while A was pending', async () => {
    const failed = payload();
    fetchMock.mockResolvedValueOnce(stream(1, { failure: 'chat_context' }));
    await runChat({ ...failed, alternate });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const result = answer(failed.publish.mock.lastCall?.[0][1]);
    expect(result.failure).toBe('chat_context');
    expect(JSON.stringify(result)).not.toContain('Private failure');

    const abort = new AbortController();
    const stopped = payload();
    fetchMock.mockImplementationOnce(async () => {
      abort.abort();
      return stream(2);
    });
    await runChat({ ...stopped, alternate, signal: abort.signal });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(answer(stopped.publish.mock.lastCall?.[0][1]).stopped).toBe(true);
  });

  it('does not start either request when the second profile is invalid', async () => {
    for (const patch of [{ max_tokens: 0 }, { temperature: NaN }, { top_p: 0 }, { top_k: 1.1 }]) {
      const invalid = { ...alternate, ...patch };
      expect(validSampling(invalid)).toBe(false);
      await runChat({ ...payload(), alternate: invalid });
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('keeps A usable after B fails and maps unknown error content to a safe reason', async () => {
    const input = payload();
    fetchMock
      .mockResolvedValueOnce(stream(1))
      .mockResolvedValueOnce(Response.json({ detail: 'Private failure' }, { status: 503 }));
    await runChat({ ...input, alternate });
    const turns = input.publish.mock.lastCall?.[0] as Turn[];
    expect(answer(turns[1]).failure).toBe('chat_unavailable');
    expect(answer(selectVersion(turns, 1, 0)[1]).response.content).toBe('Answer 1');
    expect(JSON.stringify(turns)).not.toContain('Private failure');
    expect(chatFailure('chat_busy', 503)).toBe('chat_busy');
    expect(chatFailure('arbitrary', 422)).toBe('chat_invalid');
    expect(chatFailure('arbitrary', 504)).toBe('chat_timeout');
    expect(chatFailure('arbitrary')).toBe('chat_interrupted');
    expect(chatFailure(null, 0)).toBe('chat_network');
  });

  it('sends extended reasoning_effort values and rejects unsupported values', async () => {
    const input = payload();
    const settingsA: ChatSettings = { ...sample, reasoning_effort: 'xhigh' };
    const settingsB: ChatSettings = { ...sample, reasoning_effort: 'no_think', enable_thinking: false };
    fetchMock.mockResolvedValueOnce(stream(10)).mockResolvedValueOnce(stream(11));
    await runChat({
      ...input,
      profile: { ...profile, settings: settingsA },
      alternate: settingsB,
    });
    const sent = fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
    expect(sent.map((body) => body.reasoning_effort)).toEqual(['xhigh', 'no_think']);
    expect(validSampling({ ...sample, reasoning_effort: 'off' })).toBe(true);
    expect(
      validSampling({ ...sample, reasoning_effort: 'invalid' as ChatSettings['reasoning_effort'] }),
    ).toBe(false);
  });

  it('tracks explicit logout separately from session expiry', () => {
    endSession();
    expect(queries.getQueryData(['session'])).toEqual({ authenticated: false });
    endSession(true);
    expect(queries.getQueryData(['session'])).toEqual({ authenticated: false, expired: true });
  });
});
