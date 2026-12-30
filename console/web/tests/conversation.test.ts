import { describe, expect, it } from 'vitest';
import { blankReply } from '../src/chat';
import { initialChatState, syncRunId } from '../src/chatStore';
import {
  answer,
  DecodeWindow,
  decodeRate,
  begin,
  messagesFor,
  selectVersion,
  updateLast,
  type Attempt,
  type Turn,
} from '../src/conversation';

function result(content: string): Attempt {
  return {
    response: { ...blankReply(), content, finish: 'stop' },
    first: 10,
    duration: 35,
    elapsed: 50,
  };
}

function append(turns: Turn[], input: string, content: string) {
  return updateLast(begin(turns, input), result(content));
}

describe('conversation versions', () => {
  it('starts each reply empty and publishes independent streaming snapshots', () => {
    const prior = append([], 'first', 'one');
    const next = begin(prior, 'second');
    const attempt = result('partial');
    const frame = updateLast(next, attempt);
    attempt.response = result('done').response;
    attempt.elapsed = 100;
    const final = updateLast(next, attempt);
    expect(prior).toHaveLength(1);
    expect(final[0]).toBe(prior[0]);
    expect(answer(next[1])).toEqual({ response: blankReply(), first: null, duration: null, elapsed: null });
    expect(answer(frame[1])).toEqual(result('partial'));
    expect(answer(final[1])).toEqual(attempt);
  });

  it('retries the original question, restores both continuations and preserves nested versions', () => {
    const start = append([], 'first', 'one');
    const firstPath = append(append(start, 'second', 'two'), 'third', 'three');
    const retry = begin(firstPath, 'unsent draft', 1);
    expect(retry).toHaveLength(2);
    expect(retry[1].selected).toBe(1);
    expect(answer(retry[1]).response).toEqual(blankReply());
    expect(messagesFor(retry, '')).toEqual([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'one' },
      { role: 'user', content: 'second' },
    ]);
    const nested = append(updateLast(retry, result('two B')), 'other third', 'three B');
    const root = begin(nested, '', 0);
    expect(messagesFor(root, '')).toEqual([{ role: 'user', content: 'first' }]);
    const alternate = append(updateLast(root, result('one B')), 'another question', 'another reply');
    const restored = selectVersion(alternate, 0, 0);
    expect(restored.slice(1)).toEqual(nested.slice(1));
    expect(restored[2]).toBe(nested[2]);
    const original = selectVersion(restored, 1, 0);
    expect(answer(original[1])).toBe(answer(firstPath[1]));
    expect(original[2]).toBe(firstPath[2]);
    expect(firstPath[1].versions).toHaveLength(1);

    const extended = append(original, 'fourth', 'four');
    const other = selectVersion(extended, 0, 1);
    expect(other.map(answer)).toEqual(alternate.map(answer));
    expect(other[1]).toBe(alternate[1]);
    const back = selectVersion(other, 0, 0);
    expect(back).toEqual(extended);
    const nestedAgain = selectVersion(back, 1, 1);
    expect(nestedAgain.map(answer)).toEqual(restored.map(answer));
    expect(nestedAgain[2]).toBe(restored[2]);
    expect(selectVersion(nestedAgain, 1, 0)).toEqual(extended);
  });

  it('keeps newer attempts when retrying from an older version', () => {
    const original = append([], 'question', 'one');
    const failed = updateLast(begin(original, '', 0), { ...result('two'), failed: true });
    const fromFirst = selectVersion(failed, 0, 0);
    const third = updateLast(begin(fromFirst, '', 0), result('three'));
    expect(third[0].versions).toHaveLength(3);
    expect(third[0].selected).toBe(2);
    expect(answer(selectVersion(third, 0, 1)[0])).toEqual(answer(failed[0]));
    expect(answer(selectVersion(third, 0, 0)[0])).toEqual(answer(original[0]));
    expect(answer(third[0])).toEqual(result('three'));
  });

  it('leaves the array untouched for invalid indices and redundant selections', () => {
    const turns = append([], 'question', 'reply');
    expect(selectVersion(turns, 0, 0)).toBe(turns);
    for (const index of [-1, 0.5, 1, NaN]) {
      expect(selectVersion(turns, index, 0)).toBe(turns);
      expect(selectVersion(turns, 0, index)).toBe(turns);
      expect(begin(turns, 'ignored', index)).toBe(turns);
    }
    const empty: Turn[] = [];
    expect(updateLast(empty, result('late reply'))).toBe(empty);
    expect(messagesFor(empty, 'system')).toEqual([]);
  });
});

it('sends only the selected successful text pairs, the optional system message and the final question', () => {
  const first = append([], 'old question', 'hidden text');
  const selected = result('  answer  ');
  selected.response.finish = null; // A stream can end with [DONE] and no finish_reason.
  selected.response.reasoning = 'private reasoning';
  selected.response.tools = [{ name: 'lookup', arguments: '{}' }];
  let turns = updateLast(begin(first, '', 0), selected);
  turns = updateLast(begin(turns, 'failed'), { ...result('partial'), failed: true });
  turns = updateLast(begin(turns, 'stopped'), { ...result('partial'), stopped: true });
  turns = append(turns, 'empty reply', '');
  turns = begin(turns, '  next question\n');
  const expected = [
    { role: 'user', content: 'old question' },
    { role: 'assistant', content: '  answer  ' },
    { role: 'user', content: '  next question\n' },
  ];
  expect(messagesFor(turns, '  \t')).toEqual(expected);
  expect(messagesFor(turns, '  system\n')).toEqual([{ role: 'system', content: '  system\n' }, ...expected]);
});

describe('per-reply Decode speed', () => {
  it('uses cumulative engine samples and drops the slow start after two seconds', () => {
    const meter = new DecodeWindow();
    const sample = (completion_tokens: number, decode_ms: number) =>
      meter.sample({ prompt_tokens: 300, completion_tokens, decode_ms });
    expect(sample(1, 0)).toBeUndefined();
    expect(sample(3, 100)).toBeUndefined();
    expect(sample(11, 500)).toBe(20);
    expect(sample(11, 500)).toBeUndefined();
    expect(sample(61, 1000)).toBe(60);
    expect(sample(211, 2500)).toBe(100);
  });

  it('keeps live and final rates separate and never invents a one-token speed', () => {
    const attempt = result('reply');
    attempt.liveRate = 80;
    attempt.response.usage = { prompt_tokens: 300, completion_tokens: 41, decode_ms: 1000 };
    expect(decodeRate(attempt, true)).toBe(80);
    expect(decodeRate(attempt, false)).toBe(40);
    expect(decodeRate({ ...attempt, stopped: true }, false)).toBeNull();
    expect(decodeRate({ ...attempt, failed: true }, false)).toBeNull();
    attempt.response.usage.completion_tokens = 1;
    expect(decodeRate(attempt, false)).toBeNull();
  });
});

describe('in-memory chat store run transitions', () => {
  it('preserves state on same run or transient disconnects and clears on a new run', () => {
    const initial = {
      ...initialChatState(null),
      input: 'Draft before connect',
      system: 'Be brief',
    };
    const attached = syncRunId(initial, 'run-a');
    expect(attached.runId).toBe('run-a');
    expect(attached.input).toBe('Draft before connect');

    const withTurns = {
      ...attached,
      turns: append([], 'hello', 'world'),
      toolInput: '[]',
    };
    expect(syncRunId(withTurns, 'run-a')).toBe(withTurns);
    expect(syncRunId(withTurns, null)).toBe(withTurns);

    const switched = syncRunId(withTurns, 'run-b');
    expect(switched.runId).toBe('run-b');
    expect(switched.turns).toEqual([]);
    expect(switched.input).toBe('');
    expect(switched.system).toBe('');
    expect(switched.toolInput).toBe('');
  });
});
