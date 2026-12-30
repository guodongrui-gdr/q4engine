import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { blankReply } from '../src/chat';
import { ChatTelemetry } from '../src/components/ChatTelemetry';
import type { Attempt } from '../src/conversation';

const attempt: Attempt = {
  response: { ...blankReply(), usage: { prompt_tokens: 1200, completion_tokens: 34 } },
  first: null,
  elapsed: null,
  duration: null,
};

function render(attempt?: Attempt, limit?: number | null) {
  return renderToStaticMarkup(createElement(ChatTelemetry, { attempt, limit }));
}

it('counts only reported tokens, clamps remaining capacity and keeps the real usage visible', () => {
  const html = render(attempt, 4096);
  expect(html).toContain('1,234 / 4,096');
  expect(html).toContain('2,862');
  expect(html).toContain('width:30.127%');
  const over = render(attempt, 1024);
  expect(over).toContain('1,234 / 1,024');
  expect(over).toContain('width:100%');
  expect(over).toMatch(/chat-remaining">[^<]*0/);
});

it('does not claim a remaining capacity without both usage and a known limit', () => {
  expect(render()).toBe('');
  const noUsage = render(undefined, 4096);
  expect(noUsage).toContain('— / 4,096');
  expect(noUsage).not.toContain('chat-remaining');
  for (const limit of [null, undefined, 0, -1, Infinity]) {
    const noLimit = render(attempt, limit);
    expect(noLimit).toContain('1,234 / —');
    expect(noLimit).not.toContain('meter');
    expect(noLimit).not.toContain('chat-remaining');
  }
});

it('plots by engine time and only draws a trend with distinct samples', () => {
  const a = { ms: 500, rate: 20 };
  expect(render({ ...attempt, rates: [a] })).not.toContain('polyline');
  expect(render({ ...attempt, rates: [a, a] })).not.toContain('polyline');
  const html = render({ ...attempt, rates: [a, { ms: 1000, rate: 10 }, { ms: 2500, rate: 0 }] });
  expect(html).toContain('0.0,2.0 60.0,24.0 240.0,46.0');
  expect(html).toContain('0 – 20 tok/s');
  expect(html).toContain('500 ms');
  expect(html).toContain('2.5 s');
  const flat = render({
    ...attempt,
    rates: [
      { ms: 0, rate: 0 },
      { ms: 500, rate: 0 },
    ],
  });
  expect(flat).toContain('0.0,46.0 240.0,46.0');
});
