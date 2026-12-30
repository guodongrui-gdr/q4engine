import { expect, it } from 'vitest';
import { byteText, formatBytes, parseBytes } from '../src/components/ByteInput';
import { isValidSetting, makePatch } from '../src/components/Settings';

it('shows compact binary units without losing byte precision', () => {
  expect(formatBytes(268435456)).toBe('256 MiB');
  expect(formatBytes(1.5 * 2 ** 30)).toBe('1.5 GiB');
  expect(formatBytes(268435457)).toBe('268435457 bytes');
  expect(formatBytes(NaN)).toBe('—');
});

it('keeps the same byte count when switching units, even at one byte', () => {
  for (const bytes of [0, 1, 16384, 123456789, 10 * 2 ** 30, 2 ** 35, Number.MAX_SAFE_INTEGER]) {
    for (const unit of ['bytes', 'MiB', 'GiB'] as const) {
      expect(parseBytes(byteText(bytes, unit), unit)).toBe(bytes);
    }
  }
  expect(byteText(1, 'GiB')).toBe('0.000000000931322574615478515625');
  expect(byteText(10 * 2 ** 30, 'GiB')).toBe('10');
});

it('preserves explicit zero, cleared fields, and exact fractions', () => {
  expect(parseBytes('', 'bytes')).toBe('');
  expect(parseBytes('0', 'MiB')).toBe(0);
  expect(parseBytes('0.', 'MiB')).toBe(0);
  expect(parseBytes('.5', 'GiB')).toBe(2 ** 29);
  expect(parseBytes('001.500', 'MiB')).toBe(1572864);
  expect(parseBytes('16384.0', 'bytes')).toBe(16384);
});

it('rejects fractional bytes, unsafe integers and malformed text before rounding', () => {
  expect(parseBytes('0.1', 'MiB')).toBeNaN();
  expect(parseBytes('0.99999999999999999999999999999999999999', 'GiB')).toBeNaN();
  expect(parseBytes('1.5', 'bytes')).toBeNaN();
  expect(parseBytes('9007199254740992', 'bytes')).toBeNaN();
  for (const input of ['.', ' ', '1.2.3', 'Infinity', '-1', '0xff', '5e+8', '1'.repeat(1000)]) {
    expect(parseBytes(input, 'GiB')).toBeNaN();
  }
});

it('passes byte counts to preflight and blocks invalid drafts after filtering', () => {
  const base = { scratch_bytes: 268435456, max_body_bytes: 1048576 };
  expect(makePatch({ scratch_bytes: parseBytes('.25', 'GiB') }, base)).toEqual({});
  expect(makePatch({ scratch_bytes: parseBytes('512', 'MiB') }, base)).toEqual({ scratch_bytes: 536870912 });
  for (const text of ['', '0.1', '0.0078125', '1025']) {
    const patch = makePatch({ max_body_bytes: parseBytes(text, 'MiB') }, base);
    expect(isValidSetting('max_body_bytes', patch.max_body_bytes, 'qwen4_moe')).toBe(false);
  }
});
