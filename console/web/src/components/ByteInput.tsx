import { useState } from 'react';
import { useText } from '../i18n';
import type { Settings } from '../types';
import './ByteInput.css';

const powers = { bytes: 0, MiB: 20, GiB: 30 } as const;
type Unit = keyof typeof powers;

function preferredUnit(bytes: number): Unit {
  if (!bytes) return 'MiB';
  for (const unit of ['GiB', 'MiB'] as const) {
    const scale = 2 ** powers[unit];
    if (bytes >= scale && bytes % (scale / 8) === 0) return unit;
  }
  return 'bytes';
}

// A whole byte in a unit of 2^n bytes needs at most n decimal places.
export function byteText(bytes: number, unit: Unit): string {
  if (!Number.isSafeInteger(bytes)) return '';
  if (unit === 'bytes') return String(bytes);
  return (bytes / 2 ** powers[unit]).toFixed(powers[unit]).replace(/\.?0+$/, '');
}

export function formatBytes(bytes: number): string {
  if (!Number.isSafeInteger(bytes)) return '—';
  const unit = preferredUnit(bytes);
  return byteText(bytes, unit) + ' ' + unit;
}

export function parseBytes(text: string, unit: Unit): number | '' {
  if (!text) return '';
  if (text.length > 64 || !/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(text)) return NaN;
  const [whole, fraction = ''] = text.split('.');
  // Check divisibility before converting to Number to avoid rounding fractional bytes.
  const scaled = BigInt(whole + fraction) << BigInt(powers[unit]);
  const divisor = 10n ** BigInt(fraction.length);
  const bytes = scaled / divisor;
  return scaled % divisor === 0n && bytes <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(bytes) : NaN;
}

interface Props {
  id: string;
  name: string;
  label: string;
  value?: Settings[string];
  min?: number;
  max?: number;
  disabled?: boolean;
  optional?: boolean;
  onChange: (value: Settings[string]) => void;
}

export function ByteInput({
  id,
  name,
  label,
  value,
  min = 0,
  max = Number.MAX_SAFE_INTEGER,
  disabled,
  optional,
  onChange,
}: Props) {
  const t = useText();
  const bytes = value === '' || value === undefined ? '' : Number(value);
  const [unit, setUnit] = useState(() => preferredUnit(Number(bytes)));
  const [draft, setDraft] = useState<{ text: string; bytes: number | '' }>();
  const text =
    draft && Object.is(draft.bytes, bytes) ? draft.text : bytes === '' ? '' : byteText(bytes, unit);
  const invalid = bytes !== '' && !Number.isSafeInteger(bytes);
  const error = invalid
    ? t('configWholeBytes')
    : bytes !== '' && (bytes < min || bytes > max)
      ? t('configByteRange', { min: formatBytes(min), max: formatBytes(max) })
      : '';
  const hint = error || (bytes !== '' && unit !== 'bytes' ? bytes + ' bytes' : '');
  return (
    <>
      <div className="byte-input">
        <input
          id={id}
          name={name}
          type="text"
          inputMode="decimal"
          value={text}
          required={!optional}
          disabled={disabled}
          placeholder={optional ? t('defaultOption') : undefined}
          aria-invalid={!!error || (!optional && bytes === '')}
          aria-describedby={hint ? id + '-bytes' : undefined}
          ref={(node) => node?.setCustomValidity(error)}
          onChange={(e) => {
            const text = e.target.value;
            const bytes = parseBytes(text, unit);
            setDraft({ text, bytes });
            onChange(bytes);
          }}
        />
        <select
          aria-label={t('configByteUnit', { name: label })}
          value={unit}
          disabled={disabled || invalid}
          onChange={(e) => {
            setDraft(undefined);
            setUnit(e.target.value as Unit);
          }}
        >
          {Object.keys(powers).map((u) => (
            <option key={u}>{u}</option>
          ))}
        </select>
      </div>
      {hint && (
        <small className={error ? 'red' : 'mono'} id={id + '-bytes'}>
          {hint}
        </small>
      )}
    </>
  );
}
