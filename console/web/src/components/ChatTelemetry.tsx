import { memo } from 'react';
import type { Attempt } from '../conversation';
import { duration, known, num } from '../format';
import { useText } from '../i18n';
import { Meter } from './UI';
import './chatTelemetry.css';

const DecodeCurve = memo(function DecodeCurve({ rates }: Pick<Attempt, 'rates'>) {
  const t = useText();
  if (!rates || rates.length < 2) return null;
  const start = rates[0].ms;
  const end = rates[rates.length - 1].ms;
  if (end <= start) return null;
  const values = rates.map((p) => p.rate);
  const peak = Math.max(...values);
  // Preserve pauses on the engine clock even when the browser receives several samples together.
  const points = rates.map(({ ms, rate }) => {
    const x = ((ms - start) / (end - start)) * 240;
    const y = peak ? 46 - (rate / peak) * 44 : 46;
    return x.toFixed(1) + ',' + y.toFixed(1);
  });
  return (
    <div className="chat-rate-curve caption" title={t('liveDecode')}>
      <div className="spread wrap">
        <span>{t('chatSpeedCurve')}</span>
        <span className="mono">
          {num(Math.min(...values), 1)} – {num(peak, 1)} tok/s
        </span>
      </div>
      <svg viewBox="0 0 240 48" preserveAspectRatio="none" aria-hidden>
        <polyline points={points.join(' ')} vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="spread mono">
        <span>{duration(start)}</span>
        <span>{duration(end)}</span>
      </div>
    </div>
  );
});

export function ChatTelemetry({ attempt, limit }: { attempt?: Attempt; limit?: number | null }) {
  const t = useText();
  const usage = attempt?.response.usage;
  const capacity = known(limit) && Number.isSafeInteger(limit) && limit > 0 ? limit : null;
  const used = usage ? usage.prompt_tokens + usage.completion_tokens : null;
  return (
    <>
      {(used !== null || capacity !== null) && (
        <div className="chat-context caption">
          <div className="spread wrap">
            <span>{t('chatContext')}</span>
            <span className="mono">
              {num(used)} / {num(capacity)}
            </span>
          </div>
          {capacity !== null && used !== null && (
            <>
              <Meter
                value={used / capacity}
                color={used >= 0.9 * capacity ? 'var(--amber)' : 'var(--blue)'}
              />
              <span className="chat-remaining">
                {t('chatRemaining', { tokens: num(Math.max(0, capacity - used)) })}
              </span>
            </>
          )}
        </div>
      )}
      <DecodeCurve rates={attempt?.rates} />
    </>
  );
}
