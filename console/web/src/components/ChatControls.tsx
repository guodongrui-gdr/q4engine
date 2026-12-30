import { useState } from 'react';
import { effortLabelKey, validSampling, type ChatSettings, type ReasoningEffort } from '../chat';
import { useText } from '../i18n';
import { Dialog, Notice } from './UI';

export function SamplingFields({
  settings,
  change,
  disabled = !change,
  prefix = '',
  efforts,
}: {
  settings: ChatSettings;
  change?: (settings: ChatSettings) => void;
  disabled?: boolean;
  prefix?: string;
  efforts?: readonly ReasoningEffort[];
}) {
  const t = useText();
  const effortOptions: readonly ReasoningEffort[] =
    efforts !== undefined
      ? efforts
      : settings.reasoning_effort
        ? (['low', 'medium', 'high'] as const).includes(
            settings.reasoning_effort as 'low' | 'medium' | 'high',
          )
          ? (['low', 'medium', 'high'] as const)
          : [settings.reasoning_effort]
        : [];
  const selectedEffort =
    settings.reasoning_effort && effortOptions.includes(settings.reasoning_effort)
      ? settings.reasoning_effort
      : effortOptions[0];
  return (
    <>
      <div className="field-grid">
        {(
          [
            ['temperature', 'Temperature', 0, 100, 'any'],
            ['top_p', 'Top P', 0.000001, 1, 'any'],
            ['top_k', 'Top K', -1, 1000000, 1],
            ['max_tokens', t('maxTokens'), 1, undefined, 1],
          ] as const
        ).map(([key, title, min, max, step]) => (
          <label className="field" key={key}>
            {title}
            <input
              type="number"
              name={prefix + key}
              form={prefix ? undefined : 'chat'}
              disabled={disabled}
              min={min}
              max={max}
              step={step}
              required
              value={Number.isFinite(settings[key]) ? settings[key] : ''}
              onChange={(e) => change?.({ ...settings, [key]: e.target.valueAsNumber })}
            />
          </label>
        ))}
      </div>
      {effortOptions.length > 0 ? (
        <label className="field">
          {t('reasoningEffort')}
          <select
            name={prefix + 'reasoning_effort'}
            disabled={disabled}
            value={selectedEffort}
            onChange={(e) => {
              const next = e.target.value as ReasoningEffort;
              change?.({
                ...settings,
                reasoning_effort: next,
                enable_thinking: next !== 'off' && next !== 'no_think',
              });
            }}
          >
            {effortOptions.map((effort) => (
              <option key={effort} value={effort}>
                {t(effortLabelKey(effort))}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <label className="flex">
          <input
            type="checkbox"
            name={prefix + 'enable_thinking'}
            disabled={disabled}
            checked={settings.enable_thinking}
            onChange={(e) => change?.({ ...settings, enable_thinking: e.target.checked })}
          />
          {t('enableThinking')}
        </label>
      )}
      {!validSampling(settings) && <Notice>{t('invalidSampling')}</Notice>}
    </>
  );
}

export function CompareSetup({
  settings,
  efforts,
  close,
  start,
  ready,
}: {
  settings: ChatSettings;
  efforts?: readonly ReasoningEffort[];
  close: () => void;
  start: (alternate: ChatSettings) => void;
  ready: boolean;
}) {
  const t = useText();
  const [alternate, setAlternate] = useState(() => ({
    ...settings,
    temperature: settings.temperature === 0 ? 0.7 : 0,
  }));
  return (
    <Dialog
      className="chat-ab-dialog"
      title={t('chatCompareTitle')}
      onClose={close}
      footer={
        <>
          <button className="button" onClick={close}>
            {t('cancel')}
          </button>
          <button
            className="button primary"
            disabled={!ready || !validSampling(alternate)}
            onClick={() => start(alternate)}
          >
            {t('chatCompareStart')}
          </button>
        </>
      }
    >
      <p>{t('chatCompareHint')}</p>
      <div className="grid-two">
        <section className="stack">
          <h3>{t('chatCompareA')}</h3>
          <SamplingFields settings={settings} efforts={efforts} prefix="a_" />
        </section>
        <section className="stack">
          <h3>{t('chatCompareB')}</h3>
          <SamplingFields settings={alternate} change={setAlternate} efforts={efforts} prefix="b_" />
        </section>
      </div>
      {!ready && <Notice>{t('chatUnavailable')}</Notice>}
    </Dialog>
  );
}

const sampleTools = JSON.stringify(
  [
    {
      type: 'function',
      function: {
        name: 'lookup_temperature',
        description: 'Read a sensor temperature in degrees Celsius.',
        parameters: {
          type: 'object',
          properties: { sensor_id: { type: 'string' } },
          required: ['sensor_id'],
        },
      },
    },
  ],
  null,
  2,
);

export function PromptTemplates({
  insert,
  toolInput,
  disabled,
}: {
  insert: (prompt: string, tools?: string) => void;
  toolInput: string;
  disabled: boolean;
}) {
  const t = useText();
  const toolConflict = !!toolInput.trim() && toolInput !== sampleTools;
  return (
    <select
      className="chat-templates"
      value=""
      aria-label={t('chatPromptTemplates')}
      disabled={disabled}
      onChange={(event) => {
        switch (event.target.value) {
          case 'math':
            insert(t('chatMathPrompt'));
            break;
          case 'code':
            insert(t('chatCodePrompt'));
            break;
          case 'long': {
            const rows = Array.from({ length: 512 }, (_, i) =>
              [i + 1, 20 + ((i * 17) % 37) / 10, i === 321 ? 'ALARM' : 'OK'].join(', '),
            );
            insert([t('chatLongPrompt'), 'id, °C, status', ...rows].join('\n'));
            break;
          }
          case 'tool':
            if (!toolConflict) insert(t('chatToolPrompt'), sampleTools);
            break;
        }
      }}
    >
      <option value="" disabled>
        {t('chatPromptTemplates')}
      </option>
      <option value="code">{t('chatCodeTest')}</option>
      <option value="math">{t('chatMathTest')}</option>
      <option value="long">{t('chatLongTest')}</option>
      <option value="tool" disabled={toolConflict}>
        {toolConflict ? t('chatToolConflict') : t('chatToolTest')}
      </option>
    </select>
  );
}
