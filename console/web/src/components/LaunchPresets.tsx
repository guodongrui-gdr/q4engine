import { useId, useState, type FormEvent } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Bookmark, Trash2 } from 'lucide-react';
import { api, ApiError, errorText, queries } from '../api';
import { useText } from '../i18n';
import type { Model, Models, Settings } from '../types';
import { IconButton, Notice, Spinner } from './UI';
import './launch-presets.css';

type Preset = NonNullable<Model['presets']>[number];
type Change = { kind: 'save' | 'delete'; name: string; expected_options: Settings | null };
type Feedback = { key: 'modelPresetSaved' | 'modelPresetDeleted' | 'modelPresetLoaded'; name: string };

export function LaunchPresets({
  model,
  options,
  disabled,
  conflict,
  onBusy,
  onLoad,
}: {
  model: Model;
  options: Settings;
  disabled: boolean;
  conflict: boolean;
  onBusy: (busy: boolean) => void;
  onLoad: (settings: Settings) => void;
}) {
  const t = useText();
  const label = useId();
  const presets = model.presets ?? [];
  const [selected, setSelected] = useState('');
  const [input, setInput] = useState('');
  const [confirm, setConfirm] = useState<Change | null>(null);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const chosen = presets.find((p) => p.name === selected);
  const name = input.trim();
  const existing = presets.find((p) => p.name === name);
  const full = presets.length >= 32 && !existing;
  const write = useMutation({
    mutationFn: ({ kind, name, expected_options }: Change) =>
      api<{ presets: Preset[] }>(kind === 'delete' ? 'models/presets/delete' : 'models/presets', {
        id: model.id,
        name,
        expected_options,
        ...(kind === 'save' ? { options } : {}),
      }),
    onSuccess: ({ presets }, { name, kind }) => {
      queries.setQueryData<Models>(
        ['models'],
        (data) =>
          data && {
            ...data,
            models: data.models.map((m) => (m.id === model.id ? { ...m, presets } : m)),
          },
      );
      setSelected(kind === 'save' ? name : '');
      if (kind === 'save' || input.trim() === name) setInput(kind === 'save' ? name : '');
      setFeedback({ key: kind === 'save' ? 'modelPresetSaved' : 'modelPresetDeleted', name });
    },
    onSettled: () => {
      onBusy(false);
      void queries.invalidateQueries({ queryKey: ['models'] });
    },
  });
  const locked = disabled || write.isPending;
  const cannotSave = locked || conflict || !name || full;

  function clear() {
    write.reset();
    setFeedback(null);
    setConfirm(null);
  }

  function apply(change: Change) {
    if (locked || (change.kind === 'save' && cannotSave)) return;
    clear();
    if (change.kind === 'save' && !document.forms.namedItem('profile')?.reportValidity()) return;
    onBusy(true);
    write.mutate(change);
  }

  function save(event: FormEvent) {
    event.preventDefault();
    if (cannotSave) return;
    const change: Change = { kind: 'save', name, expected_options: existing?.options ?? null };
    if (!existing) return apply(change);
    clear();
    if (document.forms.namedItem('profile')?.reportValidity()) setConfirm(change);
  }

  return (
    <section className="launch-presets" aria-labelledby={label} aria-busy={write.isPending}>
      <div className="spread">
        <h3 id={label} className="flex">
          <Bookmark size={15} />
          {t('modelPresets')}
        </h3>
        <span className="caption mono flex">
          {write.isPending && <Spinner />}
          {presets.length} / 32
        </span>
      </div>
      {presets.length > 0 && (
        <div className="flex">
          <select
            name="preset"
            aria-label={t('modelPresetChoose')}
            disabled={locked}
            value={chosen?.name ?? ''}
            onChange={(e) => {
              clear();
              setSelected(e.target.value);
            }}
          >
            <option value="">{t('modelPresetChoose')}</option>
            {presets.map((p) => (
              <option value={p.name} key={p.name}>
                {p.name}
              </option>
            ))}
          </select>
          <button
            className="button"
            type="button"
            data-action="preset-load"
            disabled={locked || !chosen}
            onClick={() => {
              if (!chosen) return;
              clear();
              onLoad(chosen.options);
              setInput(chosen.name);
              setFeedback({ key: 'modelPresetLoaded', name: chosen.name });
            }}
          >
            {t('modelPresetLoad')}
          </button>
          <IconButton
            icon={Trash2}
            label={t('modelPresetDelete')}
            data-action="preset-delete"
            disabled={locked || !chosen}
            onClick={() => {
              if (!chosen) return;
              clear();
              setConfirm({ kind: 'delete', name: chosen.name, expected_options: chosen.options });
            }}
          />
        </div>
      )}
      <form onSubmit={save} className="flex">
        <input
          type="text"
          name="preset_name"
          aria-label={t('modelPresetName')}
          autoComplete="off"
          placeholder={t('modelPresetExample')}
          maxLength={48}
          value={input}
          disabled={locked}
          onChange={(e) => {
            clear();
            setInput(e.target.value);
          }}
        />
        <button type="submit" className="button" data-action="preset-save" disabled={cannotSave}>
          {t(existing ? 'modelPresetReplace' : 'modelPresetSave')}
        </button>
      </form>
      <small>{t(full ? 'modelPresetFull' : 'modelPresetHint')}</small>
      {confirm && (
        <Notice>
          {t(confirm.kind === 'save' ? 'modelPresetReplaceConfirm' : 'modelPresetDeleteConfirm', {
            name: confirm.name,
          })}
          <div className="actions">
            <button type="button" className="button small" onClick={clear}>
              {t('cancel')}
            </button>
            <button
              type="button"
              className="button small danger"
              data-action="preset-confirm"
              disabled={confirm.kind === 'save' ? cannotSave : locked}
              onClick={() => apply(confirm)}
            >
              {t(confirm.kind === 'save' ? 'modelPresetReplace' : 'modelPresetDelete')}
            </button>
          </div>
        </Notice>
      )}
      {feedback && (
        <small className="green" role="status">
          {t(feedback.key, { name: feedback.name })}
        </small>
      )}
      {write.error && (
        <Notice tone="red">
          {write.error instanceof ApiError && write.error.status === 409
            ? t('modelPresetConflict')
            : errorText(write.error)}
        </Notice>
      )}
    </section>
  );
}
