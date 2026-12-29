import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Check, Copy } from 'lucide-react';
import { useText } from '../i18n';
import { Dialog } from './UI';

function copySelection() {
  try {
    return document.execCommand?.('copy') ?? false;
  } catch {
    return false;
  }
}

function copyMessageSelection(text: string) {
  const focused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const input =
    focused instanceof HTMLInputElement || focused instanceof HTMLTextAreaElement ? focused : null;
  const start = input?.selectionStart;
  const end = input?.selectionEnd;
  const direction = input?.selectionDirection;
  const selection = window.getSelection();
  const ranges = selection
    ? Array.from({ length: selection.rangeCount }, (_, i) => selection.getRangeAt(i).cloneRange())
    : [];
  const offsets: [Element, number, number][] = [];
  for (let node = focused; node; node = node.parentElement) {
    if (node.scrollHeight > node.clientHeight || node.scrollWidth > node.clientWidth) {
      offsets.push([node, node.scrollLeft, node.scrollTop]);
    }
  }
  const buffer = document.createElement('textarea');
  buffer.readOnly = true;
  buffer.spellcheck = false;
  buffer.autocomplete = 'off';
  buffer.tabIndex = -1;
  buffer.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0;pointer-events:none';
  buffer.value = text;
  // Preserve line endings from the source string even if the textarea normalizes them.
  buffer.addEventListener('copy', (e) => {
    if (!e.clipboardData) return;
    e.clipboardData.setData('text/plain', text);
    e.preventDefault();
  });
  (focused?.closest('dialog[open]') ?? document.body).append(buffer);
  try {
    buffer.focus({ preventScroll: true });
    buffer.select();
    return copySelection();
  } finally {
    buffer.remove();
    focused?.focus({ preventScroll: true });
    if (selection) {
      selection.removeAllRanges();
      for (const range of ranges) selection.addRange(range);
    }
    if (input && start != null && end != null) input.setSelectionRange(start, end, direction ?? undefined);
    for (const [node, left, top] of offsets) {
      if (node.scrollLeft !== left || node.scrollTop !== top)
        node.scrollTo({ left, top, behavior: 'instant' });
    }
  }
}

async function copyText(text: string, block?: HTMLPreElement) {
  try {
    if (window.isSecureContext && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Clipboard permission can be denied even on a secure connection.
  }
  if (!block) {
    try {
      return copyMessageSelection(text);
    } catch {
      return false;
    }
  }
  // Leave rendered code selected for manual copy when the command fails.
  const selection = window.getSelection();
  if (!selection) return false;
  selection.selectAllChildren(block);
  if (!copySelection()) return false;
  selection.removeAllRanges();
  return true;
}

function useCopyFeedback() {
  const [state, setState] = useState<'copy' | 'copied' | 'copyError'>('copy');

  useEffect(() => {
    if (state === 'copy') return;
    const timeout = setTimeout(() => setState('copy'), 3000);
    return () => clearTimeout(timeout);
  }, [state]);

  return [state, setState] as const;
}

export function MessageCopy({ text, label }: { text: string; label: string }) {
  const t = useText();
  const [state, setState] = useCopyFeedback();
  const [manual, setManual] = useState<string | null>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const copied = state === 'copied';

  useEffect(() => {
    if (manual) {
      field.current?.focus({ preventScroll: true });
      field.current?.select();
    }
  }, [manual]);

  async function copy() {
    const success = await copyText(text);
    setState(success ? 'copied' : 'copy');
    // Freeze the clicked text even if more chunks arrive during manual copy.
    setManual(success ? null : text);
  }

  return (
    <>
      <button
        ref={button}
        type="button"
        className="chat-action chat-copy"
        disabled={!text}
        aria-label={label}
        title={label}
        onClick={copy}
      >
        {copied ? <Check size={16} aria-hidden /> : <Copy size={16} aria-hidden />}
      </button>
      <span role="status" aria-live="polite" className="sr-only">
        {copied ? t('copied') : ''}
      </span>
      {manual && (
        <Dialog
          title={t('copyError')}
          className="message-copy-dialog"
          onClose={() => {
            setManual(null);
            requestAnimationFrame(() => button.current?.focus({ preventScroll: true }));
          }}
        >
          <textarea
            ref={field}
            readOnly
            rows={10}
            value={manual}
            aria-label={label}
            spellCheck={false}
            autoComplete="off"
          />
        </Dialog>
      )}
    </>
  );
}

export function CodeCopy({
  title,
  children,
  className = 'spread',
}: {
  title: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const t = useText();
  const block = useRef<HTMLPreElement>(null);
  const [state, setState] = useCopyFeedback();

  async function copy() {
    if (block.current)
      setState((await copyText(block.current.textContent ?? '', block.current)) ? 'copied' : 'copyError');
  }
  return (
    <>
      <div className={className}>
        {title}
        <button type="button" className="chat-action" onClick={copy} aria-label={t(state)} title={t(state)}>
          {state === 'copied' ? <Check size={16} aria-hidden /> : <Copy size={16} aria-hidden />}
        </button>
        <span className="sr-only" role="status">
          {state !== 'copy' && t(state)}
        </span>
      </div>
      <pre ref={block}>{children}</pre>
    </>
  );
}
