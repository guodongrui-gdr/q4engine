import { useEffect, useId, useRef, type ReactNode, type ButtonHTMLAttributes } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronRight,
  Info,
  LoaderCircle,
  ChartNoAxesCombined,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useText } from '../i18n';
import { known, width } from '../format';
import type { NumberValue } from '../types';

type IconButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { label: string; icon: LucideIcon };
export function IconButton({ label, icon: Icon, className = '', ...props }: IconButtonProps) {
  return (
    <button type="button" aria-label={label} title={label} className={'icon-button ' + className} {...props}>
      <Icon size={17} />
    </button>
  );
}

export function TextLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a className="text-link" href={href}>
      {children}
      <ChevronRight size={14} />
    </a>
  );
}

export function Spinner() {
  return <LoaderCircle className="spin" size={16} aria-hidden />;
}

export function Loading() {
  const t = useText();
  return (
    <div className="loading" role="status">
      <Spinner />
      {t('loading')}
    </div>
  );
}

export function Heading({
  title,
  children,
  subtitle,
}: {
  title: string;
  children?: ReactNode;
  subtitle?: ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        <h1>{title}</h1>
        {subtitle && <div className="caption">{subtitle}</div>}
      </div>
      {children && <div className="toolbar">{children}</div>}
    </div>
  );
}

export function Panel({
  title,
  icon: Icon,
  children,
  action,
  className = '',
  sub,
}: {
  title: ReactNode;
  icon?: LucideIcon;
  children: ReactNode;
  action?: ReactNode;
  className?: string;
  sub?: ReactNode;
}) {
  return (
    <section className={'panel ' + className}>
      <header className="panel-head">
        <div>
          <h2>
            {Icon && <Icon size={17} />}
            {title}
          </h2>
          {sub && <div className="caption">{sub}</div>}
        </div>
        {action}
      </header>
      {children}
    </section>
  );
}

export function Badge({
  tone = 'muted',
  dot = false,
  children,
}: {
  tone?: string;
  dot?: boolean;
  children: ReactNode;
}) {
  return (
    <span className={'badge ' + tone}>
      {dot && <i className="dot" />}
      {children}
    </span>
  );
}

export function Notice({
  children,
  tone = 'amber',
  action,
}: {
  children: ReactNode;
  tone?: 'amber' | 'red' | 'blue' | 'green';
  action?: ReactNode;
}) {
  const Icon = tone === 'green' ? CheckCircle2 : tone === 'blue' ? Info : AlertCircle;
  return (
    <div className={'notice ' + tone} role={tone === 'red' ? 'alert' : 'status'}>
      <Icon size={16} />
      <div>{children}</div>
      {action}
    </div>
  );
}

export function Empty({
  icon: Icon = ChartNoAxesCombined,
  title,
  children,
}: {
  icon?: LucideIcon;
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <Icon size={24} strokeWidth={1.6} />
      <span>{title}</span>
      {children}
    </div>
  );
}

export function Dialog({
  title,
  children,
  onClose,
  footer,
  busy = false,
  drawer = false,
  className = '',
}: {
  title: ReactNode;
  children: ReactNode;
  onClose: () => void;
  footer?: ReactNode;
  busy?: boolean;
  drawer?: boolean;
  className?: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  const t = useText();
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className={(drawer ? 'drawer ' : 'modal ') + className}
      aria-labelledby={id}
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div className="dialog-inner">
        <header className="dialog-head">
          <h2 id={id}>{title}</h2>
          <IconButton disabled={busy} icon={X} label={t('close')} onClick={onClose} />
        </header>
        <div className="dialog-body">{children}</div>
        {footer && <footer className="dialog-footer">{footer}</footer>}
      </div>
    </dialog>
  );
}

export function Segments<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: readonly (readonly [T, string])[];
  value: T;
  onChange: (key: T) => void;
}) {
  return (
    <div className="segments" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button type="button" key={key} aria-pressed={key === value} onClick={() => onChange(key)}>
          {text}
        </button>
      ))}
    </div>
  );
}

export function Rows({
  values,
  className = '',
}: {
  values: readonly (readonly [string, ReactNode])[];
  className?: string;
}) {
  return (
    <dl className={'rows ' + className}>
      {values.map(([title, value]) => (
        <div key={title}>
          <dt>{title}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Meter({ value, color = 'var(--accent)' }: { value: NumberValue; color?: string }) {
  return (
    <div className="meter" aria-hidden>
      <span style={{ width: width(value), backgroundColor: color }} />
    </div>
  );
}

export function Label({ color, children }: { color: string; children: ReactNode }) {
  return (
    <span className="legend">
      <i style={{ backgroundColor: color }} />
      {children}
    </span>
  );
}

export function Metric({
  title,
  value,
  unit,
  icon: Icon,
  children,
  series,
  color = 'var(--accent)',
  href,
  hint,
}: {
  title: string;
  value: ReactNode;
  unit?: string;
  icon: LucideIcon;
  children?: ReactNode;
  series?: NumberValue[];
  color?: string;
  href?: string;
  hint?: string;
}) {
  const content = (
    <>
      <div className="metric-head">
        <span>{title}</span>
        <Icon size={17} style={{ color }} />
      </div>
      <div className="metric-value">
        <strong>{value}</strong>
        {unit && <small>{unit}</small>}
      </div>
      {series && <Sparkline values={series} color={color} />}
      {children && <div className="metric-info">{children}</div>}
    </>
  );
  return href ? (
    <a className="metric panel" title={hint} href={href}>
      {content}
    </a>
  ) : (
    <section className="metric panel" title={hint}>
      {content}
    </section>
  );
}

function Sparkline({ values, color }: { values: NumberValue[]; color: string }) {
  const gradient = useId();
  const nums = values.filter(known);
  if (nums.length < 2) return null;
  const max = Math.max(...nums, 1);
  const points = values.map((v, i) =>
    known(v) ? [2 + (i * 116) / (values.length - 1), 30 - (27 * v) / max] : null,
  );
  const runs: string[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!p) continue;
    if (!points[i - 1]) runs.push('M' + p.join(','));
    else runs[runs.length - 1] += ' L' + p.join(',');
  }
  return (
    <svg className="sparkline" aria-hidden viewBox="0 0 120 34" preserveAspectRatio="none">
      <defs>
        <linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity=".26" />
          <stop offset="100%" stopColor={color} stopOpacity=".02" />
        </linearGradient>
      </defs>
      {runs.map((d, i) => (
        <g key={i}>
          <path d={d + ' V34 H' + d.slice(1, d.indexOf(',')) + ' Z'} fill={'url(#' + gradient + ')'} />
          <path
            d={d}
            stroke={color}
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
            fill="none"
            strokeLinejoin="round"
          />
        </g>
      ))}
    </svg>
  );
}
