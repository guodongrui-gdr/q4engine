import { Component, lazy, Suspense, useEffect, useState, type ReactNode, type FormEvent } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ArrowRight,
  Boxes,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  Database,
  Eye,
  EyeOff,
  Languages,
  LayoutDashboard,
  LockKeyhole,
  LogOut,
  Menu,
  MessagesSquare,
  Moon,
  PanelLeft,
  Radio,
  Server,
  SlidersHorizontal,
  Sun,
  UserRound,
  Waypoints,
  X,
  type LucideIcon,
} from 'lucide-react';
import i18n, { compactSidebar, preferredTheme, remember, translate, useText } from './i18n';
import { api, ApiError, endSession, queries } from './api';
import { LiveProvider, useLive } from './live';
import { clock, modelName, serviceState, statusTone } from './format';
import { Badge, IconButton, Loading, Notice, Spinner } from './components/UI';
import type { Page } from './types';

const pages = {
  overview: lazy(() => import('./pages/Overview')),
  monitor: lazy(() => import('./pages/Monitor')),
  requests: lazy(() => import('./pages/Requests')),
  cache: lazy(() => import('./pages/Cache')),
  models: lazy(() => import('./pages/Models')),
  chat: lazy(() => import('./pages/Playground')),
  config: lazy(() => import('./pages/Config')),
};
const icons: Record<Page, LucideIcon> = {
  overview: LayoutDashboard,
  monitor: Activity,
  requests: Waypoints,
  cache: Database,
  models: Boxes,
  config: SlidersHorizontal,
  chat: MessagesSquare,
};
const groups = [
  ['workspace', ['overview', 'models', 'chat']],
  ['monitoring', ['monitor', 'requests', 'cache']],
  ['management', ['config']],
] as const;

function Brand() {
  return (
    <a className="brand" href="#/overview" aria-label="Q4Engine Console">
      <img width={32} height={32} src="/q4.svg" alt="" />
      <span>
        Q4Engine <small>CONSOLE</small>
      </span>
    </a>
  );
}

type Theme = 'dark' | 'light';

function Preferences({ theme, setTheme }: { theme: Theme; setTheme: (theme: Theme) => void }) {
  const t = useText();
  const lang = i18n.language === 'zh' ? 'en' : 'zh';
  function switchLanguage() {
    remember('language', lang);
    void i18n.changeLanguage(lang);
  }
  return (
    <div className="prefs">
      <button
        type="button"
        className="language"
        onClick={switchLanguage}
        aria-label={lang === 'en' ? 'EN · Switch to English' : '中 · 切换到中文'}
        title={lang === 'en' ? 'English' : '中文'}
      >
        <Languages size={16} />
        <span>{lang === 'en' ? 'EN' : '中'}</span>
      </button>
      <IconButton
        icon={theme === 'dark' ? Sun : Moon}
        label={theme === 'dark' ? t('lightTheme') : t('darkTheme')}
        onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
      />
    </div>
  );
}

function Login({ children }: { children: ReactNode }) {
  const t = useText();
  const [visible, setVisible] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const input = event.currentTarget.elements.namedItem('password') as HTMLInputElement;
    const password = input.value;
    setBusy(true);
    setError('');
    try {
      const result = await api<{ authenticated: boolean }>('login', { password });
      input.value = '';
      if (result.authenticated) queries.setQueryData(['session'], result);
      else setError(t('passwordError'));
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 429
          ? t('passwordLimit')
          : err instanceof ApiError && err.status === 401
            ? t('passwordError')
            : t('networkError'),
      );
      input.select();
    } finally {
      setBusy(false);
    }
  }
  return (
    <main className="login">
      <header>
        <Brand />
        {children}
      </header>
      <section className="login-panel">
        <div className="login-mark">
          <img src="/q4.svg" width={50} height={50} alt="" />
        </div>
        <h1>{t('signIn')}</h1>
        <p>{t('loginHint')}</p>
        <form onSubmit={submit}>
          {location.protocol === 'http:' && !window.isSecureContext && <Notice>{t('httpWarning')}</Notice>}
          <label htmlFor="password">{t('password')}</label>
          <div className="password-field">
            <LockKeyhole size={16} />
            <input
              id="password"
              name="password"
              type={visible ? 'text' : 'password'}
              autoFocus
              required
              autoComplete="current-password"
              placeholder={t('passwordPlaceholder')}
              aria-invalid={!!error}
            />
            <IconButton
              icon={visible ? EyeOff : Eye}
              label={visible ? t('hidePassword') : t('showPassword')}
              onClick={() => setVisible(!visible)}
            />
          </div>
          {error && <Notice tone="red">{error}</Notice>}
          <button className="button primary" disabled={busy}>
            {t('signIn')}
            {busy ? <Spinner /> : <ArrowRight size={16} />}
          </button>
        </form>
        <div className="login-note">{t('passwordHint')}</div>
      </section>
    </main>
  );
}

function Alerts({ page }: { page: Page }) {
  const { snapshot: s, connected } = useLive();
  const t = useText();
  const alerts = [...new Set(s.alerts)].filter((code) => {
    if (code === 'tracking_unavailable') return page === 'requests';
    if (code === 'admin_key') return page === 'requests' || page === 'cache';
    if (code === 'stale') return !s.alerts.includes('offline') && !s.alerts.includes('api_key');
    return true;
  });
  if (!connected) return <Notice tone="red">{t('retryNetwork')}</Notice>;
  if (s.alerts.includes('ownership_unverified'))
    return <Notice tone="red">{t('alert_ownership_unverified')}</Notice>;
  if (s.phase === 'failed')
    return (
      <Notice tone="red">
        {t(s.process.state === 'failed' ? 'alert_process_error' : 'requiresRestart')}
      </Notice>
    );
  if (s.phase !== 'idle')
    return (
      <Notice tone="blue">
        {t(s.phase)} · {t('maintenance')}
      </Notice>
    );
  if (!alerts.length) return null;
  const label = (code: string) => translate('alert_' + code);
  return (
    <Notice tone={s.online ? 'amber' : 'red'}>
      {alerts.length === 1 ? (
        label(alerts[0])
      ) : (
        <details className="alert-list">
          <summary>
            {label(alerts[0])}
            <span>
              +{alerts.length - 1}
              <ChevronDown size={14} />
            </span>
          </summary>
          {alerts.slice(1).map((code) => (
            <p key={code}>{label(code)}</p>
          ))}
        </details>
      )}
    </Notice>
  );
}

function Header({ children, toggleMenu }: { children: ReactNode; toggleMenu: () => void }) {
  const { snapshot: s, connected } = useLive();
  const t = useText();
  return (
    <header className="topbar">
      <IconButton icon={Menu} label={t('menu')} className="mobile-only" onClick={toggleMenu} />
      <a
        className="engine-link"
        href="#/models"
        title={s.engine_url ? t('serverEndpoint') + ' · ' + s.engine_url : t('instance')}
      >
        <Server size={16} />
        <span>
          {s.alerts.includes('ownership_unverified')
            ? t('readOnly')
            : modelName(s.process.state === 'stopped' ? null : s.model_id)}
        </span>
        <ChevronDown size={14} />
      </a>
      <Badge dot tone={connected ? statusTone(s) : 'red'}>
        {connected ? t(serviceState(s)) : t('disconnected')}
      </Badge>
      {(s.dry_run || s.process.dry_run) && s.process.state !== 'stopped' && (
        <Badge tone="amber">{t('simulated')}</Badge>
      )}
      <div className="topbar-spacer" />
      <span className="last-update" title={t('lastUpdate')}>
        <Radio size={15} />
        <span>{clock(s.last_ok_ms)}</span>
      </span>
      {children}
    </header>
  );
}

function Shell({ children }: { children: ReactNode }) {
  const t = useText();
  const [hash, setHash] = useState(location.hash);
  const [mobile, setMobile] = useState(false);
  const [compact, setCompact] = useState(compactSidebar);
  const [logoutError, setLogoutError] = useState(false);
  const key = hash.split('?')[0].replace(/^#\/?/, '');
  const page: Page = Object.hasOwn(pages, key) ? (key as Page) : 'overview';
  const PageContent = pages[page];
  useEffect(() => {
    const change = () => {
      setHash(location.hash);
      setMobile(false);
      window.scrollTo(0, 0);
    };
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMobile(false);
    };
    window.addEventListener('hashchange', change);
    window.addEventListener('keydown', keyboard);
    return () => {
      window.removeEventListener('hashchange', change);
      window.removeEventListener('keydown', keyboard);
    };
  }, []);
  useEffect(() => {
    document.title = t(page) + ' · Q4Engine Console';
  }, [page, t]);
  async function logout() {
    try {
      await api('logout', {});
      endSession();
    } catch {
      setLogoutError(true);
    }
  }
  return (
    <div className={'shell' + (mobile ? ' mobile-open' : '') + (compact ? ' compact' : '')}>
      <aside className="sidebar">
        <div className="side-header">
          <Brand />
          <IconButton icon={X} className="mobile-only" label={t('close')} onClick={() => setMobile(false)} />
        </div>
        <nav aria-label={t('navigation')}>
          {groups.map(([title, items]) => (
            <div className="nav-section" key={title}>
              <h2>{t(title)}</h2>
              {items.map((item) => {
                const Icon = icons[item];
                return (
                  <a
                    key={item}
                    href={'#/' + item}
                    title={t(item)}
                    aria-label={t(item)}
                    aria-current={item === page ? 'page' : undefined}
                    onClick={() => setMobile(false)}
                  >
                    <Icon size={18} />
                    <span>{t(item)}</span>
                  </a>
                );
              })}
            </div>
          ))}
        </nav>
        <div className="side-footer">
          <button
            type="button"
            className="collapse"
            onClick={() => {
              remember('compact', compact ? '0' : '1');
              setCompact(!compact);
            }}
            aria-label={compact ? t('showSidebar') : t('hideSidebar')}
            title={compact ? t('showSidebar') : t('hideSidebar')}
          >
            <PanelLeft size={16} />
            <span>{compact ? t('showSidebar') : t('hideSidebar')}</span>
            {compact ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
          </button>
          <div className="account">
            <span className="avatar">
              <UserRound size={16} />
            </span>
            <span>{t('consoleAdmin')}</span>
            <IconButton icon={LogOut} label={t('logout')} onClick={logout} />
          </div>
        </div>
      </aside>
      {mobile && (
        <button
          type="button"
          tabIndex={-1}
          className="scrim"
          aria-label={t('close')}
          onClick={() => setMobile(false)}
        />
      )}
      <div className="workspace" inert={mobile || undefined}>
        <Header toggleMenu={() => setMobile(true)}>{children}</Header>
        <main className={'content page-' + page}>
          {logoutError && <Notice tone="red">{t('networkError')}</Notice>}
          <Alerts page={page} />
          <Boundary key={hash}>
            <Suspense fallback={<Loading />}>
              <PageContent />
            </Suspense>
          </Boundary>
        </main>
      </div>
    </div>
  );
}

function ReloadError({ network = false }: { network?: boolean }) {
  const t = useText();
  return (
    <div className="loading">
      <Notice tone="red">{t(network ? 'networkError' : 'unexpected')}</Notice>
      <button className="button" onClick={() => location.reload()}>
        {t('retry')}
      </button>
    </div>
  );
}

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? <ReloadError /> : this.props.children;
  }
}

export default function App() {
  const t = useText();
  const [theme, setTheme] = useState<Theme>(preferredTheme);
  const { data, isPending, isError } = useQuery({
    queryKey: ['session'],
    queryFn: ({ signal }) => api<{ authenticated: boolean }>('session', undefined, signal),
    staleTime: Infinity,
  });
  useEffect(() => {
    document.documentElement.lang = i18n.language === 'zh' ? 'zh-CN' : 'en';
  }, [t]);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    remember('theme', theme);
  }, [theme]);
  if (isPending) return <Loading />;
  if (isError) return <ReloadError network />;
  const prefs = <Preferences theme={theme} setTheme={setTheme} />;
  return (
    <Boundary>
      {!data.authenticated ? (
        <Login>{prefs}</Login>
      ) : (
        <LiveProvider fallback={(error) => (error ? <ReloadError network /> : <Loading />)}>
          <Shell>{prefs}</Shell>
        </LiveProvider>
      )}
    </Boundary>
  );
}
