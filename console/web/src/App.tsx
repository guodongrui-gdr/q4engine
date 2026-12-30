import {
  Component,
  createContext,
  lazy,
  Suspense,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type FormEvent,
} from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ArrowRight,
  Boxes,
  ChartNoAxesCombined,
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
  Maximize,
  Menu,
  Minimize,
  MessagesSquare,
  Moon,
  PanelLeft,
  Radio,
  Rows2,
  Rows3,
  Server,
  SlidersHorizontal,
  Sun,
  UserRound,
  Waypoints,
  X,
  type LucideIcon,
} from 'lucide-react';
import i18n, { compactSidebar, denseLayout, preferredTheme, remember, translate, useText } from './i18n';
import { api, ApiError, endSession, queries } from './api';
import { ChatProvider } from './chatStore';
import { LiveProvider, useEngineState, useLive } from './live';
import { clock, duration, gib, known, metric, modelName, serviceState, statusTone } from './format';
import { Badge, Dialog, IconButton, Loading, Notice, Spinner, TextLink } from './components/UI';
import type { Page, Session } from './types';

const UnsavedGuardContext = createContext<((dirty: boolean) => void) | null>(null);

export function useUnsavedGuard(dirty: boolean) {
  const register = useContext(UnsavedGuardContext);
  useEffect(() => {
    if (!register) return;
    register(dirty);
    return () => register(false);
  }, [register, dirty]);
}

const pages = {
  overview: lazy(() => import('./pages/Overview')),
  monitor: lazy(() => import('./pages/Monitor')),
  benchmark: lazy(() => import('./pages/Benchmark')),
  requests: lazy(() => import('./pages/Requests')),
  cache: lazy(() => import('./pages/Cache')),
  models: lazy(() => import('./pages/Models')),
  chat: lazy(() => import('./pages/Playground')),
  config: lazy(() => import('./pages/Config')),
};
const icons: Record<Page, LucideIcon> = {
  overview: LayoutDashboard,
  monitor: Activity,
  benchmark: ChartNoAxesCombined,
  requests: Waypoints,
  cache: Database,
  models: Boxes,
  config: SlidersHorizontal,
  chat: MessagesSquare,
};
const groups = [
  ['workspace', ['overview', 'models', 'chat', 'benchmark']],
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

function Login({ expired, children }: { expired: boolean; children: ReactNode }) {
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
      const result = await api<Session>('login', { password });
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
          {expired && !error && <Notice tone="amber">{t('sessionExpired')}</Notice>}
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
  const s = useEngineState();
  const t = useText();
  const alerts = [...new Set(s.alerts)].filter((code) => {
    if (code === 'tracking_unavailable') return page === 'requests';
    if (code === 'admin_key') return page === 'requests' || page === 'cache';
    if (code === 'stale') return !s.alerts.includes('offline') && !s.alerts.includes('api_key');
    return true;
  });
  if (!s.connected) return <Notice tone="red">{t('retryNetwork')}</Notice>;
  if (s.alerts.includes('ownership_unverified'))
    return <Notice tone="red">{t('alert_ownership_unverified')}</Notice>;
  if (s.phase === 'failed')
    return (
      <Notice tone="red">
        {t(s.process.state === 'failed' ? 'alert_process_error' : 'requiresRestart')}
      </Notice>
    );
  if (s.phase === 'benchmarking')
    return (
      <Notice
        tone="amber"
        action={page !== 'benchmark' ? <TextLink href="#/benchmark">{t('benchmark')}</TextLink> : undefined}
      >
        {t('benchmarking')} · {t('benchmarkingNotice')}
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
  const uptime = metric(s, 'uptime_seconds');
  const fresh = connected && s.online && s.api && s.phase === 'idle' && !s.alerts.includes('stale');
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
      {fresh && (
        <div className="engine-stats" aria-label={t('currentEngine')} role="group">
          {known(uptime) && (
            <span>
              {t('uptime')} <b>{duration(Math.floor(uptime) * 1000)}</b>
            </span>
          )}
          {known(s.revision) && (
            <a href="#/config">
              {t('revision')} <b>r{s.revision}</b>
            </a>
          )}
          {known(s.gpu?.used_bytes) && (
            <span>
              {t('memory')} <b>{gib(s.gpu.used_bytes)} GiB</b>
            </span>
          )}
        </div>
      )}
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
  const [dense, setDense] = useState(denseLayout);
  const [fullscreen, setFullscreen] = useState(false);
  const [logoutError, setLogoutError] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [pendingHash, setPendingHash] = useState<string | null>(null);
  const dirtyRef = useRef(false);
  const hashRef = useRef(hash);
  const allowHashRef = useRef<string | null>(null);
  hashRef.current = hash;
  const registerDirty = useCallback((next: boolean) => {
    dirtyRef.current = next;
    setDirty(next);
  }, []);
  const key = hash.split('?')[0].replace(/^#\/?/, '');
  const page: Page = Object.hasOwn(pages, key) ? (key as Page) : 'overview';
  const PageContent = pages[page];
  const monitoring = ['overview', 'monitor', 'cache', 'requests'].includes(page);
  function toggleScreen() {
    if (fullscreen) {
      setFullscreen(false);
      return;
    }
    setMobile(false);
    setFullscreen(true);
    // The navigation can also be hidden in browsers that deny the Fullscreen API.
    void document.documentElement.requestFullscreen?.().catch(() => {});
  }
  useEffect(() => {
    if (!monitoring) setFullscreen(false);
  }, [monitoring]);
  useEffect(() => {
    if (!fullscreen) return;
    const exit = () => {
      if (!document.fullscreenElement) setFullscreen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('dialog[open]')) setFullscreen(false);
    };
    document.addEventListener('fullscreenchange', exit);
    window.addEventListener('keydown', escape);
    return () => {
      document.removeEventListener('fullscreenchange', exit);
      window.removeEventListener('keydown', escape);
      if (document.fullscreenElement === document.documentElement)
        void document.exitFullscreen().catch(() => {});
    };
  }, [fullscreen]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = '';
    };
    const interceptLink = (event: MouseEvent) => {
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      )
        return;
      const link = (event.target as Element | null)?.closest<HTMLAnchorElement>('a[href^="#"]');
      if (!link) return;
      const next = link.getAttribute('href');
      if (!next || next === location.hash) return;
      event.preventDefault();
      setMobile(false);
      setPendingHash(next);
    };
    window.addEventListener('beforeunload', warn);
    document.addEventListener('click', interceptLink, true);
    return () => {
      window.removeEventListener('beforeunload', warn);
      document.removeEventListener('click', interceptLink, true);
    };
  }, [dirty]);
  useEffect(() => {
    const change = () => {
      const next = location.hash;
      if (allowHashRef.current !== null && allowHashRef.current === next) {
        allowHashRef.current = null;
      } else if (dirtyRef.current && next !== hashRef.current) {
        history.replaceState(null, '', hashRef.current || '#/config');
        setPendingHash(next);
        return;
      }
      setHash(next);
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
  function confirmLeave() {
    if (pendingHash === null) return;
    const next = pendingHash;
    setPendingHash(null);
    dirtyRef.current = false;
    setDirty(false);
    allowHashRef.current = next;
    location.hash = next;
    setHash(next);
    setMobile(false);
    window.scrollTo(0, 0);
  }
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
    <div
      className={[
        'shell',
        mobile && 'mobile-open',
        compact && 'compact',
        dense && 'dense',
        fullscreen && 'fullscreen',
      ]
        .filter(Boolean)
        .join(' ')}
    >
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
        <Header toggleMenu={() => setMobile(true)}>
          <div className="display-tools">
            <IconButton
              icon={dense ? Rows2 : Rows3}
              label={t(dense ? 'normalLayout' : 'denseLayout')}
              aria-pressed={dense}
              className="toggle-density"
              onClick={() => {
                remember('dense', dense ? '0' : '1');
                setDense(!dense);
              }}
            />
            {monitoring && (
              <IconButton
                icon={fullscreen ? Minimize : Maximize}
                label={t(fullscreen ? 'leaveMonitor' : 'enterMonitor')}
                className="toggle-fullscreen"
                aria-pressed={fullscreen}
                onClick={toggleScreen}
              />
            )}
          </div>
          {children}
        </Header>
        <main className={'content page-' + page}>
          {logoutError && <Notice tone="red">{t('networkError')}</Notice>}
          <Alerts page={page} />
          <UnsavedGuardContext.Provider value={registerDirty}>
            <Boundary key={hash}>
              <Suspense fallback={<Loading />}>
                <PageContent />
              </Suspense>
            </Boundary>
          </UnsavedGuardContext.Provider>
        </main>
        {pendingHash !== null && (
          <Dialog
            title={t('unsavedNavTitle')}
            onClose={() => setPendingHash(null)}
            footer={
              <>
                <button className="button" onClick={() => setPendingHash(null)}>
                  {t('stayOnPage')}
                </button>
                <button className="button danger" onClick={confirmLeave}>
                  {t('leaveAndDiscard')}
                </button>
              </>
            }
          >
            <p>{t('unsavedNavHint')}</p>
          </Dialog>
        )}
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
    queryFn: ({ signal }) => api<Session>('session', undefined, signal),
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
        <Login expired={!!data.expired}>{prefs}</Login>
      ) : (
        <LiveProvider fallback={(error) => (error ? <ReloadError network /> : <Loading />)}>
          <ChatProvider>
            <Shell>{prefs}</Shell>
          </ChatProvider>
        </LiveProvider>
      )}
    </Boundary>
  );
}
