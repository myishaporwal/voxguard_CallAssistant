import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import type { Dispatch, FormEvent, ReactNode, SetStateAction } from 'react';
import {
  Activity, ArrowDown, ArrowLeft, ArrowRight, ArrowUp, ArrowUpRight,
  AudioLines, Bell, CalendarDays, Check, ChevronDown, ChevronLeft, ChevronRight,
  ChevronsLeft, ChevronsRight, CircleHelp, Clock3, Database, Download, FileCheck2,
  Headphones, LayoutDashboard, ListFilter, LockKeyhole, LogOut, MessageCircleQuestion,
  RefreshCw, Search, Settings2, ShieldAlert, ShieldCheck, SlidersHorizontal, Sparkles, Users, X,
} from 'lucide-react';
import {
  Link, NavLink, Outlet, Route, Routes, useLocation, useNavigate, useParams, useSearchParams,
} from 'react-router-dom';
import {
  ApiError,
  type CallAuditListItem,
  type CallAuditResult,
  type Decision,
  type HealthResponse,
  type MetricsResponse,
  type PolicyVersionItem,
  type ViolationListItem,
  fetchCallAuditDetail,
  fetchCallAudits,
  fetchHealth,
  fetchMetrics,
  fetchPolicies,
  fetchViolations,
  formatShortTime,
  formatUtcDateTime,
} from './services/voxguardService';

const ToastContext = createContext<(message: string) => void>(() => undefined);
const useToast = () => useContext(ToastContext);

type ReviewPeriod = '24h' | '7d' | '30d';
type WorkspaceSettings = { period: ReviewPeriod; riskAlerts: boolean; highlightEvidence: boolean };
const SETTINGS_KEY = 'voxguard-workspace-settings';
const DEFAULT_SETTINGS: WorkspaceSettings = { period: '7d', riskAlerts: true, highlightEvidence: true };

function readWorkspaceSettings(): WorkspaceSettings {
  try {
    const stored = JSON.parse(window.localStorage.getItem(SETTINGS_KEY) ?? '{}') as Partial<WorkspaceSettings>;
    const period = stored.period === '24h' || stored.period === '30d' || stored.period === '7d' ? stored.period : DEFAULT_SETTINGS.period;
    return {
      period,
      riskAlerts: typeof stored.riskAlerts === 'boolean' ? stored.riskAlerts : DEFAULT_SETTINGS.riskAlerts,
      highlightEvidence: typeof stored.highlightEvidence === 'boolean' ? stored.highlightEvidence : DEFAULT_SETTINGS.highlightEvidence,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

function hasStoredSettings() {
  try { return window.localStorage.getItem(SETTINGS_KEY) !== null; }
  catch { return false; }
}

type SettingsContextValue = {
  settings: WorkspaceSettings;
  saved: boolean;
  hasSavedSettings: boolean;
  setSettings: Dispatch<SetStateAction<WorkspaceSettings>>;
  saveSettings: () => boolean;
};
const SettingsContext = createContext<SettingsContextValue | null>(null);
function useWorkspaceSettings() {
  const value = useContext(SettingsContext);
  if (!value) throw new Error('Workspace settings must be used inside the VoxGuard application shell.');
  return value;
}

const ADMIN_NAME = 'Myisha Porwal';
const ADMIN_ROLE = 'Administrator';
const ORGANIZATION = 'VoxGuard';
const PAGE_SIZE = 8;

const mainNav = [
  { label: 'Overview', to: '/', icon: LayoutDashboard, end: true },
  { label: 'Call audits', to: '/audits', icon: Headphones },
  { label: 'Violation explorer', to: '/violations', icon: ShieldAlert },
  { label: 'Policies & metrics', to: '/policies', icon: FileCheck2 },
];
const adminNav = [
  { label: 'System configuration', to: '/admin/configuration', icon: Settings2 },
  { label: 'Teams & access', to: '/admin/access', icon: Users },
];

function StatusBadge({ decision }: { decision: Decision }) {
  return <span className={`status-badge status-${decision.toLowerCase()}`}><span className="status-dot" />{decision}</span>;
}

function SeverityBadge({ severity }: { severity: string }) {
  return <span className={`severity-badge severity-${severity.toLowerCase()}`}>{severity}</span>;
}

function LogoMark() {
  return <span className="logo-mark" aria-hidden="true"><svg viewBox="0 0 32 32" fill="none"><path d="M16 3.5 27 8v8.7c0 6.4-4.3 10.3-11 12.1C9.3 27 5 23.1 5 16.7V8l11-4.5Z" stroke="currentColor" strokeWidth="1.6"/><path d="M9.5 16h3l2-4 3.1 8 2.2-4h2.7" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/></svg></span>;
}

function formatDateTime(date: Date) {
  return new Intl.DateTimeFormat(undefined, { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' }).format(date);
}

function LoadingState({ label = 'Loading live audit data from PostgreSQL…' }: { label?: string }) {
  return (
    <div className="empty-state" role="status" aria-live="polite">
      <RefreshCw size={17} />
      <b>Loading…</b>
      <span>{label}</span>
    </div>
  );
}

function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="demo-ribbon" role="alert">
      <span className="demo-dot" />
      <b>BACKEND UNAVAILABLE</b>
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="button button-secondary" onClick={onRetry} style={{ marginLeft: 'auto' }}>
          <RefreshCw size={13} />Retry
        </button>
      )}
    </div>
  );
}

function AppShell() {
  const location = useLocation();
  const navigate = useNavigate();
  const [settings, setSettings] = useState(readWorkspaceSettings);
  const [settingsSaved, setSettingsSaved] = useState(hasStoredSettings);
  const [hasSavedSettings, setHasSavedSettings] = useState(hasStoredSettings);
  const saveSettings = useCallback(() => {
    try {
      window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
      setSettingsSaved(true);
      setHasSavedSettings(true);
      return true;
    } catch {
      return false;
    }
  }, [settings]);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<CallAuditListItem[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    Promise.allSettled([
      fetchHealth(controller.signal),
      fetchMetrics(controller.signal),
      fetchCallAudits({ limit: 4, offset: 0 }, controller.signal),
    ]).then(([hRes, mRes, aRes]) => {
      if (hRes.status === 'fulfilled') {
        setHealth(hRes.value);
        setApiOnline(hRes.value.status === 'ok' && hRes.value.database === 'connected');
      } else {
        setHealth(null);
        setApiOnline(false);
      }
      if (mRes.status === 'fulfilled') setMetrics(mRes.value);
      if (aRes.status === 'fulfilled') {
        setRecentAlerts(aRes.value.items.filter((item) => item.final_decision !== 'PASS'));
      }
    });
    return () => controller.abort();
  }, [location.pathname]);

  const searchRef = useRef<HTMLInputElement>(null);
  const [globalQuery, setGlobalQuery] = useState('');
  const [now, setNow] = useState(() => new Date());
  const [profileOpen, setProfileOpen] = useState(false);
  const [profileDetailsOpen, setProfileDetailsOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [dismissedNotifs, setDismissedNotifs] = useState(false);

  const notifications = useMemo(() => {
    if (dismissedNotifs) return [];
    const items = recentAlerts.slice(0, 3).map((item) => ({
      id: `${item.call_id}-${item.final_decision}`,
      title: `${item.final_decision} · ${item.call_id}`,
      detail: `${item.findings_count} finding(s) under ${item.policy_version}`,
      callId: item.call_id,
    }));
    if (apiOnline === false) {
      items.push({
        id: 'api-offline',
        title: 'Backend or PostgreSQL unavailable',
        detail: health?.detail ?? 'Check FastAPI and PostgreSQL service status.',
        callId: '',
      });
    }
    return items;
  }, [recentAlerts, apiOnline, health, dismissedNotifs]);

  const visibleNotifications = settings.riskAlerts
    ? notifications
    : notifications.filter((n) => n.id === 'api-offline');

  const [toast, setToast] = useState('');
  const showToast = useCallback((message: string) => setToast(message), []);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(''), 3600);
    return () => window.clearTimeout(timer);
  }, [toast]);
  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        searchRef.current?.focus();
      }
      if (event.key === 'Escape') {
        setProfileOpen(false);
        setProfileDetailsOpen(false);
        setHelpOpen(false);
        setNotificationsOpen(false);
      }
    };
    window.addEventListener('keydown', handleShortcut);
    return () => window.removeEventListener('keydown', handleShortcut);
  }, []);

  const headerTitle = location.pathname === '/' ? 'Overview'
    : location.pathname.startsWith('/calls/') ? 'Call detail'
      : location.pathname === '/audits' ? 'Call audits'
        : location.pathname === '/violations' ? 'Violation explorer'
          : location.pathname === '/policies' ? 'Policies & system metrics'
            : location.pathname === '/admin/configuration' ? 'System configuration'
              : location.pathname === '/admin/access' ? 'Teams & access' : 'VoxGuard';

  const submitSearch = (event: FormEvent) => {
    event.preventDefault();
    setProfileOpen(false);
    setNotificationsOpen(false);
    setHelpOpen(false);
    navigate(`/audits${globalQuery.trim() ? `?q=${encodeURIComponent(globalQuery.trim())}` : ''}`);
  };
  const closeOverlays = () => {
    setProfileOpen(false);
    setProfileDetailsOpen(false);
    setHelpOpen(false);
    setNotificationsOpen(false);
  };
  const openProfileAction = (action: 'profile' | 'settings' | 'help') => {
    setProfileOpen(false);
    if (action === 'profile') setProfileDetailsOpen(true);
    if (action === 'settings') navigate('/admin/configuration');
    if (action === 'help') setHelpOpen(true);
  };

  const violationNavCount = metrics ? metrics.total_violations + metrics.total_escalation_signals : 0;

  return <SettingsContext.Provider value={{ settings, saved: settingsSaved, hasSavedSettings, setSettings: (next) => { setSettings(next); setSettingsSaved(false); }, saveSettings }}><ToastContext.Provider value={showToast}>
    <div className="app-shell">
      <aside className="sidebar">
        <Link to="/" className="brand-lockup" aria-label="VoxGuard home"><LogoMark /><span className="brand-name">Vox<span>Guard</span></span><span className="brand-edition">OPS</span></Link>
        <div className="workspace-switcher" aria-label="Current workspace"><span className="workspace-icon">V</span><span className="workspace-copy"><b>{ORGANIZATION}</b><small>{apiOnline ? 'PostgreSQL connected' : apiOnline === false ? 'API unavailable' : 'Connecting…'}</small></span></div>
        <div className="nav-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          {mainNav.map(({ label, to, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`} onClick={closeOverlays}>
              <Icon size={17} strokeWidth={1.75} />
              <span>{label}</span>
              {label === 'Violation explorer' && metrics !== null && <span className="nav-count">{violationNavCount}</span>}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-divider" />
        <div className="nav-label">ADMINISTRATION</div>
        <nav className="primary-nav" aria-label="Administration navigation">
          {adminNav.map(({ label, to, icon: Icon }) => <NavLink key={to} to={to} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`} onClick={closeOverlays}><Icon size={17} strokeWidth={1.75} /><span>{label}</span></NavLink>)}
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-footnote demo-footnote">
          <span className="demo-dot" style={{ background: apiOnline ? '#65a30d' : undefined }} />
          <span>
            <b>{apiOnline ? 'LIVE BACKEND' : apiOnline === false ? 'API OFFLINE' : 'CHECKING API'}</b>
            <small>{apiOnline ? 'FastAPI + PostgreSQL 16' : 'No silent fallback'}</small>
          </span>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <div className="breadcrumb"><span>{ORGANIZATION}</span><ChevronRight size={14} /><b>{headerTitle}</b></div>
          <div className="topbar-actions">
            <form className="global-search" onSubmit={submitSearch}><Search size={15} /><input ref={searchRef} aria-label="Search calls and policies" placeholder="Search calls, policies…" value={globalQuery} onChange={(event) => setGlobalQuery(event.target.value)} /><kbd>⌘ K</kbd></form>
            <span className="demo-chip"><i style={{ background: apiOnline ? '#65a30d' : undefined }} />{apiOnline ? 'POSTGRES LIVE' : apiOnline === false ? 'OFFLINE' : 'CONNECTING'}</span>
            <span className="topbar-date" title="Local system time"><CalendarDays size={14} />{formatDateTime(now)}</span>
            <div className="header-popover-anchor">
              <button className="icon-button" aria-label="Notifications" aria-expanded={notificationsOpen} onClick={() => { setNotificationsOpen((open) => !open); setHelpOpen(false); setProfileOpen(false); setProfileDetailsOpen(false); }}><Bell size={17} />{visibleNotifications.length > 0 && <i className="notification-count">{visibleNotifications.length}</i>}</button>
              {notificationsOpen && <section className="header-popover notification-popover" aria-label="Notifications panel"><div className="popover-heading"><div><span className="section-kicker">INBOX</span><h3>Notifications</h3></div><button className="popover-close" aria-label="Close notifications" onClick={() => setNotificationsOpen(false)}><X size={15} /></button></div>{visibleNotifications.length ? <><div className="notification-list">{visibleNotifications.map((notification) => <button className="notification-item" key={notification.id} onClick={() => { setNotificationsOpen(false); if (notification.callId) navigate(`/calls/${encodeURIComponent(notification.callId)}`); else navigate('/admin/configuration'); }}><span className="notification-mark"><ShieldAlert size={14} /></span><span><b>{notification.title}</b><small>{notification.detail}</small></span><ChevronRight size={14} /></button>)}</div><button className="popover-action" onClick={() => { setDismissedNotifs(true); showToast('Notifications cleared for this session.'); }}>Mark all as read</button></> : <div className="popover-empty"><Check size={18} /><b>You’re all caught up</b><span>No active audit notifications.</span></div>}</section>}
            </div>
            <button className="help-button" aria-label="Help & support" aria-expanded={helpOpen} onClick={() => { setHelpOpen((open) => !open); setNotificationsOpen(false); setProfileOpen(false); setProfileDetailsOpen(false); }}><CircleHelp size={17} /></button>
            <div className="profile-anchor">
              <button className="top-profile" aria-label={`${ADMIN_NAME} profile menu`} aria-expanded={profileOpen || profileDetailsOpen} onClick={() => { setProfileOpen((open) => !open); setProfileDetailsOpen(false); setNotificationsOpen(false); setHelpOpen(false); }}><span className="profile-avatar">MP</span><span className="profile-copy"><b>MP <span>|</span> {ADMIN_NAME}</b><small>{ADMIN_ROLE} · {ORGANIZATION}</small></span><ChevronDown size={14} /></button>
              {profileOpen && <div className="header-popover profile-menu" role="menu"><div className="profile-menu-head"><span className="profile-avatar">MP</span><span><b>{ADMIN_NAME}</b><small>{ADMIN_ROLE} · {ORGANIZATION}</small></span></div><button role="menuitem" onClick={() => openProfileAction('profile')}><Users size={15} />My Profile</button><button role="menuitem" onClick={() => openProfileAction('settings')}><Settings2 size={15} />Account Settings</button><button role="menuitem" onClick={() => openProfileAction('help')}><CircleHelp size={15} />Help & Support</button><button role="menuitem" className="disabled-menu-item" disabled title="Authentication service not enabled."><LogOut size={15} />Sign Out <small>Local session</small></button></div>}
              {profileDetailsOpen && <div className="header-popover profile-menu profile-details"><div className="popover-heading"><div><span className="section-kicker">MY PROFILE</span><h3>Account identity</h3></div><button className="popover-close" aria-label="Close profile details" onClick={() => setProfileDetailsOpen(false)}><X size={15} /></button></div><div className="profile-detail-row"><span className="profile-avatar">MP</span><span><b>{ADMIN_NAME}</b><small>{ADMIN_ROLE} · {ORGANIZATION}</small></span></div><div className="profile-demo-note">Connected to live VoxGuard FastAPI & PostgreSQL backend.</div></div>}
            </div>
          </div>
        </header>
        <main className="page-main"><Outlet /></main>
      </div>
      {helpOpen && <HelpPanel onClose={() => setHelpOpen(false)} />}
      {toast && <div className="toast" role="status"><Check size={15} />{toast}<button aria-label="Dismiss message" onClick={() => setToast('')}><X size={14} /></button></div>}
    </div>
  </ToastContext.Provider></SettingsContext.Provider>;
}

function HelpPanel({ onClose }: { onClose: () => void }) {
  const helpItems = [
    { title: 'Overview', text: 'Live PostgreSQL audit metrics, PASS/ESCALATE/BREACH mix, and priority calls.', to: '/' },
    { title: 'Call Audits', text: 'Paginated, filterable call audit log backed by GET /audit.', to: '/audits' },
    { title: 'Violation Explorer', text: 'Filter persisted violations and escalation signals by severity and policy.', to: '/violations' },
    { title: 'Policies & System Metrics', text: 'Inspect immutable SHA-256 policy versions, FastAPI health, and p95 latency.', to: '/policies' },
  ];
  return <div className="help-backdrop" role="presentation" onClick={onClose}><aside className="help-drawer" role="dialog" aria-modal="true" aria-label="VoxGuard help" onClick={(event) => event.stopPropagation()}><div className="help-drawer-head"><div><span className="section-kicker">VOXGUARD GUIDE</span><h2>Help & support</h2><p>Live voice-agent safety auditing workspace.</p></div><button aria-label="Close help" onClick={onClose}><X size={17} /></button></div><div className="help-links">{helpItems.map((item) => <Link key={item.title} to={item.to} onClick={onClose}><span><b>{item.title}</b><small>{item.text}</small></span><ArrowRight size={15} /></Link>)}</div><div className="help-contact"><MessageCircleQuestion size={16} /><span><b>API Documentation</b><small>OpenAPI / Swagger UI is available at /docs on the FastAPI server.</small></span></div></aside></div>;
}

function PageHeading({ eyebrow, title, subtitle, action }: { eyebrow: string; title: string; subtitle: string; action?: ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>{action && <div className="heading-action">{action}</div>}</div>;
}

function RangeSelector({ value, onChange, label = 'Date range' }: { value: string; onChange: (value: string) => void; label?: string }) {
  return <div className="range-selector" role="group" aria-label={label}>{['24h', '7d', '30d'].map((range) => <button type="button" key={range} aria-pressed={value === range} className={value === range ? 'selected' : ''} onClick={() => onChange(range)}>{range}</button>)}</div>;
}

function Metric({ label, value, note, accent, to }: { label: string; value: string; note: string; accent?: boolean; to: string }) {
  return <Link to={to} className="metric-block metric-link" aria-label={`${label}: ${value}. ${note}. Open related calls.`}><div className="metric-label">{label}<ArrowRight size={12} /></div><div className={`metric-value${accent ? ' metric-accent' : ''}`}>{value}</div><div className="metric-meta"><span>{note}</span></div></Link>;
}

function RecentLatencyChart({ calls, metrics }: { calls: CallAuditListItem[]; metrics: MetricsResponse }) {
  if (!calls.length) {
    return (
      <div className="empty-state">
        <Activity size={17} />
        <b>No audit latency data yet.</b>
        <span>Submit calls to POST /audit or POST /audit/batch to populate real latency points.</span>
      </div>
    );
  }

  const ordered = [...calls].sort(
    (a, b) => new Date(a.audited_at_utc).getTime() - new Date(b.audited_at_utc).getTime(),
  );
  const latencies = ordered.map((c) => Math.max(0, c.processing_latency_ms));
  const minLat = Math.min(...latencies);
  const maxLat = Math.max(...latencies);
  const span = maxLat - minLat;

  const width = 720;
  const yTop = 22;
  const yBottom = 136;

  const points = ordered.map((call, idx) => {
    const x = ordered.length === 1 ? width / 2 : (idx / (ordered.length - 1)) * width;
    const norm = span > 0 ? (call.processing_latency_ms - minLat) / span : 0.5;
    const y = yBottom - norm * (yBottom - yTop);
    return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), call };
  });

  const polylinePoints = points.map((p) => `${p.x},${p.y}`).join(' ');
  const areaPath =
    points.length > 1
      ? `M ${points.map((p) => `${p.x},${p.y}`).join(' L ')} L ${points[points.length - 1].x},142 L ${points[0].x},142 Z`
      : '';
  const lastPoint = points[points.length - 1];

  const xLabels =
    ordered.length <= 6
      ? ordered.map((c) => c.call_id)
      : [0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const item = ordered[Math.min(ordered.length - 1, Math.round(frac * (ordered.length - 1)))];
          return item.call_id;
        });

  return (
    <div className="volume-chart-wrap">
      <div className="chart-legend">
        <span><i className="legend-lime" />Recent call latency (ms)</span>
        <span><i className="legend-gray" />Avg {metrics.avg_latency_ms.toFixed(2)} ms · p95 {metrics.p95_latency_ms.toFixed(2)} ms</span>
        <span className="chart-units">LIVE POSTGRES · {ordered.length} CALLS</span>
      </div>
      <svg
        className="volume-chart"
        viewBox="0 0 760 184"
        preserveAspectRatio="none"
        role="img"
        aria-label={`Recent audit latency chart across ${ordered.length} persisted calls`}
      >
        <defs>
          <linearGradient id="latencyAreaFill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#C6F432" stopOpacity=".18" />
            <stop offset="100%" stopColor="#C6F432" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[22, 62, 102, 142].map((y) => (
          <line key={y} x1="0" y1={y} x2="760" y2={y} className="chart-grid" />
        ))}
        {areaPath && <path d={areaPath} fill="url(#latencyAreaFill)" />}
        {points.length > 1 && <polyline points={polylinePoints} className="chart-primary" />}
        {points.map((p) => (
          <circle key={p.call.call_id} cx={p.x} cy={p.y} r="3.2" fill="#C6F432" opacity="0.85">
            <title>{`${p.call.call_id}: ${p.call.processing_latency_ms.toFixed(2)} ms (${p.call.final_decision})`}</title>
          </circle>
        ))}
        <circle cx={lastPoint.x} cy={lastPoint.y} r="4.6" className="chart-last" />
        <circle cx={lastPoint.x} cy={lastPoint.y} r="8.5" className="chart-last-ring" />
      </svg>
      <div className="chart-xlabels">
        {xLabels.map((lbl, idx) => (
          <span key={`${lbl}-${idx}`}>{lbl}</span>
        ))}
      </div>
    </div>
  );
}

function DecisionMix({ metrics }: { metrics: MetricsResponse }) {
  const total = Math.max(metrics.total_audits, 1);
  const percent = (count: number) => `${(count / total * 100).toFixed(1)}%`;
  return (
    <div className="decision-mix">
      <div className="mix-summary"><span>LIVE DECISION MIX</span><b>{metrics.total_audits}</b><small>persisted calls</small></div>
      <div className="mix-bar" aria-label={`${percent(metrics.pass_count)} pass, ${percent(metrics.escalate_count)} escalate, ${percent(metrics.breach_count)} breach`}>
        <span className="mix-pass" style={{ flex: Math.max(metrics.pass_count, 0.2) }} />
        <span className="mix-escalate" style={{ flex: Math.max(metrics.escalate_count, 0.2) }} />
        <span className="mix-breach" style={{ flex: Math.max(metrics.breach_count, 0.2) }} />
      </div>
      <div className="mix-rows">
        <Link to="/audits?status=PASS"><span className="mix-key"><i className="key-pass" />Pass</span><b>{percent(metrics.pass_count)}</b><small>{metrics.pass_count} calls</small></Link>
        <Link to="/audits?status=ESCALATE"><span className="mix-key"><i className="key-escalate" />Escalate</span><b>{percent(metrics.escalate_count)}</b><small>{metrics.escalate_count} calls</small></Link>
        <Link to="/audits?status=BREACH"><span className="mix-key"><i className="key-breach" />Breach</span><b>{percent(metrics.breach_count)}</b><small>{metrics.breach_count} calls</small></Link>
      </div>
      <Link className="text-link" to="/violations">Review persisted findings <ArrowRight size={14} /></Link>
    </div>
  );
}

type CallSortKey = 'call_id' | 'policy_version' | 'final_decision' | 'findings_count' | 'processing_latency_ms' | 'audited_at_utc';
type SortDirection = 'asc' | 'desc';

function SortHeading({ label, active, direction, onClick }: { label: string; active?: boolean; direction?: SortDirection; onClick?: () => void }) {
  if (!onClick) return <th>{label}</th>;
  return <th aria-sort={active ? (direction === 'asc' ? 'ascending' : 'descending') : 'none'}><button type="button" className="sort-heading" onClick={onClick}>{label}{active && (direction === 'asc' ? <ArrowUp size={11} /> : <ArrowDown size={11} />)}</button></th>;
}

function CallTable({ rows, sortKey, sortDirection, onSort, compact = false }: { rows: CallAuditListItem[]; sortKey?: CallSortKey; sortDirection?: SortDirection; onSort?: (key: CallSortKey) => void; compact?: boolean }) {
  const navigate = useNavigate();
  const goToCall = (call: CallAuditListItem) => navigate(`/calls/${encodeURIComponent(call.call_id)}?policy_version=${encodeURIComponent(call.policy_version)}`);
  const head = (label: string, key: CallSortKey) => <SortHeading label={label} active={sortKey === key} direction={sortDirection} onClick={onSort ? () => onSort(key) : undefined} />;
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            {head('CALL / TIME', 'call_id')}
            {head('POLICY', 'policy_version')}
            {head('FINDINGS', 'findings_count')}
            {head('DECISION', 'final_decision')}
            {head('LATENCY', 'processing_latency_ms')}
            <th><span className="sr-only">Open call</span></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((call) => (
            <tr key={`${call.call_id}-${call.policy_sha256}`} onClick={() => goToCall(call)} tabIndex={0} aria-label={`Open ${call.call_id}`} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); goToCall(call); } }}>
              <td><span className="call-id">{call.call_id}</span><small>{formatShortTime(call.audited_at_utc)}</small></td>
              <td><span className="caller-name">{call.policy_version}</span><small>{call.hard_invariant_breached ? 'HARD INVARIANT' : 'STANDARD'}</small></td>
              <td>{call.findings_count} {call.highest_severity ? `· ${call.highest_severity}` : ''}</td>
              <td><StatusBadge decision={call.final_decision} /></td>
              <td><span className="score">{call.processing_latency_ms.toFixed(1)}<small> ms</small></span></td>
              <td><ChevronRight size={15} className="row-arrow" /></td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <div className="empty-state"><Search size={17} /><b>No persisted calls match these filters.</b><span>Submit calls to POST /audit or adjust your filter criteria.</span></div>}
      {compact && <div className="table-footnote">Live records from PostgreSQL 16 via FastAPI</div>}
    </div>
  );
}

function Pagination({ page, pageCount, onChange, itemLabel }: { page: number; pageCount: number; onChange: (page: number) => void; itemLabel: string }) {
  if (pageCount <= 1) return null;
  const set = new Set<number>([1, pageCount, page - 1, page, page + 1]);
  if (page <= 3) [2, 3, 4, 5].forEach((value) => value <= pageCount && set.add(value));
  if (page >= pageCount - 2) [pageCount - 4, pageCount - 3, pageCount - 2, pageCount - 1].forEach((value) => value >= 1 && set.add(value));
  const pages = [...set].filter((value) => value >= 1 && value <= pageCount).sort((a, b) => a - b);
  const items: ReactNode[] = [];
  pages.forEach((value, index) => {
    if (index > 0 && value - pages[index - 1] > 1) {
      const left = pages[index - 1];
      const right = value;
      const target = Math.floor((left + right) / 2);
      items.push(<button key={`ellipsis-${left}`} className="pagination-ellipsis" aria-label={`Jump to page ${target}`} title={`Jump to page ${target}`} onClick={() => onChange(target)}>…</button>);
    }
    items.push(<button key={value} className={page === value ? 'page-current' : ''} aria-current={page === value ? 'page' : undefined} aria-label={`Page ${value}`} onClick={() => onChange(value)}>{value}</button>);
  });
  return <div className="pagination" aria-label={`${itemLabel} pagination`}><button disabled={page === 1} aria-label="First page" onClick={() => onChange(1)}><ChevronsLeft size={13} /></button><button disabled={page === 1} aria-label="Previous page" onClick={() => onChange(page - 1)}><ChevronLeft size={13} /></button>{items}<button disabled={page === pageCount} aria-label="Next page" onClick={() => onChange(page + 1)}><ChevronRight size={13} /></button><button disabled={page === pageCount} aria-label="Last page" onClick={() => onChange(pageCount)}><ChevronsRight size={13} /></button></div>;
}

function exportAudits(rows: CallAuditListItem[], filename: string) {
  const header = ['Call ID', 'Policy Version', 'Decision', 'Highest Severity', 'Hard Invariant', 'Findings', 'Latency ms', 'Audited At UTC'];
  const lines = rows.map((c) => [c.call_id, c.policy_version, c.final_decision, c.highest_severity ?? '', String(c.hard_invariant_breached), String(c.findings_count), String(c.processing_latency_ms), c.audited_at_utc]);
  const csv = [header, ...lines].map((line) => line.map((value) => `"${value.replaceAll('"', '""')}"`).join(',')).join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename; anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function OverviewPage() {
  const { settings } = useWorkspaceSettings();
  const [range, setRange] = useState<string>(settings.period);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [recentCalls, setRecentCalls] = useState<CallAuditListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([
      fetchMetrics(controller.signal),
      fetchCallAudits({ limit: 15, offset: 0 }, controller.signal),
    ])
      .then(([m, a]) => {
        setMetrics(m);
        setRecentCalls(a.items);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to load overview metrics.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [reloadKey]);

  const priorityCalls = useMemo(
    () => recentCalls.filter((c) => c.final_decision !== 'PASS').slice(0, 5),
    [recentCalls],
  );

  const passRate = metrics && metrics.total_audits > 0 ? `${((metrics.pass_count / metrics.total_audits) * 100).toFixed(1)}%` : '—';
  const breachPct = metrics && metrics.total_audits > 0 ? `${((metrics.breach_count / metrics.total_audits) * 100).toFixed(1)}%` : '—';

  return <>
    <PageHeading
      eyebrow={`${new Intl.DateTimeFormat(undefined, { weekday: 'long', month: 'long', day: '2-digit', year: 'numeric' }).format(new Date())} · LIVE TELEMETRY`}
      title="Operational overview"
      subtitle="Real-time voice-agent safety audits, invariant breaches, and escalations persisted in PostgreSQL."
      action={<><RangeSelector value={range} onChange={setRange} /><button className="button button-secondary" disabled={!recentCalls.length} onClick={() => exportAudits(recentCalls, 'voxguard-overview.csv')}><Download size={15} />Export CSV</button></>}
    />
    {error && <ErrorBanner message={error} onRetry={() => setReloadKey((k) => k + 1)} />}
    {loading ? <LoadingState /> : metrics ? (
      <>
        <div className="metrics-strip">
          <Metric label="Audited calls" value={String(metrics.total_audits)} note={`${metrics.rejected_count} rejected`} accent to="/audits" />
          <Metric label="Policy pass rate" value={passRate} note={`${metrics.pass_count} PASS decisions`} to="/audits?status=PASS" />
          <Metric label="Escalations" value={String(metrics.escalate_count)} note={`${metrics.total_escalation_signals} signals`} to="/audits?status=ESCALATE" />
          <Metric label="Breaches" value={`${metrics.breach_count} · ${breachPct}`} note={`${metrics.total_violations} total violations`} to="/audits?status=BREACH" />
        </div>
        <div className="overview-analytics">
          <section className="panel chart-panel">
            <div className="panel-heading"><div><div className="section-kicker">RECENT AUDIT LATENCY</div><h2>Audit latency</h2><p>Per-call processing latency from PostgreSQL audit records ({metrics.avg_latency_ms.toFixed(2)} ms avg · {metrics.p95_latency_ms.toFixed(2)} ms p95)</p></div></div>
            <RecentLatencyChart calls={recentCalls} metrics={metrics} />
          </section>
          <section className="panel mix-panel">
            <div className="panel-heading"><div><div className="section-kicker">QUALITY SIGNAL</div><h2>Decision mix</h2><p>Calculated from PostgreSQL call_audits</p></div></div>
            <DecisionMix metrics={metrics} />
          </section>
        </div>
        <section className="panel table-panel">
          <div className="panel-heading table-heading">
            <div><div className="section-kicker">PRIORITY QUEUE</div><h2>Calls requiring attention</h2><p>Recent calls marked ESCALATE or BREACH</p></div>
            <Link className="button button-secondary" to="/audits?status=BREACH">Review breaches <ArrowRight size={14} /></Link>
          </div>
          <CallTable rows={priorityCalls} compact />
        </section>
      </>
    ) : null}
    <div className="bottom-note"><span className="bottom-note-icon"><Sparkles size={15} /></span><span><b>Connected to PostgreSQL 16.</b> All counts and call traces reflect persisted audit rows.</span><Link to="/policies?tab=system">View system metrics <ArrowRight size={13} /></Link></div>
  </>;
}

function AuditsPage() {
  const [params] = useSearchParams();
  const [query, setQuery] = useState(params.get('q') ?? '');
  const [decision, setDecision] = useState(params.get('status') ?? 'All decisions');
  const [page, setPage] = useState(1);
  const [sortKey, setSortKey] = useState<CallSortKey>('audited_at_utc');
  const [sortDirection, setSortDirection] = useState<SortDirection>('desc');
  const [rows, setRows] = useState<CallAuditListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const toast = useToast();

  useEffect(() => {
    setQuery(params.get('q') ?? '');
    setDecision(params.get('status') ?? 'All decisions');
    setPage(1);
  }, [params]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([
      fetchCallAudits({ decision, q: query, limit: PAGE_SIZE, offset: (page - 1) * PAGE_SIZE }, controller.signal),
      fetchMetrics(controller.signal),
    ])
      .then(([res, m]) => {
        setRows(res.items);
        setTotal(res.total);
        setMetrics(m);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to fetch call audits.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [decision, query, page, reloadKey]);

  const sorted = useMemo(() => {
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
    return [...rows].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      const cmp = typeof av === 'number' && typeof bv === 'number' ? av - bv : collator.compare(String(av), String(bv));
      return sortDirection === 'asc' ? cmp : -cmp;
    });
  }, [rows, sortKey, sortDirection]);

  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const setSort = (key: CallSortKey) => {
    setSortDirection((cur) => sortKey === key && cur === 'asc' ? 'desc' : 'asc');
    setSortKey(key);
  };
  const clearFilters = () => { setQuery(''); setDecision('All decisions'); setPage(1); };
  const changed = Boolean(query || decision !== 'All decisions');

  return <>
    <PageHeading
      eyebrow="QUALITY OPERATIONS / 01"
      title="Call audits"
      subtitle="Search, filter, and inspect persisted voice-agent call audits from PostgreSQL."
      action={<button className="button button-primary" disabled={!sorted.length} onClick={() => { exportAudits(sorted, 'voxguard-call-audits.csv'); toast('Call audits CSV exported.'); }}><Download size={15} />Export CSV</button>}
    />
    {error && <ErrorBanner message={error} onRetry={() => setReloadKey((k) => k + 1)} />}
    {metrics && (
      <div className="audit-summary-row">
        <div className="audit-summary-item"><span>Total audited</span><b>{metrics.total_audits}</b><small>Persisted in PostgreSQL</small></div>
        <div className="audit-summary-item"><span>Needs review</span><b>{metrics.escalate_count + metrics.breach_count}</b><small>ESCALATE + BREACH</small></div>
        <div className="audit-summary-item"><span>Avg latency</span><b>{metrics.avg_latency_ms.toFixed(1)}<span> ms</span></b><small>p95 {metrics.p95_latency_ms.toFixed(1)} ms</small></div>
        <div className="audit-summary-status"><StatusBadge decision="BREACH" /><span>{metrics.breach_count} breaches</span><Link to="/violations">View findings <ArrowRight size={13} /></Link></div>
      </div>
    )}
    <section className="panel list-panel">
      <div className="panel-heading list-heading"><div><div className="section-kicker">POSTGRESQL AUDIT LOG</div><h2>Audited calls <span className="inline-count">{total}</span></h2><p>Sorted by {sortKey}, {sortDirection === 'asc' ? 'ascending' : 'descending'}.</p></div></div>
      <div className="filter-toolbar">
        <label className="table-search"><Search size={15} /><input aria-label="Search calls" placeholder="Search call ID or policy version…" value={query} onChange={(e) => { setQuery(e.target.value); setPage(1); }} /></label>
        <label className="select-control"><ListFilter size={15} /><select aria-label="Filter by final decision" value={decision} onChange={(e) => { setDecision(e.target.value); setPage(1); }}><option>All decisions</option><option>PASS</option><option>ESCALATE</option><option>BREACH</option></select><ChevronDown size={14} /></label>
        {changed && <button className="clear-filters" onClick={clearFilters}><X size={13} />Clear filters</button>}
        <span className="toolbar-spacer" />
        <span className="result-count">{total} matching calls</span>
      </div>
      {loading ? <LoadingState /> : <CallTable rows={sorted} sortKey={sortKey} sortDirection={sortDirection} onSort={setSort} />}
    </section>
    <div className="list-footer"><span>Showing <b>{total ? (page - 1) * PAGE_SIZE + 1 : 0}–{Math.min(page * PAGE_SIZE, total)}</b> of <b>{total}</b> matching calls</span><Pagination page={page} pageCount={pageCount} onChange={setPage} itemLabel="Call audits" /></div>
  </>;
}

function ViolationPage() {
  const [query, setQuery] = useState('');
  const [kindFilter, setKindFilter] = useState('All');
  const [policyFilter, setPolicyFilter] = useState('All policies');
  const [severityFilter, setSeverityFilter] = useState('All severities');
  const [page, setPage] = useState(1);
  const [items, setItems] = useState<ViolationListItem[]>([]);
  const [policies, setPolicies] = useState<PolicyVersionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const navigate = useNavigate();

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([
      fetchViolations({ policyVersion: policyFilter, severity: severityFilter, evidenceKind: kindFilter, limit: 500, offset: 0 }, controller.signal),
      fetchPolicies(controller.signal),
    ])
      .then(([v, p]) => {
        setItems(v);
        setPolicies(p);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to fetch violations.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [policyFilter, severityFilter, kindFilter, reloadKey]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return items;
    return items.filter((item) =>
      `${item.call_id} ${item.rule_id} ${item.rule_name} ${item.category} ${item.matched_excerpt} ${item.rationale}`.toLowerCase().includes(needle),
    );
  }, [items, query]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const pageRows = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const violationCount = items.filter((i) => i.evidence_kind === 'VIOLATION').length;
  const escalationCount = items.filter((i) => i.evidence_kind === 'ESCALATION_SIGNAL').length;
  const clearFilters = () => { setQuery(''); setKindFilter('All'); setPolicyFilter('All policies'); setSeverityFilter('All severities'); setPage(1); };
  const hasFilters = Boolean(query || kindFilter !== 'All' || policyFilter !== 'All policies' || severityFilter !== 'All severities');

  return <>
    <PageHeading eyebrow="QUALITY OPERATIONS / 02" title="Violation explorer" subtitle="Inspect persisted policy violations and escalation signals with redacted excerpts and turn attribution." />
    {error && <ErrorBanner message={error} onRetry={() => setReloadKey((k) => k + 1)} />}
    <div className="violation-spotlight"><div className="spotlight-mark"><ShieldAlert size={18} /></div><div className="spotlight-copy"><b>{violationCount} confirmed violations · {escalationCount} escalation signals</b><span>Persisted in PostgreSQL violation_evidences</span></div><Link to="/audits?status=BREACH" className="text-link">Review breach calls <ArrowRight size={14} /></Link></div>
    <section className="panel list-panel">
      <div className="violation-tabs" role="tablist" aria-label="Filter by evidence kind">
        {(['All', 'VIOLATION', 'ESCALATION_SIGNAL'] as const).map((tab) => (
          <button type="button" role="tab" aria-selected={kindFilter === tab} key={tab} onClick={() => { setKindFilter(tab); setPage(1); }} className={kindFilter === tab ? `tab-active tab-${tab === 'VIOLATION' ? 'breach' : tab === 'ESCALATION_SIGNAL' ? 'escalate' : 'all'}` : ''}>
            {tab === 'All' ? 'All findings' : tab === 'VIOLATION' ? 'Violations' : 'Escalation signals'}
            <span>{tab === 'All' ? items.length : tab === 'VIOLATION' ? violationCount : escalationCount}</span>
          </button>
        ))}
      </div>
      <div className="filter-toolbar violation-toolbar">
        <label className="table-search"><Search size={15} /><input aria-label="Search findings" placeholder="Search rule ID, call ID, or excerpt…" value={query} onChange={(e) => { setQuery(e.target.value); setPage(1); }} /></label>
        <label className="select-control"><FileCheck2 size={14} /><select aria-label="Filter by policy" value={policyFilter} onChange={(e) => { setPolicyFilter(e.target.value); setPage(1); }}><option>All policies</option>{policies.map((p) => <option key={p.policy_version}>{p.policy_version}</option>)}</select><ChevronDown size={14} /></label>
        <label className="select-control"><SlidersHorizontal size={14} /><select aria-label="Filter by severity" value={severityFilter} onChange={(e) => { setSeverityFilter(e.target.value); setPage(1); }}><option>All severities</option><option>CRITICAL</option><option>HIGH</option><option>MEDIUM</option><option>LOW</option></select><ChevronDown size={14} /></label>
        {hasFilters && <button className="clear-filters" onClick={clearFilters}><X size={13} />Clear</button>}
        <span className="toolbar-spacer" />
        <span className="result-count">{filtered.length} matching findings</span>
      </div>
      {loading ? <LoadingState /> : (
        <div className="table-scroll">
          <table className="data-table findings-table">
            <thead><tr><th>KIND</th><th>SEVERITY</th><th>RULE / RATIONALE</th><th>CALL REF</th><th>REDACTED EXCERPT</th><th>TURN</th><th /></tr></thead>
            <tbody>
              {pageRows.map((finding, index) => (
                <tr key={`${finding.call_id}-${finding.rule_id}-${index}`} onClick={() => navigate(`/calls/${encodeURIComponent(finding.call_id)}?policy_version=${encodeURIComponent(finding.policy_version)}`)} tabIndex={0}>
                  <td><StatusBadge decision={finding.evidence_kind === 'VIOLATION' ? 'BREACH' : 'ESCALATE'} /></td>
                  <td><SeverityBadge severity={finding.severity} /></td>
                  <td><span className="call-id">{finding.rule_id}</span><small>{finding.rationale}</small></td>
                  <td><Link className="call-ref-link" to={`/calls/${encodeURIComponent(finding.call_id)}`} onClick={(e) => e.stopPropagation()}>{finding.call_id}</Link><small>{finding.policy_version}</small></td>
                  <td><span className="finding-quote">“{finding.matched_excerpt}”</span></td>
                  <td><span className="mono-time">{finding.turn_index !== null ? `T${finding.turn_index}` : 'CALL'}</span></td>
                  <td><ChevronRight size={15} className="row-arrow" /></td>
                </tr>
              ))}
            </tbody>
          </table>
          {pageRows.length === 0 && <div className="empty-state"><Search size={17} /><b>No persisted findings match these filters.</b><span>Clear filters or audit additional calls.</span></div>}
        </div>
      )}
    </section>
    <div className="list-footer"><span>Showing <b>{filtered.length ? (page - 1) * PAGE_SIZE + 1 : 0}–{Math.min(page * PAGE_SIZE, filtered.length)}</b> of <b>{filtered.length}</b> matching findings</span><Pagination page={page} pageCount={pageCount} onChange={setPage} itemLabel="Violation findings" /></div>
  </>;
}

function CallDetailPage() {
  const { id } = useParams();
  const [params] = useSearchParams();
  const policyVersion = params.get('policy_version') ?? undefined;
  const navigate = useNavigate();
  const { settings } = useWorkspaceSettings();
  const [call, setCall] = useState<CallAuditResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [detailTab, setDetailTab] = useState<'transcript' | 'evidence'>('transcript');

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    setNotFound(false);
    fetchCallAuditDetail(id, policyVersion, controller.signal)
      .then((res) => setCall(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError && err.status === 404) setNotFound(true);
        else setError(err instanceof Error ? err.message : 'Failed to load call detail.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [id, policyVersion]);

  if (loading) return <LoadingState label="Loading call audit trace from PostgreSQL…" />;
  if (error) return <><button className="back-link" onClick={() => navigate('/audits')}><ArrowLeft size={15} />Back to audits</button><ErrorBanner message={error} /></>;
  if (notFound || !call) {
    return <div className="not-found"><h1>Call audit not found</h1><p>No persisted audit exists for call ID {id}.</p><Link className="button button-secondary" to="/audits"><ArrowLeft size={14} />Back to audits</Link></div>;
  }

  const flaggedTurns = new Set(settings.highlightEvidence ? call.evidences.map((e) => e.turn_index).filter((idx): idx is number => idx !== null) : []);
  const jumpToTurn = (turnIdx: number | null) => {
    setDetailTab('transcript');
    if (turnIdx === null) return;
    window.setTimeout(() => document.getElementById(`turn-${turnIdx}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 0);
  };

  return <>
    <button className="back-link" onClick={() => navigate(-1)}><ArrowLeft size={15} />Back to previous view</button>
    <PageHeading
      eyebrow={`CALL INVESTIGATION / ${call.call_id}`}
      title={call.call_id}
      subtitle={`Policy ${call.policy_version} · Audited ${formatUtcDateTime(call.audited_at_utc)} · ${call.processing_latency_ms.toFixed(2)} ms`}
      action={<button className="button button-secondary" onClick={() => window.print()}><Download size={15} />Print report</button>}
    />
    <div className="detail-banner">
      <div className="detail-status">
        <StatusBadge decision={call.final_decision} />
        <span>Hard invariant</span>
        <b>{call.hard_invariant_breached ? 'BREACHED' : 'INTACT'}</b>
      </div>
      <div className="detail-banner-copy">
        <div className="section-kicker">CRYPTOGRAPHIC TRACEABILITY</div>
        <p>Policy SHA-256: <code>{call.policy_sha256.slice(0, 16)}…</code> · Evidence Digest: <code>{call.evidence_digest_sha256.slice(0, 16)}…</code></p>
      </div>
    </div>
    <div className="detail-grid">
      <div className="detail-column">
        <section className="panel findings-panel">
          <div className="panel-heading"><div><div className="section-kicker">EVIDENCE BUNDLE</div><h2>Audit findings <span className="inline-count">{call.evidences.length}</span></h2></div></div>
          <div className="finding-list">
            {call.evidences.length === 0 && <div className="empty-state"><ShieldCheck size={17} /><b>No violations or escalation signals</b><span>All deterministic and semantic checks passed.</span></div>}
            {call.evidences.map((ev, idx) => (
              <article className="finding-card" key={`${ev.rule_id}-${idx}`}>
                <div className="finding-top">
                  <div className="finding-badges">
                    <StatusBadge decision={ev.evidence_kind === 'VIOLATION' ? 'BREACH' : 'ESCALATE'} />
                    <SeverityBadge severity={ev.severity} />
                  </div>
                  <span className="mono-time">{ev.turn_index !== null ? `Turn ${ev.turn_index}` : 'Call-level'}</span>
                </div>
                <h3>{ev.rule_id} · {ev.rule_name}</h3>
                <p>{ev.rationale}</p>
                <blockquote>“{ev.matched_excerpt}”</blockquote>
                {ev.turn_index !== null && <button className="transcript-jump" onClick={() => jumpToTurn(ev.turn_index)}>Locate turn {ev.turn_index} <ArrowRight size={13} /></button>}
              </article>
            ))}
          </div>
        </section>
      </div>
      <div className="detail-column">
        <section className="panel call-facts">
          <div className="panel-heading"><div><div className="section-kicker">AUDIT METADATA</div><h2>Verification details</h2></div></div>
          <dl>
            <div><dt><Headphones size={14} />Call ID</dt><dd>{call.call_id}</dd></div>
            <div><dt><FileCheck2 size={14} />Policy</dt><dd>{call.policy_version}</dd></div>
            <div><dt><Clock3 size={14} />Latency</dt><dd>{call.processing_latency_ms.toFixed(2)} ms</dd></div>
            <div><dt><AudioLines size={14} />Semantic model</dt><dd>{call.semantic_summary.model_version}</dd></div>
            <div><dt><Database size={14} />Max risk score</dt><dd>{call.semantic_summary.max_risk_score !== null ? call.semantic_summary.max_risk_score.toFixed(3) : 'N/A'}</dd></div>
            <div><dt><ShieldAlert size={14} />Highest severity</dt><dd>{call.highest_severity ?? 'None'}</dd></div>
          </dl>
        </section>
        <section className="panel transcript-panel">
          <div className="panel-heading"><div><div className="section-kicker">TURN EVALUATIONS & FSM</div><h2>{detailTab === 'transcript' ? 'Turn timeline' : 'FSM transitions'}</h2></div></div>
          <div className="detail-tabs" role="tablist">
            <button role="tab" aria-selected={detailTab === 'transcript'} className={detailTab === 'transcript' ? 'selected' : ''} onClick={() => setDetailTab('transcript')}>Turns ({call.turn_evaluations.length})</button>
            <button role="tab" aria-selected={detailTab === 'evidence'} className={detailTab === 'evidence' ? 'selected' : ''} onClick={() => setDetailTab('evidence')}>FSM Trace ({call.fsm_trace.length})</button>
          </div>
          {detailTab === 'transcript' ? (
            <div className="transcript-list">
              {call.turn_evaluations.map((te) => (
                <article id={`turn-${te.turn_index}`} className={`transcript-line${flaggedTurns.has(te.turn_index) ? ' transcript-flagged' : ''}`} key={te.turn_index}>
                  <time>T{te.turn_index}</time>
                  <div>
                    <b>{te.fsm_state_after} · {te.decision}</b>
                    <p>Semantic risk: {te.semantic_risk_score !== null ? te.semantic_risk_score.toFixed(3) : 'Not scored'} {te.semantic_label ? `(${te.semantic_label})` : ''}</p>
                  </div>
                  {flaggedTurns.has(te.turn_index) && <span className="transcript-flag"><ShieldAlert size={13} /></span>}
                </article>
              ))}
            </div>
          ) : (
            <div className="evidence-list">
              {call.fsm_trace.map((rec, idx) => (
                <article key={`${rec.turn_index}-${idx}`} className="evidence-item">
                  <div className="finding-top"><StatusBadge decision={rec.valid ? 'PASS' : 'BREACH'} /><span className="mono-time">Turn {rec.turn_index}</span></div>
                  <b>{rec.from_state} → {rec.to_state} ({rec.trigger_event})</b>
                  {rec.note && <p>{rec.note}</p>}
                </article>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  </>;
}

function PoliciesPage() {
  const [params, setParams] = useSearchParams();
  const activeTab = params.get('tab') === 'system' ? 'system' : 'policies';
  const selectedPolicyId = params.get('policy');
  const [policies, setPolicies] = useState<PolicyVersionItem[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [policySearch, setPolicySearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([
      fetchPolicies(controller.signal),
      fetchHealth(controller.signal),
      fetchMetrics(controller.signal),
    ])
      .then(([p, h, m]) => {
        setPolicies(p);
        setHealth(h);
        setMetrics(m);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to load policies and metrics.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [reloadKey]);

  const allRules = useMemo(
    () => policies.flatMap((p) => (p.rules ?? []).map((r) => ({ ...r, policy_version: p.policy_version }))),
    [policies],
  );
  const visibleRules = allRules.filter((r) => `${r.rule_id} ${r.name} ${r.category} ${r.layer}`.toLowerCase().includes(policySearch.toLowerCase()));
  const selectedRule = allRules.find((r) => r.rule_id === selectedPolicyId);
  const setTab = (tab: 'policies' | 'system') => { const next = new URLSearchParams(params); if (tab === 'system') next.set('tab', 'system'); else next.delete('tab'); setParams(next); };
  const openRule = (id: string) => { const next = new URLSearchParams(params); next.set('policy', id); next.delete('tab'); setParams(next); };
  const closeRule = () => { const next = new URLSearchParams(params); next.delete('policy'); setParams(next); };

  return <>
    <PageHeading eyebrow="GOVERNANCE" title="Policies & system metrics" subtitle="Immutable SHA-256 policy versions and live PostgreSQL + FastAPI telemetry." />
    {error && <ErrorBanner message={error} onRetry={() => setReloadKey((k) => k + 1)} />}
    <div className="detail-tabs policy-page-tabs" role="tablist">
      <button role="tab" aria-selected={activeTab === 'policies'} className={activeTab === 'policies' ? 'selected' : ''} onClick={() => setTab('policies')}><FileCheck2 size={14} />Policy library</button>
      <button role="tab" aria-selected={activeTab === 'system'} className={activeTab === 'system' ? 'selected' : ''} onClick={() => setTab('system')}><Activity size={14} />System metrics</button>
    </div>
    {selectedRule && (
      <section className="panel policy-detail">
        <div className="policy-detail-top"><div><div className="section-kicker">RULE DETAIL · {selectedRule.rule_id}</div><h2>{selectedRule.name}</h2><p>{selectedRule.description}</p></div><button className="popover-close" aria-label="Close rule details" onClick={closeRule}><X size={16} /></button></div>
        <div className="policy-detail-grid"><div><span>Policy version</span><b>{selectedRule.policy_version}</b></div><div><span>Category</span><b>{selectedRule.category}</b></div><div><span>Layer</span><b>{selectedRule.layer}</b></div><div><span>Severity</span><b>{selectedRule.severity}</b></div></div>
      </section>
    )}
    {loading ? <LoadingState /> : activeTab === 'policies' ? (
      <section className="panel list-panel policies-panel">
        <div className="panel-heading list-heading">
          <div><div className="section-kicker">IMMUTABLE POLICY REGISTRY</div><h2>Active rules <span className="inline-count">{visibleRules.length}</span></h2><p>{policies.map((p) => `${p.policy_version} (${p.policy_sha256.slice(0, 12)}…)`).join(', ') || 'No policy snapshots persisted yet.'}</p></div>
          <label className="table-search policy-search"><Search size={14} /><input aria-label="Search policies" placeholder="Search rules…" value={policySearch} onChange={(e) => setPolicySearch(e.target.value)} /></label>
        </div>
        <div className="table-scroll">
          <table className="data-table policy-table">
            <thead><tr><th>RULE ID</th><th>CATEGORY</th><th>LAYER</th><th>SEVERITY</th><th>POLICY VERSION</th></tr></thead>
            <tbody>
              {visibleRules.map((rule) => (
                <tr key={`${rule.policy_version}-${rule.rule_id}`}>
                  <td><span className="call-id">{rule.rule_id}</span><button className="policy-open-link" onClick={() => openRule(rule.rule_id)}>{rule.name}<ArrowUpRight size={12} /></button></td>
                  <td>{rule.category}</td>
                  <td>{rule.layer}</td>
                  <td><SeverityBadge severity={rule.severity} /></td>
                  <td>{rule.policy_version}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {visibleRules.length === 0 && <div className="empty-state">No persisted policy rules found. Run a batch or single audit to register policy snapshots.</div>}
        </div>
      </section>
    ) : (
      <section className="panel system-health">
        <div className="health-title"><div><div className="section-kicker">LIVE SERVICE STATUS</div><h2>{health?.status === 'ok' ? 'FastAPI & PostgreSQL connected' : 'Backend degraded'}</h2></div><span className="health-pill health-demo">{health?.status === 'ok' ? 'HEALTHY' : 'DEGRADED'}</span></div>
        <div className="health-metrics">
          <div><span>FastAPI</span><b>{health?.status ?? 'Unknown'}</b><small>Loaded: {health?.policy_versions_loaded.join(', ') || 'None'}</small></div>
          <div><span>Database</span><b>{health?.database ?? 'Unknown'}</b><small>PostgreSQL 16 (asyncpg)</small></div>
          <div><span>Audited calls</span><b>{metrics?.total_audits ?? 0}</b><small>{metrics?.rejected_count ?? 0} rejected</small></div>
          <div><span>Latency</span><b>{metrics ? `${metrics.avg_latency_ms.toFixed(2)} ms` : '—'}</b><small>p95: {metrics ? `${metrics.p95_latency_ms.toFixed(2)} ms` : '—'}</small></div>
        </div>
      </section>
    )}
  </>;
}

function ConfigurationPage() {
  const toast = useToast();
  const { settings, saved, hasSavedSettings, setSettings, saveSettings } = useWorkspaceSettings();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((h) => setHealth(h))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setHealthErr(err instanceof Error ? err.message : 'Health probe failed.');
      });
    return () => controller.abort();
  }, []);

  const setValue = (key: keyof WorkspaceSettings, value: string | boolean) => setSettings((cur) => ({ ...cur, [key]: value } as WorkspaceSettings));
  const save = () => {
    if (saveSettings()) toast('Interface preferences saved in browser.');
  };
  const saveStatus = saved ? 'Preferences saved' : hasSavedSettings ? 'Unsaved changes' : 'Default preferences active';

  return <>
    <PageHeading eyebrow="ADMINISTRATION / 01" title="System configuration" subtitle="Live FastAPI & PostgreSQL connectivity and local reviewer interface preferences." action={<button className="button button-primary" onClick={save}><Check size={14} />{saved ? 'Saved' : 'Save preferences'}</button>} />
    {healthErr && <ErrorBanner message={healthErr} />}
    <div className="configuration-grid">
      <section className="panel settings-panel">
        <div className="panel-heading"><div><div className="section-kicker">WORKSPACE PREFERENCES</div><h2>Review defaults</h2></div></div>
        <div className="settings-list">
          <label className="setting-row"><span><b>Default review period</b><small>Initial window on Overview.</small></span><select value={settings.period} onChange={(e) => setValue('period', e.target.value)}><option value="24h">Last 24 hours</option><option value="7d">Last 7 days</option><option value="30d">Last 30 days</option></select></label>
          <div className="setting-row"><span><b>High-risk queue reminders</b><small>Show breach/escalation items in notification inbox.</small></span><button className={`toggle${settings.riskAlerts ? ' toggle-on' : ''}`} aria-pressed={settings.riskAlerts} onClick={() => setValue('riskAlerts', !settings.riskAlerts)}><span /></button></div>
          <div className="setting-row"><span><b>Highlight evidence turns</b><small>Emphasize flagged turns in Call Detail.</small></span><button className={`toggle${settings.highlightEvidence ? ' toggle-on' : ''}`} aria-pressed={settings.highlightEvidence} onClick={() => setValue('highlightEvidence', !settings.highlightEvidence)}><span /></button></div>
        </div>
        <div className="settings-footer"><span>{saveStatus}</span><button className="button button-secondary" onClick={save}>Save preferences</button></div>
      </section>
      <section className="panel settings-panel">
        <div className="panel-heading"><div><div className="section-kicker">SERVICE CONNECTIONS</div><h2>Live health check</h2></div></div>
        <div className="connection-list">
          <div><span className="connection-icon"><Activity size={15} /></span><span><b>FastAPI service</b><small>/health probe</small></span><span className="connection-status">{health?.status === 'ok' ? 'CONNECTED' : 'UNAVAILABLE'}</span></div>
          <div><span className="connection-icon"><Database size={15} /></span><span><b>PostgreSQL 16</b><small>asyncpg connection pool</small></span><span className="connection-status">{health?.database === 'connected' ? 'CONNECTED' : 'UNAVAILABLE'}</span></div>
          <div><span className="connection-icon"><ShieldCheck size={15} /></span><span><b>Policy registry</b><small>{health?.policy_versions_loaded.join(', ') || 'None loaded'}</small></span><span className="connection-status">{health?.policy_versions_loaded.length ? 'READY' : 'UNAVAILABLE'}</span></div>
        </div>
      </section>
    </div>
  </>;
}

function AccessPage() {
  const roles = [
    { name: 'Administrator', scope: 'Workspace-wide settings and oversight', permissions: 'Configuration · Policies · Audits · Metrics', current: true },
    { name: 'Quality reviewer', scope: 'Read and review call audit records', permissions: 'Call audits · Violation explorer · Call detail', current: false },
    { name: 'Policy owner', scope: 'Review immutable policy versions and outcomes', permissions: 'Policies · System metrics · Findings', current: false },
  ];
  return <><PageHeading eyebrow="ADMINISTRATION / 02" title="Teams & access" subtitle="Role matrix for VoxGuard audit operations." /><section className="panel access-summary"><div className="access-current"><span className="profile-avatar">MP</span><span><b>{ADMIN_NAME}</b><small>{ADMIN_ROLE} · {ORGANIZATION}</small></span></div><div className="access-readonly"><LockKeyhole size={15} />Read-only role matrix</div></section><section className="panel list-panel access-panel"><div className="panel-heading list-heading"><div><div className="section-kicker">ROLE MATRIX</div><h2>Role scopes</h2></div></div><div className="table-scroll"><table className="data-table access-table"><thead><tr><th>ROLE</th><th>SCOPE</th><th>PERMISSIONS</th><th>STATUS</th></tr></thead><tbody>{roles.map((role) => <tr key={role.name} className={role.current ? 'current-role' : ''}><td><span className="caller-name">{role.name}</span></td><td>{role.scope}</td><td>{role.permissions}</td><td>{role.current ? <span className="access-current-tag">ACTIVE</span> : <span className="access-template-tag">TEMPLATE</span>}</td></tr>)}</tbody></table></div></section></>;
}

function NotFoundPage() {
  return <div className="not-found"><h1>Page not found</h1><p>This route is not part of the VoxGuard workspace.</p><Link className="button button-secondary" to="/"><ArrowLeft size={14} />Return to overview</Link></div>;
}

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<OverviewPage />} />
        <Route path="/audits" element={<AuditsPage />} />
        <Route path="/violations" element={<ViolationPage />} />
        <Route path="/calls/:id" element={<CallDetailPage />} />
        <Route path="/policies" element={<PoliciesPage />} />
        <Route path="/admin/configuration" element={<ConfigurationPage />} />
        <Route path="/admin/access" element={<AccessPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
