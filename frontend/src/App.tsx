import { useCallback, useEffect, useState } from 'react';
import { api, ApiError } from './lib/api';
import type { HealthResponse } from './types';
import { Dot, cx, C, Spinner } from './components/ui';
import Operations from './pages/Operations';
import Engineer from './pages/Engineer';

export interface Health { state: 'loading' | 'ok' | 'down'; data?: HealthResponse; error?: string; checkedAt?: number; recheck: () => void }
type Route = 'ops' | 'eng';
const parse = (): Route => (location.hash.startsWith('#/eng') ? 'eng' : 'ops');

function useHealth(): Health {
  const [s, set] = useState<Omit<Health, 'recheck'>>({ state: 'loading' });
  const check = useCallback(async () => {
    set((p) => ({ ...p, state: 'loading' }));
    try { set({ state: 'ok', data: await api.health(), checkedAt: Date.now() }); }
    catch (e) { set({ state: 'down', error: e instanceof ApiError ? e.message : 'Unknown error', checkedAt: Date.now() }); }
  }, []);
  useEffect(() => { void check(); }, [check]);
  return { ...s, recheck: check };
}

export default function App() {
  const [route, setRoute] = useState<Route>(parse);
  const health = useHealth();
  useEffect(() => { const f = () => setRoute(parse()); window.addEventListener('hashchange', f); return () => window.removeEventListener('hashchange', f); }, []);
  const go = (r: Route) => { location.hash = `#/${r}`; };
  const ok = health.state === 'ok', loading = health.state === 'loading';

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-ink-600/70 bg-ink-950/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1440px] items-center gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <div className="grid h-9 w-9 place-items-center rounded-[10px] bg-ink-800 ring-1 ring-cy/40 shadow-[0_0_18px_-4px_rgba(34,211,238,.6)]">
              <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke={C.cyan} strokeWidth="2.6" strokeLinecap="round"><path d="M7 19V5h11M7 12h8" /></svg>
            </div>
            <div className="leading-tight"><div className="font-semibold tracking-[.18em] text-[15px]">FORGE</div><div className="hidden sm:block text-[10.5px] text-fg-dim tracking-wide">Industrial predictive maintenance</div></div>
          </div>
          <nav className="mx-auto flex rounded-full border border-ink-600 bg-ink-900 p-1">
            {([['ops', 'Operations'], ['eng', 'Engineering']] as const).map(([id, label]) => (
              <button key={id} onClick={() => go(id)} className={cx('rounded-full px-4 py-1.5 text-sm font-medium transition-all duration-300', route === id ? 'bg-cy/15 text-cy ring-1 ring-cy/40' : 'text-fg-mute hover:text-fg')}>{label}</button>
            ))}
          </nav>
          <button onClick={health.recheck} title="Re-check API health" className="flex items-center gap-2 rounded-full border border-ink-600 bg-ink-900 px-3 py-1.5 text-xs transition-colors hover:border-ink-500">
            {loading ? <Spinner size={12} /> : <Dot color={ok ? C.teal : C.red} pulse={ok} />}
            <span className="text-fg-mute">{loading ? 'Checking API…' : ok ? 'API online' : 'API offline'}</span>
            {ok && <span className="num text-fg hidden md:inline">{health.data?.model_version}</span>}
          </button>
        </div>
      </header>
      <main key={route} className="page-in mx-auto max-w-[1440px] px-5 py-6">
        {route === 'ops' ? <Operations health={health} /> : <Engineer health={health} />}
      </main>
    </div>
  );
}
