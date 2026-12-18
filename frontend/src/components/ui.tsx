import { useId, useRef, useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from 'react';
import { useCountUp, useWidth } from '../lib/hooks';

export const C = { cyan: '#22d3ee', teal: '#2dd4bf', amber: '#f5b84a', red: '#f0605d', dim: '#64748a', track: '#1a222c', grid: '#212a35' };
export const cx = (...a: (string | false | null | undefined)[]) => a.filter(Boolean).join(' ');
export const vars = (o: Record<string, string | number>) => o as CSSProperties;

export function Card({ className, hover, children, style }: { className?: string; hover?: boolean; children: ReactNode; style?: CSSProperties }) {
  return <section style={style} className={cx('card', hover && 'hov', className)}>{children}</section>;
}
export const Title = ({ eyebrow, title, right }: { eyebrow?: string; title: string; right?: ReactNode }) => (
  <div className="flex items-end justify-between gap-3 mb-4">
    <div>{eyebrow && <div className="eyebrow mb-1">{eyebrow}</div>}<h3 className="text-[15px] font-semibold tracking-tight">{title}</h3></div>{right}
  </div>
);

export function Spinner({ size = 14 }: { size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" className="spinner" fill="none"><circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity=".25" strokeWidth="3" /><path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" /></svg>;
}

export function Btn({ variant = 'primary', loading, children, className, disabled, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'primary' | 'ghost' | 'danger'; loading?: boolean }) {
  const v = {
    primary: 'bg-gradient-to-b from-cy to-[#14b8d0] text-ink-950 font-semibold shadow-[0_6px_20px_-8px_rgba(34,211,238,.7)] hover:brightness-110',
    ghost: 'border border-ink-600 text-fg hover:border-ink-500 hover:bg-ink-700',
    danger: 'border border-rd/40 text-rd hover:bg-rd/10',
  }[variant];
  return (
    <button {...p} disabled={disabled || loading} className={cx('inline-flex items-center justify-center gap-2 rounded-[10px] px-4 py-2 text-sm transition-all duration-200 active:scale-[.98] disabled:opacity-60 disabled:cursor-not-allowed', v, className)}>
      {loading && <Spinner />}{children}
    </button>
  );
}

export function Badge({ children, color = C.cyan, className }: { children: ReactNode; color?: string; className?: string }) {
  return <span className={cx('inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-wide', className)} style={{ color, background: color + '1f', boxShadow: `inset 0 0 0 1px ${color}40` }}>{children}</span>;
}
export const Dot = ({ color, pulse }: { color: string; pulse?: boolean }) => <span className={cx('inline-block h-2 w-2 rounded-full', pulse && 'pulse')} style={{ background: color, boxShadow: `0 0 8px ${color}` }} />;
export const Skeleton = ({ className }: { className?: string }) => <div className={cx('skel', className)} />;

export function Empty({ title, body, action }: { title: string; body: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center text-center rounded-xl border border-dashed border-ink-600 px-6 py-10">
      <div className="h-10 w-10 rounded-full border border-ink-500 grid place-items-center mb-3 text-fg-dim">∅</div>
      <div className="font-semibold text-sm">{title}</div>
      <p className="text-sm text-fg-mute mt-1 max-w-md">{body}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function Kpi({ label, value, decimals = 0, suffix = '', hint, accent = C.cyan, delay = 0 }: { label: string; value: number | string; decimals?: number; suffix?: string; hint?: string; accent?: string; delay?: number }) {
  const n = useCountUp(typeof value === 'number' ? value : 0);
  return (
    <Card hover className="p-4 overflow-hidden fade-in" style={vars({ '--d': delay + 'ms' })}>
      <div className="absolute inset-x-0 top-0 h-[2px]" style={{ background: `linear-gradient(90deg, transparent, ${accent}, transparent)` }} />
      <div className="absolute -right-8 -top-8 h-24 w-24 rounded-full blur-2xl opacity-20" style={{ background: accent }} />
      <div className="eyebrow">{label}</div>
      <div className="num text-[28px] font-semibold mt-1.5 leading-none">{typeof value === 'number' ? n.toFixed(decimals) : value}<span className="text-base text-fg-mute ml-1">{suffix}</span></div>
      {hint && <div className="text-xs text-fg-dim mt-2">{hint}</div>}
    </Card>
  );
}

export function Gauge({ value, threshold, color, size = 230, caption }: { value: number; threshold: number; color: string; size?: number; caption?: string }) {
  const v = Math.min(1, Math.max(0, value));
  const shown = useCountUp(v * 100, 1100);
  const ticks = Array.from({ length: 28 }, (_, i) => 135 + (270 * i) / 27);
  return (
    <div className="relative mx-auto" style={{ width: size, height: size }}>
      <svg viewBox="0 0 200 200" className="w-full h-full" role="img" aria-label={`Failure probability ${(v * 100).toFixed(1)} percent`}>
        {ticks.map((a) => <line key={a} x1="184" y1="100" x2="188" y2="100" stroke="#2c3745" strokeWidth="1.2" transform={`rotate(${a} 100 100)`} />)}
        <circle cx="100" cy="100" r="76" fill="none" stroke={C.track} strokeWidth="13" strokeLinecap="round" pathLength={100} strokeDasharray="75 100" transform="rotate(135 100 100)" />
        <circle className="gauge-arc" cx="100" cy="100" r="76" fill="none" stroke={color} strokeWidth="13" strokeLinecap="round" pathLength={100}
          strokeDasharray={`${Math.max(v * 75, 0.01)} 100`} transform="rotate(135 100 100)" style={{ filter: `drop-shadow(0 0 7px ${color}80)` }} />
        <g transform={`rotate(${135 + 270 * Math.min(threshold, 1)} 100 100)`}><line x1="56" y1="100" x2="68" y2="100" stroke={C.amber} strokeWidth="2.5" strokeLinecap="round" /></g>
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div><div className="num font-semibold leading-none" style={{ fontSize: size * 0.17 }}>{shown.toFixed(1)}<span className="text-fg-mute" style={{ fontSize: size * 0.08 }}>%</span></div>
          <div className="eyebrow mt-1.5">{caption ?? 'Failure probability'}</div></div>
      </div>
    </div>
  );
}

export interface Slice { label: string; value: number; color: string }
export function Donut({ data, size = 150, center, sub }: { data: Slice[]; size?: number; center?: string | number; sub?: string }) {
  const total = data.reduce((s, d) => s + d.value, 0);
  let acc = 0;
  return (
    <div className="flex items-center gap-5 flex-wrap">
      <div className="relative shrink-0" style={{ width: size, height: size }}>
        <svg viewBox="0 0 100 100" className="w-full h-full -rotate-90">
          <circle cx="50" cy="50" r="38" fill="none" stroke={C.track} strokeWidth="11" />
          {total > 0 && data.map((d, i) => {
            const len = (d.value / total) * 100, vis = Math.max(len - (data.filter((x) => x.value > 0).length > 1 ? 1.2 : 0), 0), off = -acc;
            acc += len;
            return d.value > 0 ? <circle key={d.label} className="seg" cx="50" cy="50" r="38" fill="none" stroke={d.color} strokeWidth="11" pathLength={100}
              strokeDasharray={`${vis} ${100 - vis}`} strokeDashoffset={off} style={vars({ '--d': i * 120 + 'ms' })} /> : null;
          })}
        </svg>
        <div className="absolute inset-0 grid place-items-center text-center"><div><div className="num text-2xl font-semibold leading-none">{center ?? total}</div>{sub && <div className="eyebrow mt-1">{sub}</div>}</div></div>
      </div>
      <ul className="space-y-1.5 text-sm min-w-[110px]">
        {data.map((d) => <li key={d.label} className="flex items-center gap-2"><Dot color={d.color} /><span className="text-fg-mute">{d.label}</span><span className="num ml-auto pl-3">{d.value}</span></li>)}
      </ul>
    </div>
  );
}

export function BarList({ items, max, format = (n: number) => String(n) }: { items: { label: string; value: number; color: string; note?: string }[]; max?: number; format?: (n: number) => string }) {
  const m = max ?? Math.max(...items.map((i) => i.value), 1e-9);
  return (
    <ul className="space-y-3">
      {items.map((it, i) => (
        <li key={it.label}>
          <div className="flex justify-between text-sm mb-1.5"><span className="text-fg-mute">{it.label}</span><span className="num">{format(it.value)}{it.note && <span className="text-fg-dim ml-2">{it.note}</span>}</span></div>
          <div className="h-2 rounded-full bg-ink-700 overflow-hidden"><div className="grow-x h-full rounded-full" style={vars({ width: `${Math.min(100, (it.value / m) * 100)}%`, background: it.color, '--d': i * 90 + 'ms' })} /></div>
        </li>
      ))}
    </ul>
  );
}

export function Columns({ bars, height = 150 }: { bars: { label: string; a: number; b?: number; tip?: string }[]; height?: number }) {
  const m = Math.max(...bars.flatMap((x) => [x.a, x.b ?? 0]), 1e-9);
  return (
    <div>
      <div className="flex items-end gap-[3px]" style={{ height }}>
        {bars.map((x, i) => (
          <div key={i} title={x.tip} className="flex-1 h-full flex items-end gap-px">
            <div className="grow-y flex-1 rounded-t-[3px]" style={vars({ height: `${(x.a / m) * 100}%`, background: 'linear-gradient(180deg,#22d3ee,#0e7490)', '--d': i * 25 + 'ms' })} />
            {x.b !== undefined && <div className="grow-y flex-1 rounded-t-[3px]" style={vars({ height: `${(x.b / m) * 100}%`, background: 'linear-gradient(180deg,#f5b84a,#b7791f)', '--d': i * 25 + 120 + 'ms' })} />}
          </div>
        ))}
      </div>
      <div className="flex justify-between mt-2 text-[11px] text-fg-dim num"><span>{bars[0]?.label}</span><span>{bars[bars.length - 1]?.label}</span></div>
    </div>
  );
}

export function LineChart({ values, labels, color = C.cyan, height = 230, format = (n: number) => n.toFixed(1), threshold }: { values: number[]; labels: string[]; color?: string; height?: number; format?: (n: number) => string; threshold?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const w = useWidth(ref);
  const [hover, setHover] = useState<number | null>(null);
  const gid = useId().replace(/:/g, '');
  const P = { l: 48, r: 16, t: 14, b: 26 };
  const all = threshold !== undefined ? [...values, threshold] : values;
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.12; lo -= pad; hi += pad;
  const n = values.length, iw = Math.max(w - P.l - P.r, 10), ih = height - P.t - P.b;
  const X = (i: number) => P.l + (n === 1 ? 0.5 : i / (n - 1)) * iw;
  const Y = (v: number) => P.t + (1 - (v - lo) / (hi - lo)) * ih;
  const line = values.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(' ');
  const area = `${line} L${X(n - 1).toFixed(1)} ${P.t + ih} L${X(0).toFixed(1)} ${P.t + ih} Z`;
  const ticks = [0, 1, 2, 3].map((k) => lo + ((hi - lo) * k) / 3);
  const move = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const fx = (e.clientX - r.left - P.l) / iw;
    setHover(Math.max(0, Math.min(n - 1, Math.round(fx * (n - 1)))));
  };
  return (
    <div ref={ref} className="relative w-full" style={{ height }}>
      {w > 0 && (
        <svg width={w} height={height} onMouseMove={move} onMouseLeave={() => setHover(null)}>
          <defs><linearGradient id={gid} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".32" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
          {ticks.map((t) => <g key={t}><line x1={P.l} x2={w - P.r} y1={Y(t)} y2={Y(t)} stroke={C.grid} strokeDasharray="2 5" /><text x={P.l - 8} y={Y(t) + 4} textAnchor="end" fontSize="10.5" fill={C.dim} className="num">{format(t)}</text></g>)}
          {threshold !== undefined && <g><line x1={P.l} x2={w - P.r} y1={Y(threshold)} y2={Y(threshold)} stroke={C.amber} strokeDasharray="5 4" strokeOpacity=".8" /><text x={w - P.r} y={Y(threshold) - 5} textAnchor="end" fontSize="10.5" fill={C.amber}>threshold</text></g>}
          {n > 1 && <path d={area} fill={`url(#${gid})`} className="fade-in" style={vars({ '--d': '500ms' })} />}
          {n > 1 && <path d={line} pathLength={1} className="draw" fill="none" stroke={color} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" style={{ filter: `drop-shadow(0 0 6px ${color}66)` }} />}
          {n <= 40 && values.map((v, i) => <circle key={i} cx={X(i)} cy={Y(v)} r={hover === i ? 5 : 3} fill="#0c1015" stroke={color} strokeWidth="2" className="pop" style={vars({ '--d': 300 + (i * 900) / n + 'ms' })} />)}
          <text x={P.l} y={height - 6} fontSize="10.5" fill={C.dim}>{labels[0]}</text>
          {n > 1 && <text x={w - P.r} y={height - 6} fontSize="10.5" fill={C.dim} textAnchor="end">{labels[n - 1]}</text>}
          {hover !== null && <line x1={X(hover)} x2={X(hover)} y1={P.t} y2={P.t + ih} stroke={color} strokeOpacity=".35" />}
        </svg>
      )}
      {hover !== null && w > 0 && (
        <div className="pointer-events-none absolute rounded-lg border border-ink-500 bg-ink-900/95 px-2.5 py-1.5 text-xs shadow-xl" style={{ left: Math.min(Math.max(X(hover) - 50, 0), w - 120), top: 0 }}>
          <div className="num font-semibold">{format(values[hover])}</div><div className="text-fg-dim">{labels[hover]}</div>
        </div>
      )}
    </div>
  );
}

export function Tabs<T extends string>({ items, value, onChange }: { items: { id: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="flex flex-wrap gap-1.5" role="tablist">
      {items.map((t) => (
        <button key={t.id} role="tab" aria-selected={value === t.id} onClick={() => onChange(t.id)}
          className={cx('rounded-full px-3 py-1 text-xs font-medium transition-all duration-200', value === t.id ? 'bg-cy/15 text-cy ring-1 ring-cy/40' : 'text-fg-mute hover:text-fg hover:bg-ink-700')}>{t.label}</button>
      ))}
    </div>
  );
}
