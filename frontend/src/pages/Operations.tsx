import { useEffect, useMemo, useState, type FormEvent } from 'react';
import type { Health } from '../App';
import { api, ApiError } from '../lib/api';
import { LEVELS, REF, RISK, readingFlags, riskLevel, type RiskLevel } from '../lib/risk';
import { fmtTime, pct } from '../lib/stats';
import { ID_RE, suggestId, useStore } from '../lib/store';
import { MACHINE_TYPES, SENSORS, type Machine, type MachineType, type PredictInput, type PredictionRecord, type SensorKey } from '../types';
import { Badge, Btn, C, Card, Donut, Dot, Empty, Gauge, Kpi, LineChart, Skeleton, Tabs, Title, cx, vars } from '../components/ui';

const TYPE_NAME: Record<MachineType, string> = { L: 'Low quality', M: 'Medium quality', H: 'High quality' };

export default function Operations({ health }: { health: Health }) {
  const { machines, latestBy } = useStore();
  const [sel, setSel] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const selected = machines.find((m) => m.id === sel) ?? null;
  useEffect(() => { if (sel && !machines.some((m) => m.id === sel)) setSel(null); }, [machines, sel]);

  const ranked = useMemo(() => [...machines].sort((a, b) => (latestBy.get(b.id)?.probability ?? -1) - (latestBy.get(a.id)?.probability ?? -1)), [machines, latestBy]);

  return (
    <div className="grid gap-5 lg:grid-cols-[310px_minmax(0,1fr)]">
      <aside className="space-y-3 lg:sticky lg:top-[84px] lg:self-start">
        <Card className="p-4">
          <Title eyebrow="Machine registry" title={`${machines.length} machine${machines.length === 1 ? '' : 's'}`} right={<Btn variant="ghost" className="!py-1 !px-3 text-xs" onClick={() => setAdding((a) => !a)}>{adding ? 'Close' : '+ Register'}</Btn>} />
          {adding && <AddMachine onDone={(id) => { setAdding(false); setSel(id); }} />}
          {machines.length === 0 && !adding && <Empty title="No machines registered" body="Register a machine with a unique ID and its type (L/M/H) to start assessing it." />}
          <ul className="space-y-1.5 max-h-[60vh] overflow-auto pr-1">
            {ranked.map((m, i) => {
              const r = latestBy.get(m.id), lvl = r ? riskLevel(r.probability, r.threshold) : null;
              return (
                <li key={m.id} className="fade-in" style={vars({ '--d': i * 40 + 'ms' })}>
                  <button onClick={() => setSel(m.id)} className={cx('w-full rounded-xl border px-3 py-2.5 text-left transition-all duration-200', sel === m.id ? 'border-cy/50 bg-cy/[.07]' : 'border-ink-600 bg-ink-900/60 hover:border-ink-500 hover:bg-ink-800')}>
                    <div className="flex items-center gap-2"><Dot color={lvl ? RISK[lvl].color : C.dim} /><span className="num text-sm font-medium truncate">{m.id}</span><Badge color={C.cyan} className="ml-auto">{m.type}</Badge></div>
                    <div className="mt-1 flex justify-between text-xs text-fg-dim"><span className="truncate">{m.label || TYPE_NAME[m.type]}</span><span className="num" style={{ color: lvl ? RISK[lvl].color : undefined }}>{r ? pct(r.probability) : 'No assessment'}</span></div>
                  </button>
                </li>
              );
            })}
          </ul>
        </Card>
      </aside>
      <div key={sel ?? 'fleet'} className="page-in min-w-0">
        {selected ? <Workspace machine={selected} health={health} onBack={() => setSel(null)} /> : <Fleet ranked={ranked} onSelect={setSel} onAdd={() => setAdding(true)} />}
      </div>
    </div>
  );
}

function AddMachine({ onDone }: { onDone: (id: string) => void }) {
  const { machines, addMachine } = useStore();
  const [type, setType] = useState<MachineType>('L');
  const [id, setId] = useState(''), [label, setLabel] = useState(''), [err, setErr] = useState('');
  const suggested = useMemo(() => suggestId(machines, type), [machines, type]);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const mid = id.trim() || suggested;
    const e2 = addMachine(mid, type, label);
    if (e2) setErr(e2); else onDone(mid);
  };
  return (
    <form onSubmit={submit} className="mb-4 space-y-3 rounded-xl border border-ink-600 bg-ink-900/70 p-3 page-in">
      <div><div className="eyebrow mb-1.5">Machine type</div>
        <div className="grid grid-cols-3 gap-1.5">{MACHINE_TYPES.map((t) => <button type="button" key={t} onClick={() => setType(t)} className={cx('rounded-lg border py-1.5 text-sm font-semibold transition-all', type === t ? 'border-cy/60 bg-cy/10 text-cy' : 'border-ink-600 text-fg-mute hover:border-ink-500')}>{t}</button>)}</div></div>
      <div><label className="eyebrow mb-1.5 block">Unique machine ID</label>
        <input className={cx('input', err && 'bad')} value={id} placeholder={suggested} maxLength={24} onChange={(e) => { setId(e.target.value); setErr(''); }} aria-invalid={!!err} /></div>
      <div><label className="eyebrow mb-1.5 block">Label (optional)</label><input className="input !font-sans" value={label} maxLength={40} placeholder="e.g. Line 2 — lathe" onChange={(e) => setLabel(e.target.value)} /></div>
      {err && <p role="alert" className="text-xs text-rd">{err}</p>}
      {id && !ID_RE.test(id.trim()) && !err && <p className="text-xs text-am">2–24 chars: letters, digits, "-" or "_".</p>}
      <Btn type="submit" className="w-full">Register machine</Btn>
    </form>
  );
}

function Fleet({ ranked, onSelect, onAdd }: { ranked: Machine[]; onSelect: (id: string) => void; onAdd: () => void }) {
  const { latestBy, predictions } = useStore();
  const assessed = ranked.filter((m) => latestBy.has(m.id));
  const counts = LEVELS.map((l) => assessed.filter((m) => { const r = latestBy.get(m.id)!; return riskLevel(r.probability, r.threshold) === l; }).length);
  const flagged = assessed.filter((m) => latestBy.get(m.id)!.prediction === 1).length;
  const attention = assessed.filter((m) => { const r = latestBy.get(m.id)!; return riskLevel(r.probability, r.threshold) !== 'low'; });
  const maxP = assessed.length ? Math.max(...assessed.map((m) => latestBy.get(m.id)!.probability)) : 0;

  if (!ranked.length) return <Card className="p-6"><Empty title="Fleet overview is empty" body="Nothing is shown until you register machines and run assessments — FORGE does not invent fleet data." action={<Btn onClick={onAdd}>Register first machine</Btn>} /></Card>;
  return (
    <div className="space-y-5">
      <div><div className="eyebrow">Operations</div><h1 className="text-2xl font-semibold tracking-tight">Fleet overview</h1></div>
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Kpi label="Registered machines" value={ranked.length} accent={C.cyan} hint={`${assessed.length} assessed`} />
        <Kpi label="Flagged for failure" value={flagged} accent={C.red} delay={80} hint="Latest prediction = 1" />
        <Kpi label="Needs attention" value={attention.length} accent={C.amber} delay={160} hint="Watch level or above" />
        <Kpi label="Highest probability" value={maxP * 100} decimals={1} suffix="%" accent={C.teal} delay={240} hint={`${predictions.length} stored assessments`} />
      </div>
      <div className="grid gap-5 xl:grid-cols-5">
        <Card className="p-5 xl:col-span-3">
          <Title eyebrow="Priority queue" title="Machines requiring attention" />
          {attention.length === 0 ? <Empty title={assessed.length ? 'No machine above the watch level' : 'No assessments yet'} body={assessed.length ? 'All assessed machines are currently in the low band.' : 'Open a machine and run a prediction to populate the queue.'} /> : (
            <ol className="space-y-2">
              {attention.map((m, i) => { const r = latestBy.get(m.id)!, l = riskLevel(r.probability, r.threshold); return (
                <li key={m.id} className="fade-in" style={vars({ '--d': i * 60 + 'ms' })}>
                  <button onClick={() => onSelect(m.id)} className="group flex w-full items-center gap-4 rounded-xl border border-ink-600 bg-ink-900/60 px-4 py-3 text-left transition-all hover:border-ink-500 hover:bg-ink-800">
                    <span className="num w-5 text-fg-dim">{i + 1}</span>
                    <div className="min-w-0"><div className="num font-medium">{m.id} <span className="text-fg-dim">· Type {m.type}</span></div><div className="text-xs text-fg-dim">Assessed {fmtTime(r.at)}</div></div>
                    <div className="ml-auto flex items-center gap-3"><span className="num text-lg font-semibold" style={{ color: RISK[l].color }}>{pct(r.probability)}</span><Badge color={RISK[l].color}>{RISK[l].label}</Badge><span className="text-fg-dim transition-transform group-hover:translate-x-1">→</span></div>
                  </button>
                </li>); })}
            </ol>)}
        </Card>
        <div className="space-y-5 xl:col-span-2">
          <Card className="p-5"><Title eyebrow="Latest assessment" title="Risk distribution" />
            {assessed.length ? <Donut sub="assessed" data={LEVELS.map((l, i) => ({ label: RISK[l].label, value: counts[i], color: RISK[l].color }))} /> : <Empty title="Nothing assessed" body="Distribution appears after the first prediction." />}</Card>
          <Card className="p-5"><Title eyebrow="Registry" title="Machine types" />
            <Donut sub="machines" data={MACHINE_TYPES.map((t, i) => ({ label: `Type ${t}`, value: ranked.filter((m) => m.type === t).length, color: [C.cyan, C.teal, C.amber][i] }))} /></Card>
        </div>
      </div>
    </div>
  );
}

type Fields = Record<SensorKey, string>;
const toFields = (r?: PredictionRecord): Fields => Object.fromEntries(SENSORS.map((s) => [s.key, r ? String(r.input[s.key]) : ''])) as Fields;

function Workspace({ machine, health, onBack }: { machine: Machine; health: Health; onBack: () => void }) {
  const { predictions, latestBy, addPrediction, removeMachine, clearHistory } = useStore();
  const history = useMemo(() => predictions.filter((p) => p.machineId === machine.id), [predictions, machine.id]);
  const latest = latestBy.get(machine.id);
  const [f, setF] = useState<Fields>(() => toFields(latest));
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const [confirm, setConfirm] = useState<'rm' | 'clr' | null>(null);
  const [tab, setTab] = useState<SensorKey | 'prob'>('prob');

  const parsed = SENSORS.map((s) => { const raw = f[s.key].trim(); const n = Number(raw); return { s, raw, n, error: raw === '' ? 'Required' : !Number.isFinite(n) ? 'Enter a finite number' : null }; });
  const invalid = parsed.some((p) => p.error);

  const run = async (e: FormEvent) => {
    e.preventDefault(); setTouched(true); setErr(null);
    if (invalid) return;
    const input = { ...Object.fromEntries(parsed.map((p) => [p.s.key, p.n])), Type: machine.type } as PredictInput;
    setBusy(true);
    try {
      const r = await api.predict(input);
      addPrediction({ id: r.prediction_id, machineId: machine.id, at: new Date().toISOString(), input, probability: r.failure_probability, prediction: r.prediction, threshold: r.threshold, modelVersion: r.model_version });
      health.recheck();
    } catch (x) { setErr(x instanceof ApiError ? x : new ApiError('Unexpected error.', 'server')); }
    finally { setBusy(false); }
  };

  const lvl: RiskLevel | null = latest ? riskLevel(latest.probability, latest.threshold) : null;
  const flags = latest ? readingFlags(latest.input) : [];
  const chron = [...history].reverse().slice(-40);
  const series = tab === 'prob' ? chron.map((h) => h.probability * 100) : chron.map((h) => h.input[tab]);
  const sensor = SENSORS.find((s) => s.key === tab);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <Btn variant="ghost" className="!py-1.5 text-xs" onClick={onBack}>← Fleet</Btn>
        <div><div className="eyebrow">Machine {TYPE_NAME[machine.type]}</div><h1 className="num text-2xl font-semibold tracking-tight">{machine.id}</h1></div>
        <Badge className="mt-4">Type {machine.type}</Badge>{machine.label && <span className="mt-4 text-sm text-fg-mute">{machine.label}</span>}
        <div className="ml-auto mt-3">{confirm === 'rm' ? <span className="flex items-center gap-2 text-xs"><span className="text-fg-mute">Delete machine and its history?</span><Btn variant="danger" className="!py-1" onClick={() => removeMachine(machine.id)}>Delete</Btn><Btn variant="ghost" className="!py-1" onClick={() => setConfirm(null)}>Cancel</Btn></span> : <Btn variant="danger" className="!py-1.5 text-xs" onClick={() => setConfirm('rm')}>Remove machine</Btn>}</div>
      </div>

      <div className="grid gap-5 xl:grid-cols-5">
        <Card className="p-5 xl:col-span-3">
          <Title eyebrow="Sensor input" title="Enter current readings" right={<button type="button" className="text-xs text-cy hover:underline" onClick={() => setF(Object.fromEntries(SENSORS.map((s) => [s.key, String(REF.features[s.key].p50)])) as Fields)}>Use reference medians</button>} />
          <form onSubmit={run} noValidate className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              {parsed.map(({ s, error, n, raw }) => {
                const rf = REF.features[s.key], out = !error && (n < rf.min || n > rf.max);
                return (
                  <div key={s.key}>
                    <label className="mb-1.5 flex justify-between text-sm" htmlFor={s.key}><span>{s.short} <span className="text-fg-dim">[{s.unit}]</span></span><span className="num text-[11px] text-fg-dim">ref {rf.p05}–{rf.p95}</span></label>
                    <input id={s.key} type="number" inputMode="decimal" step="any" className={cx('input', touched && error && 'bad')} value={f[s.key]} onChange={(e) => setF({ ...f, [s.key]: e.target.value })} aria-invalid={touched && !!error} />
                    <p className={cx('mt-1 text-[11px] min-h-[14px]', touched && error ? 'text-rd' : 'text-am')}>{touched && error ? error : out && raw ? `Outside reference range ${rf.min}–${rf.max}` : ''}</p>
                  </div>);
              })}
            </div>
            {err && (
              <div role="alert" className="rounded-xl border border-rd/40 bg-rd/[.07] p-3 text-sm page-in">
                <div className="font-semibold text-rd">{err.kind === 'network' ? 'Prediction API unreachable' : err.kind === 'validation' ? 'Rejected by the API' : err.kind === 'contract' ? 'Unexpected API response' : 'Prediction failed'}</div>
                <p className="text-fg-mute mt-0.5">{err.message}{err.kind === 'network' && ' Start the FastAPI backend (uvicorn) and check VITE_API_TARGET.'}</p>
              </div>)}
            <div className="flex items-center gap-3"><Btn type="submit" loading={busy}>{busy ? 'Running model…' : 'Run prediction'}</Btn><span className="text-xs text-fg-dim">Type {machine.type} is sent with the readings · POST /predict</span></div>
          </form>
        </Card>

        <Card className="p-5 xl:col-span-2">
          <Title eyebrow="Assessment" title="Failure risk" right={lvl && <Badge color={RISK[lvl].color}>{RISK[lvl].label}</Badge>} />
          {busy ? <div className="space-y-3"><Skeleton className="mx-auto h-[200px] w-[200px] !rounded-full" /><Skeleton className="h-4 w-3/4 mx-auto" /><Skeleton className="h-4 w-1/2 mx-auto" /></div>
            : latest && lvl ? (
              <div key={latest.id} className="page-in">
                <Gauge value={latest.probability} threshold={latest.threshold} color={RISK[lvl].color} />
                <div className="mt-2 grid grid-cols-3 gap-2 text-center">
                  <Mini k="Prediction" v={latest.prediction === 1 ? 'Failure' : 'No failure'} c={latest.prediction === 1 ? C.red : C.teal} />
                  <Mini k="Threshold" v={pct(latest.threshold, 0)} c={C.amber} />
                  <Mini k="Model" v={latest.modelVersion} />
                </div>
                <div className="mt-4 rounded-xl border border-ink-600 bg-ink-900/70 p-3 text-sm"><div className="eyebrow mb-1">Maintenance guidance</div><p className="text-fg-mute">{RISK[lvl].guidance}</p>
                  {flags.length > 0 && <ul className="mt-2 space-y-1 text-xs text-am">{flags.map((x) => <li key={x}>▲ {x}</li>)}<li className="text-fg-dim">Readings outside the reference range are worth verifying at the sensor.</li></ul>}</div>
                <div className="mt-3 text-[11px] text-fg-dim num truncate">ID {latest.id} · {fmtTime(latest.at)}</div>
              </div>)
              : <Empty title="No assessment yet" body="Enter the five sensor readings and run a prediction through the FastAPI model." />}
        </Card>
      </div>

      <Card className="p-5">
        <Title eyebrow="Recorded readings" title="Sensor & probability trends" right={<Tabs value={tab} onChange={setTab} items={[{ id: 'prob', label: 'Failure probability' }, ...SENSORS.map((s) => ({ id: s.key as SensorKey | 'prob', label: s.short }))]} />} />
        {chron.length < 2 ? <Empty title="At least two assessments needed" body="Trends are drawn only from readings you submit for this machine — nothing is simulated." /> : (
          <LineChart key={machine.id + tab + chron.length} values={series} labels={chron.map((h) => fmtTime(h.at))} color={tab === 'prob' ? (lvl ? RISK[lvl].color : C.cyan) : C.cyan}
            format={(n) => (tab === 'prob' ? n.toFixed(1) + '%' : n.toFixed(sensor && sensor.step < 1 ? 1 : 0))} threshold={tab === 'prob' && latest ? latest.threshold * 100 : undefined} />)}
      </Card>

      <Card className="p-5">
        <Title eyebrow="History" title={`Prediction history (${history.length})`} right={history.length > 0 && (confirm === 'clr' ? <span className="flex items-center gap-2 text-xs"><Btn variant="danger" className="!py-1" onClick={() => { clearHistory(machine.id); setConfirm(null); }}>Confirm clear</Btn><Btn variant="ghost" className="!py-1" onClick={() => setConfirm(null)}>Cancel</Btn></span> : <Btn variant="ghost" className="!py-1 text-xs" onClick={() => setConfirm('clr')}>Clear history</Btn>)} />
        {history.length === 0 ? <Empty title="No history" body="Every prediction you run is stored in this browser for this machine." /> : (
          <div className="overflow-x-auto"><table className="w-full text-sm">
            <thead><tr className="eyebrow text-left">{['Time', ...SENSORS.map((s) => s.short), 'Probability', 'Result'].map((h) => <th key={h} className="pb-2 pr-4 font-semibold whitespace-nowrap">{h}</th>)}</tr></thead>
            <tbody>{history.slice(0, 10).map((h) => (
              <tr key={h.id} className="border-t border-ink-600/70 transition-colors hover:bg-ink-800/60">
                <td className="py-2 pr-4 whitespace-nowrap text-fg-mute">{fmtTime(h.at)}</td>
                {SENSORS.map((s) => <td key={s.key} className="num py-2 pr-4">{h.input[s.key]}</td>)}
                <td className="num py-2 pr-4" style={{ color: RISK[riskLevel(h.probability, h.threshold)].color }}>{pct(h.probability)}</td>
                <td className="py-2"><Badge color={h.prediction ? C.red : C.teal}>{h.prediction ? 'Failure' : 'OK'}</Badge></td>
              </tr>))}</tbody>
          </table>{history.length > 10 && <p className="mt-2 text-xs text-fg-dim">Showing the latest 10 of {history.length}.</p>}</div>)}
      </Card>
    </div>
  );
}

const Mini = ({ k, v, c }: { k: string; v: string; c?: string }) => <div className="rounded-lg bg-ink-900/70 py-2 px-1"><div className="eyebrow !text-[9.5px]">{k}</div><div className="num mt-0.5 truncate text-[13px] font-semibold" style={{ color: c }}>{v}</div></div>;
