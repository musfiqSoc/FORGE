import { useMemo, useState, type ReactNode } from 'react';
import type { Health } from '../App';
import { REF, RISK, riskLevel } from '../lib/risk';
import { featureValues, fmtTime, liveHist, pct, psiColor, psiFor, psiStatus, psiType } from '../lib/stats';
import { useStore } from '../lib/store';
import { SENSORS, type SensorKey } from '../types';
import { Badge, BarList, Btn, C, Card, Columns, Donut, Dot, Empty, Kpi, Skeleton, Tabs, Title, cx, vars } from '../components/ui';

type CatId = 'service' | 'metrics' | 'confusion' | 'importance' | 'drift' | 'errors' | 'logs';
type Src = 'live' | 'local' | 'missing';
const SRC: Record<Src, { label: string; color: string }> = {
  live: { label: 'Live API', color: C.teal }, local: { label: 'Reference + local', color: C.cyan }, missing: { label: 'Artifact not provided', color: C.dim },
};
const CATS: { id: CatId; title: string; src: Src; blurb: string }[] = [
  { id: 'service', title: 'Model & Service', src: 'live', blurb: 'Availability, version, endpoint and validation contract.' },
  { id: 'metrics', title: 'Evaluation Metrics', src: 'missing', blurb: 'Precision, Recall, F1, PR-AUC, ROC-AUC.' },
  { id: 'confusion', title: 'Confusion Matrix', src: 'missing', blurb: 'Historical TP / FP / FN / TN counts.' },
  { id: 'importance', title: 'Feature Importance & SHAP', src: 'missing', blurb: 'Global importance and SHAP attributions.' },
  { id: 'drift', title: 'Data Drift & PSI', src: 'local', blurb: 'Reference baseline vs inputs submitted in this browser.' },
  { id: 'errors', title: 'FP / FN Analysis', src: 'missing', blurb: 'Error breakdown against ground truth.' },
  { id: 'logs', title: 'Prediction Logs', src: 'local', blurb: 'Predictions recorded by this frontend.' },
];

export default function Engineer({ health }: { health: Health }) {
  const [cat, setCat] = useState<CatId | null>(null);
  const meta = CATS.find((c) => c.id === cat);
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <button className={cx('transition-colors', cat ? 'text-fg-mute hover:text-cy' : 'text-fg font-semibold')} onClick={() => setCat(null)}>Engineering overview</button>
        {cat && <><span className="text-fg-dim">/</span><span className="text-fg-mute">Analysis</span><span className="text-fg-dim">/</span><span className="font-semibold">{meta?.title}</span></>}
        {cat && <Btn variant="ghost" className="ml-auto !py-1 text-xs" onClick={() => setCat(null)}>← Back to overview</Btn>}
      </div>
      <div key={cat ?? 'overview'} className="page-in">
        {!cat ? <Overview health={health} onOpen={setCat} /> : (
          <div className="space-y-5">
            <div><div className="eyebrow">Detailed analysis</div><h1 className="text-2xl font-semibold tracking-tight">{meta?.title}</h1><div className="mt-2"><Badge color={SRC[meta!.src].color}>{SRC[meta!.src].label}</Badge></div></div>
            {cat === 'service' && <Service health={health} />}
            {cat === 'metrics' && <Missing needs="An evaluation report (e.g. metrics JSON/CSV exported from the training notebook) for the random_forest_baseline model." slots={['Precision', 'Recall', 'F1', 'PR-AUC', 'ROC-AUC']} />}
            {cat === 'confusion' && <Missing needs="Test-set predictions with ground-truth labels, or a saved confusion matrix at the 0.23 operating point." matrix />}
            {cat === 'importance' && <Missing needs="Feature importances from the fitted model and SHAP values computed on a held-out sample. The browser cannot read the .joblib model." />}
            {cat === 'errors' && <Missing needs="Labelled predictions (ground truth + predicted class) so false positives and false negatives can be listed and profiled." />}
            {cat === 'drift' && <Drift />}
            {cat === 'logs' && <Logs />}
          </div>)}
      </div>
    </div>
  );
}

function Overview({ health, onOpen }: { health: Health; onOpen: (c: CatId) => void }) {
  const { predictions } = useStore();
  const thr = predictions[0]?.threshold;
  const flagged = predictions.filter((p) => p.prediction === 1).length;
  const bins = Array.from({ length: 10 }, (_, i) => predictions.filter((p) => Math.min(9, Math.floor(p.probability * 10)) === i).length);
  const t = REF.type;
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Card hover className="p-4 overflow-hidden fade-in">
          <div className="absolute inset-x-0 top-0 h-[2px]" style={{ background: `linear-gradient(90deg,transparent,${health.state === 'down' ? C.red : C.teal},transparent)` }} />
          <div className="eyebrow">Model availability</div>
          {health.state === 'loading' ? <Skeleton className="mt-3 h-8 w-28" /> : <div className="mt-1.5 flex items-center gap-2 text-[22px] font-semibold"><Dot color={health.state === 'ok' ? C.teal : C.red} pulse={health.state === 'ok'} />{health.state === 'ok' ? 'Available' : 'Unavailable'}</div>}
          <div className="num mt-2 text-xs text-fg-dim truncate">{health.state === 'ok' ? `status: ${health.data?.status}` : health.error ?? 'checking…'}</div>
        </Card>
        <Kpi label="Model version" value={health.data?.model_version ?? '—'} accent={C.cyan} delay={80} hint="From GET /health" />
        <Kpi label="Decision threshold" value={thr !== undefined ? thr * 100 : '—'} decimals={0} suffix={thr !== undefined ? '%' : ''} accent={C.amber} delay={160} hint={thr !== undefined ? 'From latest POST /predict' : 'Reported after the first prediction'} />
        <Kpi label="Local prediction log" value={predictions.length} accent={C.teal} delay={240} hint={`${flagged} flagged as failure`} />
      </div>

      <div className="grid gap-5 xl:grid-cols-5">
        <Card className="p-5 xl:col-span-3">
          <Title eyebrow="Monitoring reference data" title="Baseline composition" right={<Badge color={C.cyan}>{REF.source} · {REF.rows.toLocaleString()} rows</Badge>} />
          <div className="grid gap-6 sm:grid-cols-2">
            <Donut sub="rows" center={REF.rows.toLocaleString()} data={[{ label: 'Type L', value: t.L, color: C.cyan }, { label: 'Type M', value: t.M, color: C.teal }, { label: 'Type H', value: t.H, color: C.amber }]} />
            <BarList format={(n) => n.toFixed(1)} items={SENSORS.map((s) => ({ label: s.short, value: REF.features[s.key].mean, color: C.cyan, note: s.unit }))} max={Math.max(...SENSORS.map((s) => REF.features[s.key].mean))} />
          </div>
          <p className="mt-4 text-xs text-fg-dim">Bars show reference means per feature. This is monitoring baseline data, not model evaluation output.</p>
        </Card>
        <Card className="p-5 xl:col-span-2">
          <Title eyebrow="Local prediction log" title="Probability distribution" />
          {predictions.length ? <><Columns bars={bins.map((b, i) => ({ label: `${i * 10}%`, a: b, tip: `${i * 10}–${i * 10 + 10}%: ${b}` }))} /><p className="mt-3 text-xs text-fg-dim">{predictions.length} predictions submitted through this frontend, in 10-point probability bins.</p></> : <Empty title="No predictions logged" body="Run predictions from the Operations dashboard to populate this view." />}
        </Card>
      </div>

      <div>
        <div className="eyebrow mb-3">Analysis categories — select one for detailed analysis</div>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {CATS.map((c, i) => (
            <button key={c.id} onClick={() => onOpen(c.id)} className="text-left fade-in" style={vars({ '--d': i * 60 + 'ms' })}>
              <Card hover className="h-full p-4">
                <Badge color={SRC[c.src].color}>{SRC[c.src].label}</Badge>
                <div className="mt-3 font-semibold">{c.title}</div><p className="mt-1 text-sm text-fg-mute">{c.blurb}</p>
                <div className="mt-3 text-xs text-cy">Open analysis →</div>
              </Card>
            </button>))}
        </div>
      </div>
    </div>
  );
}

function Service({ health }: { health: Health }) {
  const { predictions } = useStore();
  const last = predictions[0];
  const rows: [string, string, string][] = [['GET', '/health', 'Returns status and model_version.'], ['POST', '/predict', 'Returns prediction_id, prediction, failure_probability, threshold, model_version; logs server-side.']];
  return (
    <div className="grid gap-5 xl:grid-cols-2">
      <Card className="p-5"><Title eyebrow="Live check" title="Service status" right={<Btn variant="ghost" className="!py-1 text-xs" loading={health.state === 'loading'} onClick={health.recheck}>Re-check</Btn>} />
        {health.state === 'loading' ? <div className="space-y-3"><Skeleton className="h-5 w-1/2" /><Skeleton className="h-5 w-2/3" /></div> :
          <dl className="grid grid-cols-[130px_1fr] gap-y-3 text-sm">
            <dt className="text-fg-dim">Availability</dt><dd className="flex items-center gap-2"><Dot color={health.state === 'ok' ? C.teal : C.red} />{health.state === 'ok' ? 'Healthy' : 'Unreachable'}</dd>
            <dt className="text-fg-dim">Model version</dt><dd className="num">{health.data?.model_version ?? '—'}</dd>
            <dt className="text-fg-dim">Threshold</dt><dd className="num">{last ? `${last.threshold} (from /predict)` : 'Reported by /predict only'}</dd>
            <dt className="text-fg-dim">Last checked</dt><dd className="num">{health.checkedAt ? new Date(health.checkedAt).toLocaleTimeString() : '—'}</dd>
            {health.error && <><dt className="text-fg-dim">Error</dt><dd className="text-rd">{health.error}</dd></>}
          </dl>}
      </Card>
      <Card className="p-5"><Title eyebrow="From main.py" title="Endpoints" />
        <ul className="space-y-3">{rows.map(([m, p, d]) => <li key={p} className="flex gap-3 text-sm"><Badge color={m === 'GET' ? C.teal : C.amber}>{m}</Badge><div><div className="num">{p}</div><div className="text-fg-mute">{d}</div></div></li>)}</ul>
        <p className="mt-4 text-xs text-fg-dim">The backend returns no metrics, importances or logs over HTTP; the frontend never invents them.</p>
      </Card>
      <Card className="p-5 xl:col-span-2"><Title eyebrow="Validation rules" title="Request contract for POST /predict" />
        <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr className="eyebrow text-left"><th className="pb-2 pr-4">Feature key</th><th className="pb-2 pr-4">Type</th><th className="pb-2 pr-4">Ref range (min–max)</th><th className="pb-2">Ref P5–P95</th></tr></thead>
          <tbody>{SENSORS.map((s) => { const f = REF.features[s.key]; return <tr key={s.key} className="border-t border-ink-600/70"><td className="num py-2 pr-4">{s.key}</td><td className="py-2 pr-4 text-fg-mute">finite number</td><td className="num py-2 pr-4">{f.min} – {f.max}</td><td className="num py-2">{f.p05} – {f.p95}</td></tr>; })}
            <tr className="border-t border-ink-600/70"><td className="num py-2 pr-4">Type</td><td className="py-2 pr-4 text-fg-mute">"L" | "M" | "H"</td><td className="py-2 pr-4 text-fg-mute" colSpan={2}>Exact key set required — missing or extra keys return 422.</td></tr></tbody></table></div>
        <div className="mt-4 grid gap-2 text-xs text-fg-dim sm:grid-cols-3">{['artifacts/models/random_forest_baseline.joblib', 'artifacts/preprocessors/tree_preprocessor.joblib', 'reports/monitoring/prediction_logs.jsonl'].map((p) => <div key={p} className="num rounded-lg bg-ink-900/70 px-3 py-2 truncate" title={p}>{p}</div>)}</div>
      </Card>
    </div>
  );
}

function Missing({ needs, slots, matrix }: { needs: string; slots?: string[]; matrix?: boolean }) {
  return (
    <Card className="p-6">
      {slots && <div className="mb-5 grid grid-cols-2 gap-3 sm:grid-cols-5">{slots.map((s) => <div key={s} className="rounded-xl border border-dashed border-ink-500 p-4"><div className="eyebrow">{s}</div><div className="num mt-2 text-2xl text-fg-dim">—</div></div>)}</div>}
      {matrix && <div className="mx-auto mb-5 grid max-w-xs grid-cols-2 gap-2">{['TN', 'FP', 'FN', 'TP'].map((k) => <div key={k} className="rounded-xl border border-dashed border-ink-500 py-6 text-center"><div className="eyebrow">{k}</div><div className="num mt-1 text-xl text-fg-dim">—</div></div>)}</div>}
      <Empty title="Not available in the provided artifacts" body={<>Only <span className="num">main.py</span>, <span className="num">test_api.py</span> and <span className="num">reference_data.csv</span> were supplied, and none contain this result. <br />{needs}</>} />
    </Card>
  );
}

function Drift() {
  const { predictions } = useStore();
  const [feat, setFeat] = useState<SensorKey>(SENSORS[0].key);
  const n = predictions.length, enough = n >= 30;
  const rows = useMemo(() => [
    ...SENSORS.map((s) => ({ name: s.short, v: psiFor(s.key, featureValues(predictions, s.key)) })), { name: 'Machine type', v: psiType(predictions) },
  ], [predictions]);
  const f = REF.features[feat];
  const live = liveHist(feat, featureValues(predictions, feat));
  const tot = f.hist.counts.reduce((a, b) => a + b, 0);
  const w = (f.hist.max - f.hist.min) / f.hist.counts.length;
  return (
    <div className="space-y-5">
      <Card className="p-4 text-sm text-fg-mute"><span className="font-semibold text-fg">Comparison basis:</span> the <span className="num">{REF.source}</span> reference ({REF.rows.toLocaleString()} rows, decile bins) against the <span className="num">{n}</span> inputs submitted through this browser. It is not a production traffic comparison, and it is separate from historical model evaluation.</Card>
      {n === 0 ? <Card className="p-6"><Empty title="No local inputs to compare" body="PSI needs submitted predictions. Run assessments from the Operations dashboard." /></Card> : (
        <>
          {!enough && <div className="rounded-xl border border-am/40 bg-am/[.07] px-4 py-3 text-sm text-am">Only {n} of 30 recommended samples — PSI values are indicative and noisy at this size.</div>}
          <div className="grid gap-5 xl:grid-cols-2">
            <Card className="p-5"><Title eyebrow="Population Stability Index" title="Per-feature PSI" />
              <BarList max={0.5} format={(x) => x.toFixed(3)} items={rows.map((r) => ({ label: r.name, value: r.v ?? 0, color: psiColor(r.v ?? 0), note: psiStatus(r.v ?? 0) }))} />
              <p className="mt-4 text-xs text-fg-dim">Convention: &lt; 0.10 stable · 0.10–0.25 moderate · &gt; 0.25 significant. Bar scale is capped at 0.5.</p></Card>
            <Card className="p-5"><Title eyebrow="Distribution" title="Reference vs submitted" right={<Tabs value={feat} onChange={setFeat} items={SENSORS.map((s) => ({ id: s.key as SensorKey, label: s.short }))} />} />
              <Columns key={feat} bars={f.hist.counts.map((c, i) => ({ label: (f.hist.min + i * w).toFixed(feat.includes('speed') ? 0 : 1), a: c / tot, b: live[i], tip: `${(f.hist.min + i * w).toFixed(1)}: ref ${pct(c / tot)}, live ${pct(live[i])}` }))} />
              <div className="mt-3 flex gap-4 text-xs text-fg-mute"><span className="flex items-center gap-1.5"><Dot color={C.cyan} />Reference</span><span className="flex items-center gap-1.5"><Dot color={C.amber} />Submitted ({n})</span></div></Card>
          </div>
        </>)}
      <Card className="p-5"><Title eyebrow="Reference statistics" title="Baseline summary" />
        <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr className="eyebrow text-left">{['Feature', 'Mean', 'Std', 'P5', 'Median', 'P95', 'Min', 'Max'].map((h) => <th key={h} className="pb-2 pr-4">{h}</th>)}</tr></thead>
          <tbody>{SENSORS.map((s) => { const x = REF.features[s.key]; return <tr key={s.key} className="border-t border-ink-600/70"><td className="py-2 pr-4">{s.short}</td>{[x.mean, x.std, x.p05, x.p50, x.p95, x.min, x.max].map((v, i) => <td key={i} className="num py-2 pr-4">{v}</td>)}</tr>; })}</tbody></table></div></Card>
    </div>
  );
}

function Logs() {
  const { predictions, machines } = useStore();
  const [m, setM] = useState('all'), [page, setPage] = useState(0);
  const list = m === 'all' ? predictions : predictions.filter((p) => p.machineId === m), per = 12, pages = Math.max(1, Math.ceil(list.length / per));
  const cur = Math.min(page, pages - 1);
  const th = (c: ReactNode) => <th className="pb-2 pr-4 font-semibold whitespace-nowrap">{c}</th>;
  return (
    <Card className="p-5">
      <Title eyebrow="Browser-recorded" title={`Prediction logs (${list.length})`} right={<select aria-label="Filter machine" className="input !w-auto !py-1.5 !font-sans text-xs" value={m} onChange={(e) => { setM(e.target.value); setPage(0); }}><option value="all">All machines</option>{machines.map((x) => <option key={x.id} value={x.id}>{x.id}</option>)}</select>} />
      <p className="mb-4 text-xs text-fg-dim">The backend writes its own <span className="num">prediction_logs.jsonl</span> but exposes no endpoint to read it, so this table lists predictions made through this frontend.</p>
      {list.length === 0 ? <Empty title="No logged predictions" body="Predictions appear here as soon as they are run." /> : (
        <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr className="eyebrow text-left">{th('Time')}{th('Machine')}{th('Type')}{SENSORS.map((s) => th(s.short))}{th('Prob.')}{th('Level')}{th('Version')}{th('Prediction ID')}</tr></thead>
          <tbody>{list.slice(cur * per, cur * per + per).map((p) => { const l = riskLevel(p.probability, p.threshold); return (
            <tr key={p.id} className="border-t border-ink-600/70 transition-colors hover:bg-ink-800/60">
              <td className="py-2 pr-4 whitespace-nowrap text-fg-mute">{fmtTime(p.at)}</td><td className="num py-2 pr-4">{p.machineId}</td><td className="py-2 pr-4">{p.input.Type}</td>
              {SENSORS.map((s) => <td key={s.key} className="num py-2 pr-4">{p.input[s.key]}</td>)}
              <td className="num py-2 pr-4" style={{ color: RISK[l].color }}>{pct(p.probability, 2)}</td><td className="py-2 pr-4"><Badge color={RISK[l].color}>{RISK[l].label}</Badge></td>
              <td className="num py-2 pr-4 text-fg-mute">{p.modelVersion}</td><td className="num py-2 text-fg-dim" title={p.id}>{p.id.slice(0, 8)}…</td></tr>); })}</tbody></table></div>)}
      {pages > 1 && <div className="mt-4 flex items-center justify-end gap-3 text-xs"><Btn variant="ghost" className="!py-1" disabled={cur === 0} onClick={() => setPage(cur - 1)}>Prev</Btn><span className="num text-fg-mute">{cur + 1} / {pages}</span><Btn variant="ghost" className="!py-1" disabled={cur >= pages - 1} onClick={() => setPage(cur + 1)}>Next</Btn></div>}
    </Card>
  );
}
