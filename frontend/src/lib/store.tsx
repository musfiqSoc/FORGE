import { createContext, useContext, useEffect, useMemo, useReducer, type ReactNode } from 'react';
import { MACHINE_TYPES, type Machine, type MachineType, type PredictionRecord } from '../types';

const MK = 'forge.v1.machines', PK = 'forge.v1.predictions', CAP = 2000;

function load<T>(key: string, ok: (x: unknown) => boolean): T[] {
  try {
    const v = JSON.parse(localStorage.getItem(key) ?? '[]');
    return Array.isArray(v) ? (v.filter(ok) as T[]) : [];
  } catch { return []; }
}
const isMachine = (x: unknown) => { const m = x as Machine; return !!m && typeof m.id === 'string' && MACHINE_TYPES.includes(m.type); };
const isPred = (x: unknown) => { const p = x as PredictionRecord; return !!p && typeof p.id === 'string' && typeof p.machineId === 'string' && typeof p.probability === 'number' && !!p.input; };

interface State { machines: Machine[]; predictions: PredictionRecord[] }
type Action =
  | { t: 'addMachine'; m: Machine }
  | { t: 'removeMachine'; id: string }
  | { t: 'addPrediction'; r: PredictionRecord }
  | { t: 'clear'; machineId?: string };

function reducer(s: State, a: Action): State {
  switch (a.t) {
    case 'addMachine': return { ...s, machines: [...s.machines, a.m] };
    case 'removeMachine': return { machines: s.machines.filter((m) => m.id !== a.id), predictions: s.predictions.filter((p) => p.machineId !== a.id) };
    case 'addPrediction': return { ...s, predictions: [a.r, ...s.predictions].slice(0, CAP) };
    case 'clear': return { ...s, predictions: a.machineId ? s.predictions.filter((p) => p.machineId !== a.machineId) : [] };
  }
}

interface Store extends State {
  addMachine: (id: string, type: MachineType, label: string) => string | null;
  removeMachine: (id: string) => void;
  addPrediction: (r: PredictionRecord) => void;
  clearHistory: (machineId?: string) => void;
  latestBy: Map<string, PredictionRecord>;
}
const Ctx = createContext<Store | null>(null);
export const useStore = (): Store => { const c = useContext(Ctx); if (!c) throw new Error('StoreProvider missing'); return c; };

export const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{1,23}$/;
export function suggestId(machines: Machine[], type: MachineType): string {
  const used = new Set(machines.map((m) => m.id.toLowerCase()));
  for (let n = machines.length + 1; ; n++) { const id = `FRG-${type}-${String(n).padStart(3, '0')}`; if (!used.has(id.toLowerCase())) return id; }
}

export function StoreProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, undefined, () => ({
    machines: load<Machine>(MK, isMachine), predictions: load<PredictionRecord>(PK, isPred),
  }));
  useEffect(() => { try { localStorage.setItem(MK, JSON.stringify(state.machines)); } catch { /* quota/private mode */ } }, [state.machines]);
  useEffect(() => { try { localStorage.setItem(PK, JSON.stringify(state.predictions)); } catch { /* quota/private mode */ } }, [state.predictions]);

  const value = useMemo<Store>(() => {
    const latestBy = new Map<string, PredictionRecord>();
    for (const p of state.predictions) if (!latestBy.has(p.machineId)) latestBy.set(p.machineId, p); // newest first
    return {
      ...state, latestBy,
      addMachine: (id, type, label) => {
        const clean = id.trim();
        if (!ID_RE.test(clean)) return 'Machine ID must be 2–24 characters: letters, digits, "-" or "_".';
        if (state.machines.some((m) => m.id.toLowerCase() === clean.toLowerCase())) return `Machine ID "${clean}" already exists.`;
        dispatch({ t: 'addMachine', m: { id: clean, type, label: label.trim(), createdAt: new Date().toISOString() } });
        return null;
      },
      removeMachine: (id) => dispatch({ t: 'removeMachine', id }),
      addPrediction: (r) => dispatch({ t: 'addPrediction', r }),
      clearHistory: (machineId) => dispatch({ t: 'clear', machineId }),
    };
  }, [state]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
