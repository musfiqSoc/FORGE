import { SENSORS, type HealthResponse, type PredictInput, type PredictResponse } from '../types';

export type ApiErrorKind = 'network' | 'timeout' | 'validation' | 'server' | 'contract';
export class ApiError extends Error {
  constructor(message: string, public kind: ApiErrorKind, public status: number | null = null) { super(message); }
}

// FastAPI `detail` is a string for HTTPException and an array for request-body validation errors.
function detailText(body: unknown): string | null {
  const d = (body as { detail?: unknown } | null)?.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) return d.map((e) => (e as { msg?: string }).msg ?? JSON.stringify(e)).join('; ');
  return null;
}

export function createApi(base: string) {
  async function request(path: string, init?: RequestInit): Promise<unknown> {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 15000);
    let res: Response;
    try {
      res = await fetch(base + path, { ...init, signal: ctl.signal });
    } catch (e) {
      if ((e as Error).name === 'AbortError') throw new ApiError('The prediction service timed out.', 'timeout');
      throw new ApiError('Cannot reach the FastAPI backend.', 'network');
    } finally { clearTimeout(timer); }
    let body: unknown = null;
    try { body = await res.json(); } catch { /* non-JSON body */ }
    if (res.status === 422 || res.status === 400) throw new ApiError(detailText(body) ?? 'Request rejected by the API.', 'validation', res.status);
    if (res.status === 502 || res.status === 503 || res.status === 504) throw new ApiError('Cannot reach the FastAPI backend.', 'network', res.status);
    if (!res.ok) throw new ApiError(detailText(body) ?? `Server error (${res.status}).`, 'server', res.status);
    return body;
  }

  return {
    async health(): Promise<HealthResponse> {
      const b = (await request('/health')) as Partial<HealthResponse> | null;
      if (!b || typeof b.status !== 'string' || typeof b.model_version !== 'string') throw new ApiError('Unexpected /health response shape.', 'contract');
      return { status: b.status, model_version: b.model_version };
    },
    async predict(input: PredictInput): Promise<PredictResponse> {
      // Body keys must match main.py FEATURES exactly (the API rejects missing/extra keys).
      const payload: Record<string, number | string> = {};
      for (const s of SENSORS) payload[s.key] = input[s.key];
      payload['Type'] = input.Type;
      const b = (await request('/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      })) as Partial<PredictResponse> | null;
      if (!b || typeof b.prediction_id !== 'string' || (b.prediction !== 0 && b.prediction !== 1) ||
        typeof b.failure_probability !== 'number' || typeof b.threshold !== 'number' || typeof b.model_version !== 'string')
        throw new ApiError('Unexpected /predict response shape.', 'contract');
      return b as PredictResponse;
    },
  };
}

export const api = createApi(import.meta.env?.VITE_API_BASE ?? '/api');
