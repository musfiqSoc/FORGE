export type MachineType = 'L' | 'M' | 'H';
export const MACHINE_TYPES: MachineType[] = ['L', 'M', 'H'];

// Exact feature contract from main.py (FEATURES). Order matters for display only.
export const SENSORS = [
  { key: 'Air temperature [K]', short: 'Air temp', unit: 'K', step: 0.1 },
  { key: 'Process temperature [K]', short: 'Process temp', unit: 'K', step: 0.1 },
  { key: 'Rotational speed [rpm]', short: 'Speed', unit: 'rpm', step: 1 },
  { key: 'Torque [Nm]', short: 'Torque', unit: 'Nm', step: 0.1 },
  { key: 'Tool wear [min]', short: 'Tool wear', unit: 'min', step: 1 },
] as const;
export type SensorKey = (typeof SENSORS)[number]['key'];
export type SensorValues = Record<SensorKey, number>;
export type PredictInput = SensorValues & { Type: MachineType };

export interface Machine { id: string; type: MachineType; label: string; createdAt: string }
export interface PredictResponse {
  prediction_id: string; prediction: 0 | 1; failure_probability: number; threshold: number; model_version: string;
}
export interface HealthResponse { status: string; model_version: string }
export interface PredictionRecord {
  id: string; machineId: string; at: string; input: PredictInput;
  probability: number; prediction: 0 | 1; threshold: number; modelVersion: string;
}
