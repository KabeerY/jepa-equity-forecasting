const ROOT =
  process.env.NEXT_PUBLIC_WORLDLINE_API_URL ?? 'http://127.0.0.1:8000/api/v1';

import type { IndexWeightSnapshot } from '@/lib/index-weights';

export type ForecastSummary = {
  mean_capital_return: number;
  mean_log_return: number;
  probability_up: number;
  capital_return_p10: number;
  capital_return_p50: number;
  capital_return_p90: number;
};
export type HorizonForecast = {
  horizon_sessions: number;
  horizon_end: string;
  raw: ForecastSummary;
  calibrated?: ForecastSummary;
  calibration_status: string;
  raw_distribution?: GaussianMixture;
  calibrated_distribution?: GaussianMixture;
};
export type GaussianMixture = {
  weights: number[];
  location: number[];
  scale: number[];
};
export type IssuedForecast = {
  ticker: string;
  as_of: string;
  status: string;
  reason?: string;
  issue_at?: string;
  issued_at?: string;
  model_id: string;
  model_kind?: string;
  source_version: string;
  source_snapshot_end?: string;
  marginal_forecasts?: HorizonForecast[];
  publication_age_days?: number[];
  serving_mode?: string;
};
export type RefreshResult = {
  status: string;
  as_of?: string;
  target?: string;
  checked_at?: string;
  reason?: string;
};
export type ForecastBatch = {
  receipt_id: string;
  issued_at: string;
  model_alias: string;
  model_id: string;
  source_version: string;
  as_of: string;
  requested: number;
  eligible: number;
  unsupported: number;
  refresh: RefreshResult;
  forecasts: IssuedForecast[];
};
export type ForecastInventory = {
  models: {
    alias: string;
    model_id: string;
    kind: string;
    label: string;
    parameter_cutoff: string;
  }[];
  source_end: string;
  target_session: string;
  refresh: RefreshResult;
  symbols: {
    ticker: string;
    company: string;
    sector: string;
    index_weight?: number | null;
    index_rank?: number | null;
  }[];
  index_weights?: IndexWeightSnapshot;
  latest_receipt_id?: string;
  latest_receipt_as_of?: string;
  fundamentals?: string;
};
export type ForecastJob = {
  id: string;
  status: string;
  stage: string;
  progress: number;
  message: string;
  error: string | null;
  result: { receipt_id: string } | null;
};

export type InputFeature = {
  key: string;
  label: string;
  description: string;
  unit: 'percent' | 'number';
  raw_value: number | null;
  model_value: number;
  available: boolean;
  observed_sessions?: number;
  total_sessions?: number;
  last_observed_session?: string | null;
  publication_age_days?: number | null;
  period_age_days?: number | null;
  filing_date?: string | null;
};
export type InputInspection = {
  receipt_id: string;
  ticker: string;
  as_of: string;
  issued_at: string;
  model_id: string;
  source_version: string;
  view: string;
  eligible: boolean;
  reason?: string;
  history_sessions: number;
  history_start: string;
  history_end: string;
  groups: {
    key: string;
    title: string;
    description: string;
    features: InputFeature[];
  }[];
  used_feature_counts: Record<string, number>;
  excluded_stored_channels: Record<string, number>;
  normalization: string;
  future_information_included: false;
  model_input_tensors: Record<string, unknown>;
  history_dates: string[];
  note: string;
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  headers.set('Content-Type', 'application/json');
  const response = await fetch(`${ROOT}/forecasts${path}`, {
    ...init,
    cache: 'no-store',
    headers,
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as {
      detail?: unknown;
    } | null;
    throw new Error(
      typeof body?.detail === 'string'
        ? body.detail
        : `Forecast service returned ${response.status}`,
    );
  }
  return response.json();
}
export const forecastInventory = () => api<ForecastInventory>('/models');
export const forecastJob = (id: string) =>
  api<ForecastJob>(`/jobs/${encodeURIComponent(id)}`);
export const forecastReceipt = (id: string) =>
  api<ForecastBatch>(`/receipts/${encodeURIComponent(id)}`);
export const demoForecastReceipt = () => api<ForecastBatch>('/demo-receipt');
export const forecastSessionClock = (session: string) =>
  api<{ session: string; close_at: string; calendar: 'XNYS' }>(
    `/session-clock/${encodeURIComponent(session)}`,
  );
export const inspectForecastInputs = (receipt: string, ticker: string) =>
  api<InputInspection>(
    `/receipts/${encodeURIComponent(receipt)}/inputs/${encodeURIComponent(ticker)}`,
  );
export const issueForecast = (
  all: boolean,
  model: string,
  ticker: string,
  refresh: boolean,
) =>
  api<ForecastJob>(all ? '/predict-all' : '/predict-one', {
    method: 'POST',
    body: JSON.stringify({ model, ticker, refresh }),
  });
