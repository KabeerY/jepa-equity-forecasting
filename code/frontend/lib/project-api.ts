import type { IssuedForecast } from '@/lib/serving-api';

export type ModelAlias = 'hybrid' | 'jepa' | 'pca';
export type ProjectSection =
  | 'forecasts'
  | 'heatmap'
  | 'journey'
  | 'experiments';
export type ForecastContext = {
  ticker: string;
  model: ModelAlias;
  receiptId: string;
  record: IssuedForecast;
};
export type ProjectSummary = {
  coverage: {
    supported: number | null;
    requested: number | null;
    excluded: number | null;
    as_of: string | null;
  };
  companies: {
    ticker: string;
    company: string;
    sector: string;
    index_weight: number | null;
  }[];
  example: {
    ticker: string;
    receipt_id: string;
    record: IssuedForecast;
    model: ModelAlias;
  } | null;
  receipts?: Partial<Record<ModelAlias, { receipt_id: string; issued_at: string }>>;
  qualified_source_date: string | null;
  source_version: string | null;
  stages: number;
  excluded: Record<string, string>;
  model: {
    history_sessions: number;
    width: number;
    tokens: number;
    patch_sessions: number;
    attention_blocks: number;
    attention_heads: number;
    encoder_parameters: number;
    online_parameters: number;
    feature_groups: { key: string; label: string; count: number }[];
  };
  errors: { origin: string; reason: string }[];
};
export type Experiment = {
  id: string;
  title: string;
  phase: string;
  status: string;
  question: string;
  architecture: string[];
  data: string;
  finding: string;
  compute: string;
  duration: string;
  evidence_scope: string;
  readouts: string[];
  code: string[];
  narrative?: string;
};

const ROOT =
  process.env.NEXT_PUBLIC_WORLDLINE_API_URL ?? 'http://127.0.0.1:8000/api/v1';
async function get<T>(path: string): Promise<T> {
  const response = await fetch(`${ROOT}${path}`, { cache: 'no-store' });
  if (!response.ok)
    throw new Error(
      'The saved project record could not be loaded. Check the local API.',
    );
  return response.json();
}
export const projectSummary = () => get<ProjectSummary>('/project/summary');
export const experimentCatalog = () =>
  get<{ items: Experiment[] }>('/project/experiments');
export const experimentDetails = (id: string) =>
  get<Experiment>(`/project/experiments/${encodeURIComponent(id)}`);
export const rate = (value: number | undefined | null, digits = 1) =>
  value == null ? '—' : `${(value * 100).toFixed(digits)}%`;
