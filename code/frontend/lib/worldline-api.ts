const API_ROOT =
  process.env.NEXT_PUBLIC_WORLDLINE_API_URL ?? 'http://127.0.0.1:8000/api/v1';

export type CredentialState = {
  configured: boolean;
  required: boolean;
  impact: string;
};

export type ApiHealth = {
  status: string;
  service: string;
  version: string;
  credentials: Record<string, CredentialState>;
  latest_snapshot: {
    as_of: string;
    generated_at: string;
    entities: number;
    prediction_status: string;
  } | null;
  active_job: { id: string; status: string; progress: number } | null;
};

export type PipelineJob = {
  id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  created_at: string;
  updated_at: string;
  progress: number;
  current_stage: string;
  message: string;
  request: {
    as_of: string | null;
    force: boolean;
    include_fundamentals: boolean;
  };
  result: Record<string, unknown> | null;
  error: string | null;
};

export type SnapshotStock = {
  ticker: string;
  company: string | null;
  sector: string | null;
  price: number | null;
  day: number | null;
  week: number | null;
  month: number | null;
  volatility: number | null;
  volume_multiple: number | null;
  beta: number | null;
  momentum: number | null;
  liquidity: number | null;
  event: string | null;
  first_price_in_panel: string;
  last_price_in_panel: string;
  price_observations: number;
  membership_status: string;
  as_of?: string;
};

export type PriceBar = {
  date: string;
  open: number | null;
  high: number | null;
  low: number | null;
  close: number | null;
  adj_close: number | null;
  volume: number | null;
  dividends: number | null;
  stock_splits: number | null;
};

export type StockHistory = {
  ticker: string;
  count: number;
  first_date: string;
  last_date: string;
  history: PriceBar[];
};

export type SnapshotMetric = {
  label: string;
  value: string;
  change: string;
  tone: string;
  source: string;
  series: string;
  as_of: string | null;
};

export type SnapshotEvent = {
  event_date: string;
  event_time_et?: string | null;
  event_time_utc?: string | null;
  event_family?: string | null;
  unscheduled?: number | null;
  sep?: number | null;
  pc?: number | null;
  mp1?: number | null;
  mp2?: number | null;
  ust2y?: number | null;
  ust10y?: number | null;
  sp500?: number | null;
  dxy?: number | null;
};

export type EventResponse = {
  event_date: string;
  mapped_session: string;
  base_session: string;
  window_dates: string[];
  axis: string[];
  spy_cumulative_return: Array<number | null>;
  cross_section_median_return: Array<number | null>;
  reactions: Array<{
    ticker: string;
    company: string | null;
    sector: string | null;
    response: number | null;
  }>;
  coverage: {
    terminal_entities: number;
    target_securities: number;
  };
  truth_note: string;
};

export type MarketSnapshot = {
  schema_version: number;
  as_of: string;
  generated_at: string;
  data_mode: string;
  truth_note: string;
  coverage: {
    universe_entities: number;
    price_entities: number;
    fresh_entities: number;
    directional_entities?: number;
    advancing: number;
    declining: number;
  };
  history: {
    history_start: string;
    history_end: string;
    history_rows: number;
  };
  ribbon: SnapshotMetric[];
  stocks: SnapshotStock[];
  events?: SnapshotEvent[];
  prediction: { status: string; reason: string };
  sources?: Array<{
    source: string;
    status: string;
    rows: number;
    message: string;
    details?: Record<string, unknown>;
  }>;
  macro_context?: Record<
    string,
    {
      name: string;
      value: number;
      date: string;
      available_at: string;
      source: string;
      unit: string;
      revision_mode: string;
    }
  >;
};

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has('Content-Type'))
    headers.set('Content-Type', 'application/json');
  const response = await fetch(`${API_ROOT}${path}`, {
    ...init,
    headers,
    cache: 'no-store',
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `Local API returned HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export function getHealth() {
  return fetchJson<ApiHealth>('/health');
}

export function getIndexWeights() {
  return fetchJson<import('@/lib/index-weights').IndexWeightSnapshot>(
    '/universe/weights',
  );
}

export function getLatestSnapshot() {
  return fetchJson<MarketSnapshot>('/snapshots/latest');
}

export function getReplaySnapshot(asOf: string) {
  return fetchJson<MarketSnapshot>(
    `/snapshots/replay?as_of=${encodeURIComponent(asOf)}`,
  );
}

export function getEventResponse(eventDate: string) {
  return fetchJson<EventResponse>(
    `/events/${encodeURIComponent(eventDate)}/response`,
  );
}

export function getPipelineJob(jobId: string) {
  return fetchJson<PipelineJob>(`/jobs/${jobId}`);
}

export function getStockHistory(ticker: string, limit = 5000) {
  return fetchJson<StockHistory>(
    `/stocks/${encodeURIComponent(ticker)}/history?limit=${limit}`,
  );
}

export function runPipeline(options: {
  force: boolean;
  includeFundamentals: boolean;
}) {
  return fetchJson<PipelineJob>('/pipeline/run', {
    method: 'POST',
    body: JSON.stringify({
      force: options.force,
      include_fundamentals: options.includeFundamentals,
    }),
  });
}
