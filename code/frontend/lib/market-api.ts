export type MarketQuote = {
  ticker: string;
  company: string;
  sector: string;
  index_weight: number | null;
  close: number | null;
  previous_close: number | null;
  change: number | null;
};
export type MarketQuotes = {
  as_of: string;
  source_version: string;
  price_basis: string;
  items: MarketQuote[];
};
export type MarketHistory = {
  ticker: string;
  as_of: string;
  source_version: string;
  price_basis: string;
  history: { date: string; close: number | null; unsafe_transition: boolean }[];
};
const ROOT =
  process.env.NEXT_PUBLIC_WORLDLINE_API_URL ?? 'http://127.0.0.1:8000/api/v1';
async function read<T>(path: string): Promise<T> {
  const response = await fetch(`${ROOT}/market${path}`, { cache: 'no-store' });
  if (!response.ok)
    throw new Error(
      'Qualified daily prices are unavailable. Saved forecasts are still accessible.',
    );
  return response.json();
}
export const marketQuotes = () => read<MarketQuotes>('/quotes');
export const marketHistory = (ticker: string) =>
  read<MarketHistory>(`/history/${encodeURIComponent(ticker)}`);
export const money = (n: number | null | undefined) =>
  n == null
    ? '—'
    : n.toLocaleString('en-US', {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      });
export const move = (n: number | null | undefined) =>
  n == null ? '—' : `${n >= 0 ? '+' : ''}${(n * 100).toFixed(2)}%`;
