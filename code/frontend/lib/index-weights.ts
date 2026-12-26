export type IndexWeightSnapshot = {
  available: boolean;
  as_of: string | null;
  basis?: string;
  source_url?: string;
  source_name?: string;
  matched_symbols?: number;
  items?: { ticker: string; weight: number; rank: number }[];
};

/** Unknown weights stay last in either direction; never treat them as zero. */
export function compareIndexWeight(
  a: { ticker: string; index_weight?: number | null },
  b: { ticker: string; index_weight?: number | null },
  ascending = false,
) {
  const av = a.index_weight,
    bv = b.index_weight;
  if (av == null || !Number.isFinite(av))
    return bv == null || !Number.isFinite(bv)
      ? a.ticker.localeCompare(b.ticker)
      : 1;
  if (bv == null || !Number.isFinite(bv)) return -1;
  return (av - bv) * (ascending ? 1 : -1) || a.ticker.localeCompare(b.ticker);
}
