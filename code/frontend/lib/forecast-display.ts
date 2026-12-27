import type { GaussianMixture, HorizonForecast } from '@/lib/serving-api';

export const returnTone = (value: number | undefined, digits = 2) => {
  if (
    value == null ||
    !Number.isFinite(value) ||
    Number((Math.abs(value) * 100).toFixed(digits)) === 0
  )
    return 'research-neutral';
  return value > 0 ? 'research-positive' : 'research-negative';
};

export const percent = (value: number | undefined, digits = 2) => {
  if (value == null || !Number.isFinite(value)) return '—';
  const magnitude = (Math.abs(value) * 100).toFixed(digits);
  const sign = Number(magnitude) === 0 ? '' : value > 0 ? '+' : '−';
  return `${sign}${magnitude}%`;
};

// This flag describes generation relative to the *end* of the outcome period.
// Its absence never establishes that a saved replay was issued prospectively.
export function generatedAfterPeriod(
  issuedAt: string | undefined,
  horizonEnd: string | undefined,
  closeAt?: string,
): boolean | null {
  if (!issuedAt || !horizonEnd || !/^\d{4}-\d{2}-\d{2}$/.test(horizonEnd))
    return null;
  const generated = Date.parse(issuedAt);
  if (!Number.isFinite(generated)) return null;
  const nyDate = (value: number) => {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).formatToParts(value);
    const part = (name: string) =>
      parts.find((item) => item.type === name)?.value;
    return `${part('year')}-${part('month')}-${part('day')}`;
  };
  const close = closeAt ? Date.parse(closeAt) : NaN;
  if (Number.isFinite(close) && nyDate(close) === horizonEnd)
    return generated > close;
  const generatedDate = nyDate(generated);
  return generatedDate === horizonEnd ? null : generatedDate > horizonEnd;
}

export const day = (value: string | undefined) => {
  if (!value) return '—';
  const date = new Date(`${value.slice(0, 10)}T12:00:00Z`);
  return Number.isNaN(date.getTime())
    ? '—'
    : date.toLocaleDateString('en-GB', {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
        timeZone: 'UTC',
      });
};

export const timestamp = (value: string | undefined) => {
  if (!value) return 'Not yet checked';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return `${date.toLocaleString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZone: 'UTC',
  })} UTC`;
};

export const modelName = (alias: string | undefined) =>
  ({ hybrid: 'JEPA + PCA', jepa: 'Market JEPA', pca: 'PCA-ridge' })[
    alias ?? ''
  ] ?? 'Saved model';

export function summaryFor(
  forecast: HorizonForecast | undefined,
  calibrated = true,
) {
  return calibrated ? (forecast?.calibrated ?? forecast?.raw) : forecast?.raw;
}

// The API mixture is in log-return units. The Jacobian transforms its density
// to capital-return units; the chart must not treat a log return as a return.
export function capitalReturnDensity(value: number, mixture: GaussianMixture) {
  if (value <= -1) return 0;
  const logReturn = Math.log1p(value);
  const weightSum = mixture.weights.reduce(
    (total, weight) => total + weight,
    0,
  );
  if (!(weightSum > 0)) return 0;
  return mixture.weights.reduce((total, weight, i) => {
    const scale = mixture.scale[i];
    if (!(scale > 0) || !Number.isFinite(mixture.location[i])) return total;
    const z = (logReturn - mixture.location[i]) / scale;
    return (
      total +
      ((weight / weightSum) * Math.exp(-0.5 * z * z)) /
        (scale * Math.sqrt(2 * Math.PI) * (1 + value))
    );
  }, 0);
}

export function capitalReturnCdf(value: number, mixture: GaussianMixture) {
  if (value <= -1) return 0;
  const logReturn = Math.log1p(value);
  const totalWeight = mixture.weights.reduce((sum, weight) => sum + weight, 0);
  if (!(totalWeight > 0)) return 0;
  const normalCdf = (z: number) => {
    // Abramowitz-Stegun 7.1.26, maximum absolute error about 1.5e-7.
    const sign = z < 0 ? -1 : 1;
    const x = Math.abs(z) / Math.sqrt(2);
    const t = 1 / (1 + 0.3275911 * x);
    const erf =
      1 -
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
        t +
        0.254829592) *
        t *
        Math.exp(-x * x);
    return 0.5 * (1 + sign * erf);
  };
  return Math.min(
    1,
    Math.max(
      0,
      mixture.weights.reduce(
        (sum, weight, i) =>
          sum +
          (weight / totalWeight) *
            normalCdf((logReturn - mixture.location[i]) / mixture.scale[i]),
        0,
      ),
    ),
  );
}

export function validMixture(
  mixture: GaussianMixture | undefined,
): mixture is GaussianMixture {
  return (
    !!mixture &&
    mixture.weights.length > 0 &&
    mixture.weights.length === mixture.location.length &&
    mixture.weights.length === mixture.scale.length &&
    mixture.weights.every((w) => Number.isFinite(w) && w >= 0) &&
    mixture.weights.some((w) => w > 0) &&
    mixture.location.every(Number.isFinite) &&
    mixture.scale.every((s) => Number.isFinite(s) && s > 0)
  );
}
