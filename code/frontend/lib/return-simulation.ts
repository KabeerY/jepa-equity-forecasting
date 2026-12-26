import type { GaussianMixture, HorizonForecast } from '@/lib/serving-api';
import { validMixture } from '@/lib/forecast-display';

/** Independent terminal draws from a saved log-return mixture, never price paths. */
export function sampleTerminalReturns(
  mixture: GaussianMixture,
  count: number,
  seed: number,
): number[] {
  if (!validMixture(mixture))
    throw new Error('A valid saved forecast distribution is required.');
  if (!Number.isInteger(count) || count < 1 || count > 100_000)
    throw new Error('Invalid simulation size.');
  if (!Number.isFinite(seed))
    throw new Error('A finite simulation seed is required.');
  let state = seed >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value ^= value + Math.imul(value ^ (value >>> 7), 61 | value);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  const weightSum = mixture.weights.reduce((sum, weight) => sum + weight, 0);
  return Array.from({ length: count }, () => {
    const chosen = random() * weightSum;
    let index = mixture.weights.length - 1,
      cumulative = 0;
    for (let i = 0; i < mixture.weights.length; i++) {
      cumulative += mixture.weights[i];
      if (chosen < cumulative) {
        index = i;
        break;
      }
    }
    const normal =
      Math.sqrt(-2 * Math.log(Math.max(random(), 1e-12))) *
      Math.cos(2 * Math.PI * random());
    return Math.expm1(mixture.location[index] + mixture.scale[index] * normal);
  });
}

export function simulateInvestment(
  forecast: HorizonForecast | undefined,
  capital: number,
  trials: number,
  seed: number,
) {
  const mixture =
    forecast?.calibrated_distribution ?? forecast?.raw_distribution;
  const returns = validMixture(mixture)
    ? sampleTerminalReturns(mixture, trials, seed)
    : [];
  const results = returns.map((value) => capital * (1 + value));
  if (!results.length)
    return {
      returns,
      results,
      bins: [] as { low: number; high: number; count: number }[],
    };
  const low = Math.min(...results),
    high = Math.max(...results);
  const width = Math.max((high - low) / 38, 0.001);
  const bins = Array.from({ length: 38 }, (_, i) => ({
    low: low + i * width,
    high: low + (i + 1) * width,
    count: 0,
  }));
  for (const value of results)
    bins[Math.min(37, Math.max(0, Math.floor((value - low) / width)))].count++;
  return { returns, results, bins };
}
