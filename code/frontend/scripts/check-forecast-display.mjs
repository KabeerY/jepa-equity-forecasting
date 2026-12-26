/** Check the financial transformation used by the interactive forecast chart.
 * Run: node scripts/check-forecast-display.mjs [absolute receipt JSON path]
 * No network requests, model fitting or changes to any forecast artifact.
 */
import fs from 'node:fs';
import assert from 'node:assert/strict';
import ts from 'typescript';

const source = fs.readFileSync(
  new URL('../lib/forecast-display.ts', import.meta.url),
  'utf8',
);
const { outputText } = ts.transpileModule(source, {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ES2022,
  },
});
const {
  capitalReturnDensity: pdf,
  capitalReturnCdf: cdf,
  validMixture,
} = await import(
  `data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`
);
let checks = 0;
function near(actual, expected, tolerance, name) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${name}: ${actual} vs ${expected}`,
  );
  checks++;
}
// Numerical integration is independent of the closed-form CDF implementation.
function integrate(mix, stop, n = 40_000) {
  const start = -0.999999,
    step = (stop - start) / n;
  let result = 0;
  for (let i = 0; i < n; i++)
    result += pdf(start + (i + 0.5) * step, mix) * step;
  return result;
}
const mixtures = [
  { weights: [1], location: [0.02], scale: [0.16] },
  { weights: [0.72, 0.28], location: [0.025, -0.09], scale: [0.06, 0.2] },
];
for (const mix of mixtures) {
  assert.ok(validMixture(mix));
  checks++;
  near(integrate(mix, 8), 1, 2e-6, 'capital-return PDF integrates to one');
  for (const threshold of [-0.25, 0, 0.05, 0.3])
    near(
      cdf(threshold, mix),
      integrate(mix, threshold),
      4e-7,
      'CDF matches numerical PDF integral',
    );
  near(cdf(-1, mix), 0, 0, 'returns below minus 100 percent');
  near(cdf(100, mix), 1, 1e-8, 'upper tail');
}
assert.equal(validMixture({ weights: [-1], location: [0], scale: [1] }), false);
checks++;
assert.equal(validMixture({ weights: [1], location: [0], scale: [0] }), false);
checks++;
let savedHorizons = 0;
if (process.argv[2]) {
  const receipt = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  for (const forecast of receipt.forecasts)
    for (const horizon of forecast.marginal_forecasts ?? []) {
      for (const prefix of ['raw', 'calibrated']) {
        const mix = horizon[`${prefix}_distribution`],
          summary = horizon[prefix];
        if (!validMixture(mix) || !summary) continue;
        for (const [key, probability] of [
          ['capital_return_p10', 0.1],
          ['capital_return_p50', 0.5],
          ['capital_return_p90', 0.9],
        ])
          near(
            cdf(summary[key], mix),
            probability,
            5e-6,
            `saved ${forecast.ticker} ${key}`,
          );
        near(
          1 - cdf(0, mix),
          summary.probability_up,
          5e-6,
          `saved ${forecast.ticker} probability of positive return`,
        );
        savedHorizons++;
      }
    }
}
console.log(
  JSON.stringify(
    {
      status: 'passed',
      checks,
      saved_distributions: savedHorizons,
      pdf_integral_tolerance: 2e-6,
      saved_cdf_tolerance: 5e-6,
    },
    null,
    2,
  ),
);

// Sampling checks cover the actual simulator's deterministic draws and moments.
const simSource = fs.readFileSync(
  new URL('../lib/return-simulation.ts', import.meta.url),
  'utf8',
);
const simOutput = ts.transpileModule(simSource, {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ES2022,
  },
}).outputText;
const helperUrl = `data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`;
const simModule = simOutput.replace(
  "'@/lib/forecast-display'",
  JSON.stringify(helperUrl),
);
const { sampleTerminalReturns, simulateInvestment } = await import(
  `data:text/javascript;base64,${Buffer.from(simModule).toString('base64')}`
);
const mix = mixtures[1];
const draws = sampleTerminalReturns(mix, 100_000, 42);
assert.deepEqual(draws.slice(0, 100), sampleTerminalReturns(mix, 100, 42));
assert.notDeepEqual(draws.slice(0, 100), sampleTerminalReturns(mix, 100, 43));
assert.ok(draws.every((value) => Number.isFinite(value) && value > -1));
const sampleMean = draws.reduce((sum, value) => sum + value, 0) / draws.length;
const expectedMean = mix.weights.reduce(
  (sum, w, i) =>
    sum + w * Math.expm1(mix.location[i] + 0.5 * mix.scale[i] ** 2),
  0,
);
near(sampleMean, expectedMean, 0.002, 'Monte Carlo capital-return mean');
near(
  draws.filter((value) => value < 0).length / draws.length,
  cdf(0, mix),
  0.006,
  'Monte Carlo loss probability',
);
const forecast = { raw_distribution: mix };
const investment = simulateInvestment(forecast, 10_000, 2_000, 42);
assert.equal(
  investment.bins.reduce((sum, bin) => sum + bin.count, 0),
  2_000,
);
assert.deepEqual(
  investment.results,
  simulateInvestment(forecast, 20_000, 2_000, 42).results.map(
    (value) => value / 2,
  ),
);
assert.throws(() => sampleTerminalReturns(mix, 0, 42));
console.log(
  JSON.stringify(
    {
      simulation: 'passed',
      seed: 42,
      sample_moment_check_draws: draws.length,
      sampleMean,
      expectedMean,
      histogram_total: 2_000,
      terminal_values_only: true,
    },
    null,
    2,
  ),
);
