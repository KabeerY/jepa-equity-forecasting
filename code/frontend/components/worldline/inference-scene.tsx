'use client';
import type { CSSProperties } from 'react';
import {
  ArrowRight,
  ArrowDown,
  BrainCircuit,
  Building2,
  Check,
  CheckCheck,
  Database,
  FileText,
  Layers3,
  LineChart,
  LockKeyhole,
  ScanLine,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type {
  GaussianMixture,
  InputInspection,
  IssuedForecast,
} from '@/lib/serving-api';
import { percent, summaryFor } from '@/lib/forecast-display';
import type { ModelAlias } from '@/lib/project-api';

// The curves use the saved distribution parameters. Tokens and connections below
// illustrate the computation; they do not purport to be recorded activations.
export function DistributionGlyph({
  distributions,
  large = false,
}: {
  distributions: (GaussianMixture | undefined)[];
  large?: boolean;
}) {
  const valid = distributions.filter((d): d is GaussianMixture =>
    Boolean(d?.weights?.length),
  );
  if (!valid.length)
    return (
      <div className="scene-no-distribution">
        Open a saved forecast to see its distribution.
      </div>
    );
  const lo = Math.min(
    ...valid.flatMap((d) => d.location.map((m, i) => m - 3.5 * d.scale[i])),
  );
  const hi = Math.max(
    ...valid.flatMap((d) => d.location.map((m, i) => m + 3.5 * d.scale[i])),
  );
  const values = valid.map((d) =>
    Array.from({ length: 161 }, (_, i) => {
      const x = lo + (i / 160) * (hi - lo);
      return d.weights.reduce(
        (sum, w, k) =>
          sum +
          (w * Math.exp(-0.5 * ((x - d.location[k]) / d.scale[k]) ** 2)) /
            (d.scale[k] * Math.sqrt(2 * Math.PI)),
        0,
      );
    }),
  );
  const max = Math.max(...values.flat());
  const height = large ? 190 : 76;
  return (
    <svg
      className="distribution-glyph"
      viewBox={`0 0 420 ${height}`}
      aria-label="Saved log-return forecast density"
    >
      <title>Saved log-return forecast density</title>
      <line
        x1="10"
        x2="410"
        y1={height - 6}
        y2={height - 6}
        className="glyph-axis"
      />
      {lo < 0 && hi > 0 && (
        <line
          x1={10 + ((0 - lo) / (hi - lo)) * 400}
          x2={10 + ((0 - lo) / (hi - lo)) * 400}
          y1="5"
          y2={height - 6}
          className="glyph-zero"
        />
      )}
      {values.map((ys, n) => {
        const points = ys.map(
          (y, i) =>
            `${10 + (i / 160) * 400},${height - 6 - (y / max) * (height - 18)}`,
        );
        const line = `M${points.join(' L')}`;
        return (
          <g
            key={n}
            className={n === values.length - 1 ? 'glyph-final' : 'glyph-before'}
          >
            {n === values.length - 1 && (
              <path
                d={`${line} L410,${height - 6} L10,${height - 6} Z`}
                className="glyph-fill"
              />
            )}
            <path d={line} className="glyph-line" pathLength="1" />
          </g>
        );
      })}
    </svg>
  );
}

export function InferenceScene({
  step,
  playing,
  pca,
  alias,
  ticker,
  inputs,
  record,
}: {
  step: number;
  playing: boolean;
  pca: boolean;
  alias?: ModelAlias;
  ticker?: string;
  inputs: InputInspection | null;
  record?: IssuedForecast;
}) {
  const horizons = record?.marginal_forecasts ?? [];
  const first = horizons.find((h) => h.horizon_sessions === 1);
  const summary = summaryFor(first);
  const exampleValues =
    inputs?.groups.map((g) => {
      const f = g.features.find(
        (value) => value.available && value.raw_value != null,
      );
      return {
        group: g.title,
        label: f?.label,
        value:
          f?.raw_value == null
            ? 'Masked'
            : f.unit === 'percent'
              ? `${(f.raw_value * 100).toFixed(2)}%`
              : f.raw_value.toFixed(3),
      };
    }) ?? [];
  return (
    <div
      className={`inference-scene scene-${step} ${playing ? 'scene-running' : 'scene-paused'}`}
    >
      <div className="scene-coordinate">
        <span>{ticker ?? 'COMPANY'} / MODEL FLOW</span>
        <span>0{step + 1} — 06</span>
      </div>
      <div className="scene-content" key={step}>
        {step === 0 && (
          <div className="scene-sources">
            <div className="source-streams">
              {[
                {
                  icon: LineChart,
                  title: 'Company trading',
                  sub: 'Daily prices + volume',
                  name: 'OHLCV',
                },
                {
                  icon: Building2,
                  title: 'Market conditions',
                  sub: 'SPY · TLT · credit · VIX',
                  name: 'MARKET',
                },
                {
                  icon: FileText,
                  title: 'Company financials',
                  sub: 'Dated SEC EDGAR filings',
                  name: 'SEC',
                },
              ].map((s, i) => (
                <div
                  className="source-stream"
                  key={s.name}
                  style={{ '--lane': i } as CSSProperties}
                >
                  <div className="source-record">
                    <s.icon size={23} />
                    <div>
                      <strong>{s.title}</strong>
                      <small>{s.sub}</small>
                    </div>
                    <span>{s.name}</span>
                  </div>
                  <div className="source-rail">
                    <i />
                    <i />
                    <i />
                  </div>
                </div>
              ))}
            </div>
            <div className="source-bundle">
              <div className="bundle-stack back" />
              <div className="bundle-stack middle" />
              <div className="bundle-front">
                <Database size={32} />
                <strong>Aligned history</strong>
                <span>252 trading sessions</span>
                <div>
                  <LockKeyhole size={14} /> Information cutoff
                </div>
                <small>Only information available by the input date</small>
              </div>
            </div>
          </div>
        )}
        {step === 1 && (
          <div className="scene-features">
            <div className="feature-family-orbit">
              {[
                { n: 12, label: 'Company' },
                { n: 8, label: 'Market' },
                { n: 8, label: 'Financials' },
                { n: 13, label: 'Priors' },
              ].map((f) => (
                <div key={f.label}>
                  <span>{f.n}</span>
                  <strong>{f.label}</strong>
                </div>
              ))}
            </div>
            <div className="feature-build">
              <div className="feature-tensor">
                <div className="tensor-heading">
                  <Layers3 size={18} /> Model-ready inputs{' '}
                  <ScanLine size={17} />
                </div>
                <div className="tensor-cells" aria-hidden="true">
                  {Array.from({ length: 96 }, (_, i) => (
                    <i
                      key={i}
                      style={
                        {
                          '--cell': i,
                          opacity: 0.2 + ((i * 17) % 13) / 16,
                        } as CSSProperties
                      }
                    />
                  ))}
                </div>
                <footer>
                  <span>History</span>
                  <span>Masks</span>
                  <span>Filing ages</span>
                </footer>
              </div>
              <ArrowRight className="feature-build-arrow" size={26} />
              <div className="scene-sample-values">
                <small>ACTUAL SAVED INPUT EXAMPLES</small>
                {exampleValues.length ? (
                  exampleValues.map((v) => (
                    <div key={v.group}>
                      <span>{v.label ?? v.group}</span>
                      <strong>{v.value}</strong>
                    </div>
                  ))
                ) : (
                  <p>Load a forecast to inspect its dated feature values.</p>
                )}
              </div>
            </div>
            <p className="scene-footnote">
              <Check size={15} /> Fit-only scaling · unavailable observations
              retain masks
            </p>
          </div>
        )}
        {step === 2 && (
          <div className="scene-encoding">
            <div className="patch-sequence">
              <span className="scene-column-label">
                {pca ? 'HISTORICAL SUMMARIES' : '42 HISTORY PATCHES'}
              </span>
              <div className="patch-grid">
                {Array.from({ length: pca ? 32 : 42 }, (_, i) => (
                  <i key={i} style={{ '--token': i } as CSSProperties}>
                    {String(i + 1).padStart(2, '0')}
                  </i>
                ))}
              </div>
              <small>
                {pca ? 'Same admitted information' : '6 sessions per patch'}
              </small>
            </div>
            <div className="attention-engine">
              <svg viewBox="0 0 300 200" aria-hidden="true">
                {Array.from({ length: 12 }, (_, i) => (
                  <path
                    key={i}
                    d={`M 0 ${12 + i * 16} C 90 ${12 + i * 16}, 210 ${188 - i * 16}, 300 ${188 - i * 16}`}
                    style={{ '--edge': i } as CSSProperties}
                  />
                ))}
              </svg>
              <div className="attention-core">
                <BrainCircuit size={32} />
                <strong>{pca ? 'PCA' : 'Attention'}</strong>
                <span>{pca ? '32 components' : '2 blocks · 4 heads'}</span>
              </div>
            </div>
            <div className="latent-state">
              <span className="scene-column-label">
                {pca ? 'COMPRESSED VIEW' : 'COMPANY STATE'}
              </span>
              <div className="latent-grid" aria-hidden="true">
                {Array.from({ length: pca ? 32 : 128 }, (_, i) => (
                  <i
                    key={i}
                    style={
                      {
                        '--latent': i,
                        opacity: 0.2 + ((i * 19) % 17) / 22,
                      } as CSSProperties
                    }
                  />
                ))}
              </div>
              <strong>{pca ? '32' : '128'} dimensions</strong>
              <small>
                {pca ? 'Fixed fitted transform' : '+ dated financial-fact path'}
              </small>
            </div>
          </div>
        )}
        {step === 3 && (
          <div className="scene-prediction">
            <div className="predictor-inputs">
              <div>
                <BrainCircuit size={25} />
                <strong>
                  {pca ? 'Compressed history' : 'Historical state'}
                </strong>
                <span>
                  {pca ? '32 PCA components' : '128-dimensional context'}
                </span>
              </div>
              <span className="prediction-plus">+</span>
              <div>
                <SlidersHorizontal size={25} />
                <strong>{pca ? 'Ridge readout' : 'Financial anchor'}</strong>
                <span>
                  {pca
                    ? 'Penalty 1.0 · saved coefficients'
                    : '13 past-only priors'}
                </span>
              </div>
            </div>
            <div className="predictor-merge">
              <ArrowRight size={30} />
              <span>
                {pca ? 'Linear estimate' : 'Anchor + learned revision'}
              </span>
            </div>
            <div className="horizon-distributions">
              {[1, 5, 20].map((h) => (
                <div key={h} style={{ '--horizon': h } as CSSProperties}>
                  <header>
                    <span>
                      {h} {h === 1 ? 'session' : 'sessions'}
                    </span>
                    <small>{pca ? 'Gaussian' : '2-Gaussian mixture'}</small>
                  </header>
                  <DistributionGlyph
                    distributions={[
                      horizons.find((f) => f.horizon_sessions === h)
                        ?.raw_distribution,
                    ]}
                  />
                </div>
              ))}
            </div>
          </div>
        )}
        {step === 4 && (
          <div className="scene-calibration">
            <div className="calibration-steps">
              <div>
                <span>01</span>
                <strong>
                  {alias === 'hybrid'
                    ? 'Combine mean forecasts'
                    : 'Retain the model mean'}
                </strong>
                <small>
                  {alias === 'hybrid'
                    ? 'JEPA + PCA-ridge reference'
                    : pca
                      ? 'PCA-ridge'
                      : 'Market JEPA'}
                </small>
              </div>
              <ArrowDown size={20} />
              <div>
                <span>02</span>
                <strong>Apply saved scale calibration</strong>
                <small>Coefficients fixed before serving</small>
              </div>
              <span className="calibration-lock">
                <LockKeyhole size={14} /> No fitting during Predict
              </span>
            </div>
            <div className="calibration-curves">
              <div className="curve-legend">
                <span>
                  <i /> Raw forecast
                </span>
                <span>
                  <i /> Calibrated forecast
                </span>
              </div>
              <DistributionGlyph
                large
                distributions={[
                  first?.raw_distribution,
                  first?.calibrated_distribution,
                ]}
              />
              <footer>
                <span>Lower returns</span>
                <span>Higher returns</span>
              </footer>
              <p>Real saved next-session distributions · log-return axis</p>
            </div>
          </div>
        )}
        {step === 5 && (
          <div className="scene-result">
            <div className="result-stamp">
              <CheckCheck size={18} /> Forecast distribution ready
            </div>
            <div className="result-curve">
              <DistributionGlyph
                large
                distributions={[
                  first?.calibrated_distribution ?? first?.raw_distribution,
                ]}
              />
            </div>
            <div className="scene-result-metrics">
              <div>
                <small>Expected return</small>
                <strong>
                  {summary ? percent(summary.mean_capital_return) : '—'}
                </strong>
              </div>
              <div>
                <small>Chance of a gain</small>
                <strong>
                  {summary
                    ? `${(summary.probability_up * 100).toFixed(1)}%`
                    : '—'}
                </strong>
              </div>
              <div>
                <small>Central 80% range</small>
                <strong>
                  {summary
                    ? `${percent(summary.capital_return_p10)} to ${percent(summary.capital_return_p90)}`
                    : '—'}
                </strong>
              </div>
            </div>
            <p className="scene-footnote">
              {ticker ?? 'Company'} · saved next-session forecast · probability
              is not measured accuracy
            </p>
          </div>
        )}
      </div>
      <footer className="scene-status">
        <span>
          <Sparkles size={14} />{' '}
          {playing
            ? 'Following the computation'
            : step === 5
              ? 'Walkthrough complete'
              : 'Ready to explore'}
        </span>
        <span>Illustrated operations · saved input/output values</span>
      </footer>
    </div>
  );
}
