'use client';
import { useEffect, useState } from 'react';
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  Database,
  SlidersHorizontal,
  BrainCircuit,
  Layers3,
  Workflow,
  ChartNoAxesCombined,
  Play,
  Pause,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
  CheckCircle2,
  Info,
} from 'lucide-react';
import { InputInspector } from './input-inspector';
import { InferenceScene } from './inference-scene';
import { day, modelName } from '@/lib/forecast-display';
import { inspectForecastInputs, type InputInspection } from '@/lib/serving-api';
import type { ForecastContext, ProjectSummary } from '@/lib/project-api';
const modules = [
  {
    title: 'Collect the available data',
    short: 'Data sources',
    icon: Database,
    input: 'Completed daily observations',
    action:
      'Align company prices, market drivers and financial filings to the input cutoff.',
    output: 'Dated company and market records',
    explain:
      'The forecast starts with information that already exists. Price history describes how the company traded. Market drivers describe the wider environment. Financial ratios come from dated SEC filings.',
  },
  {
    title: 'Turn observations into features',
    short: 'Feature engineering',
    icon: SlidersHorizontal,
    input: 'Dated source records',
    action:
      'Build 41 active fields across four families; attach masks and filing ages.',
    output: '252-session history + static facts + priors',
    explain:
      'A feature is a number the model can use. Returns, volatility, trading activity and financial ratios describe different parts of the company. Missing values keep a separate availability mask, so an absent number is not mistaken for a real zero.',
  },
  {
    title: 'Read the company’s history',
    short: 'Historical encoding',
    icon: BrainCircuit,
    input: '252 trading sessions',
    action:
      'Group history into 42 six-session patches. Process them with two attention blocks.',
    output: '128-dimensional company context',
    explain:
      'Attention helps the encoder connect information across the historical window. A parallel path reads dated financial facts. The combined output is a compact company representation, shared across stocks rather than a separate model for each ticker.',
  },
  {
    title: 'Build an anchored prediction',
    short: 'Prediction',
    icon: Layers3,
    input: 'Company context + 13 historical priors',
    action:
      'Combine a financial-prior anchor with a learned adjustment, then decode each horizon.',
    output: 'Two-Gaussian return mixtures at 1 / 5 / 20 sessions',
    explain:
      'Past risk and market exposures provide a statistical starting point. The learned revision adjusts that reference using company history. The decoder predicts a distribution of possible returns, rather than one guaranteed price.',
  },
  {
    title: 'Combine and calibrate',
    short: 'Mean & scale correction',
    icon: Workflow,
    input: 'JEPA distribution + PCA-ridge reference',
    action:
      'Blend the predicted means and apply the saved component-width calibration.',
    output: 'The calibrated forecast distribution',
    explain:
      'The hybrid uses an explicit combination of JEPA and a simpler PCA-ridge predictor. Saved calibration coefficients adjust the distribution’s widths. They were fitted earlier; playing this walkthrough does not train or recalibrate the model.',
  },
  {
    title: 'Make uncertainty readable',
    short: 'Forecast output',
    icon: ChartNoAxesCombined,
    input: 'Calibrated return distribution',
    action:
      'Calculate expected return, gain probability and distribution quantiles.',
    output: 'A forecast the application can display',
    explain:
      'The expected return is the distribution’s mean. Gain probability measures how much probability lies above zero. The central 80% range describes modeled uncertainty. These quantities are different from measured prediction accuracy.',
  },
];
export function ModelJourney({
  project,
  context,
  onForecast,
}: {
  project: ProjectSummary | null;
  context: ForecastContext | null;
  onForecast: () => void;
}) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [training, setTraining] = useState(false);
  const [speed, setSpeed] = useState(6000);
  const [inputs, setInputs] = useState<InputInspection | null>(null);
  const [error, setError] = useState('');
  const current =
    context ??
    (project?.example
      ? {
          ticker: project.example.ticker,
          model: project.example.model,
          receiptId: project.example.receipt_id,
          record: project.example.record,
        }
      : null);
  const pca = current?.model === 'pca';
  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      if (step === 5) setPlaying(false);
      else setStep((s) => s + 1);
    }, speed);
    return () => window.clearTimeout(timer);
  }, [playing, step, speed]);
  const id = current?.receiptId;
  const ticker = current?.ticker;
  useEffect(() => {
    if (!id || !ticker) return;
    let active = true;
    inspectForecastInputs(id, ticker)
      .then((d) => {
        if (active) {
          setInputs(d);
          setError('');
        }
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [id, ticker]);
  const inspected =
    inputs?.receipt_id === id && inputs?.ticker === ticker ? inputs : null;
  const activeModule = modules[step];
  const pcaModules = [
    null,
    null,
    {
      title: 'Compress the historical summary',
      input: 'Same admitted historical information',
      action: 'Use 32 principal components fitted on the training set.',
      output: '32-component summary',
      explain:
        'The PCA reference compresses fixed summaries of the admitted input view. It does not use attention or the JEPA target encoder.',
    },
    {
      title: 'Run the linear predictor',
      input: 'Compressed history + past-only priors',
      action: 'Apply ridge regression with penalty 1.0.',
      output: 'Per-horizon mean and risk estimates',
      explain:
        'Ridge regression is the simpler statistical comparison. Its inputs and transforms were fixed during fitting; no company-specific retraining occurs here.',
    },
    {
      title: 'Calibrate the Gaussian forecast',
      input: 'Linear mean and risk estimates',
      action: 'Apply the saved Gaussian scale calibration.',
      output: 'Calibrated Gaussian return distribution',
      explain:
        'PCA-ridge uses its own fitted Gaussian forecast. It is not a neural mixture and does not receive JEPA training.',
    },
    null,
  ];
  const detail =
    pca && pcaModules[step]
      ? { ...activeModule, ...pcaModules[step] }
      : current?.model === 'jepa' && step === 4
        ? {
            ...activeModule,
            title: 'Calibrate the JEPA forecast',
            input: 'Native JEPA mixture',
            action:
              'Apply the saved component-width adjustment without blending means.',
            output: 'Calibrated JEPA return distribution',
            explain:
              'The pure JEPA arm keeps its own mean and applies its saved scale calibration. Mean blending with PCA belongs to the hybrid, not this model.',
          }
        : activeModule;
  const choose = (n: number) => {
    setStep(n);
    setPlaying(false);
  };
  return (
    <div className="model-studio model-cinema">
      <div className="studio-heading">
        <div>
          <span className="terminal-model-tag">INSIDE THE MODEL</span>
          <h1>Watch a forecast take shape.</h1>
          <p>
            From dated observations to a distribution of possible returns.
            Explore a stage, or play the whole sequence.
          </p>
        </div>
        <button className="research-button" onClick={onForecast}>
          Back to markets <ArrowUpRight size={16} />
        </button>
      </div>
      <div className="studio-context">
        <div>
          <span className="ticker-avatar">{ticker?.slice(0, 2) ?? '—'}</span>
          <strong>{ticker ?? 'Select a company'}</strong>
          <span>{modelName(current?.model ?? 'hybrid')}</span>
          <small>Saved inputs through {day(current?.record.as_of)}</small>
        </div>
        <span className="studio-illustration">
          <Info size={16} /> Illustrated computation, not recorded activations
        </span>
      </div>
      <section
        className="model-theater"
        aria-label="Interactive model architecture"
      >
        <div className="theater-controls">
          <div className="theater-transport">
            <button
              className="studio-play"
              onClick={() => {
                if (step === 5 && !playing) setStep(0);
                setPlaying((v) => !v);
              }}
            >
              {playing ? <Pause size={17} /> : <Play size={17} />}
              {playing ? 'Pause' : 'Play walkthrough'}
            </button>
            <button
              aria-label="Previous model step"
              disabled={step === 0}
              onClick={() => choose(step - 1)}
            >
              <ChevronLeft size={19} />
            </button>
            <button
              aria-label="Next model step"
              disabled={step === 5}
              onClick={() => choose(step + 1)}
            >
              <ChevronRight size={19} />
            </button>
            <button aria-label="Restart walkthrough" onClick={() => choose(0)}>
              <RotateCcw size={17} />
            </button>
            <span>
              Step <b>{step + 1}</b> of 6
            </span>
          </div>
          <div className="theater-options">
            <label>
              Speed{' '}
              <select
                aria-label="Walkthrough speed"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                <option value={6000}>Normal</option>
                <option value={3500}>Fast</option>
                <option value={9000}>Detailed</option>
              </select>
            </label>
            <label>
              <input
                type="checkbox"
                disabled={pca}
                checked={training && !pca}
                onChange={(e) => setTraining(e.target.checked)}
              />{' '}
              Show training branch
            </label>
          </div>
        </div>
        <div className="theater-main">
          <InferenceScene
            step={step}
            playing={playing}
            pca={pca}
            alias={current?.model}
            ticker={ticker}
            inputs={inspected}
            record={current?.record}
          />
          <aside className="theater-detail" aria-live="polite">
            <div className="theater-module-label">
              <activeModule.icon size={20} />
              <span>STAGE 0{step + 1}</span>
            </div>
            <h2>{detail.title}</h2>
            <p>{detail.explain}</p>
            <dl className="theater-transformation">
              <div>
                <dt>IN</dt>
                <dd>{detail.input}</dd>
              </div>
              <div>
                <dt>DO</dt>
                <dd>{detail.action}</dd>
              </div>
              <div>
                <dt>OUT</dt>
                <dd>{detail.output}</dd>
              </div>
            </dl>
            {current && (
              <InputInspector
                key={`${id}:${ticker}`}
                receipt={current.receiptId}
                ticker={current.ticker}
              />
            )}
            {error && (
              <p className="market-small">
                Saved input values could not load. The architecture explanation
                is still available.
              </p>
            )}
          </aside>
        </div>
        <nav className="theater-chapters" aria-label="Model stages">
          {modules.map((m, i) => (
            <button
              key={m.short}
              aria-label={`Step ${i + 1}: ${m.short}`}
              aria-pressed={step === i}
              className={step === i ? 'active' : step > i ? 'complete' : ''}
              onClick={() => choose(i)}
            >
              <span className="chapter-sequence">
                {step > i ? <CheckCircle2 size={17} /> : `0${i + 1}`}
              </span>
              <span>
                <strong>{m.short}</strong>
                <small>
                  {
                    [
                      '3 data sources',
                      '12 + 8 + 8 + 13 fields',
                      pca ? 'PCA: 32 components' : '42 patches → 128-D',
                      '1 / 5 / 20 sessions',
                      'Saved coefficients',
                      'Return + uncertainty',
                    ][i]
                  }
                </small>
              </span>
              {i < 5 && <ArrowRight size={15} />}
            </button>
          ))}
        </nav>
      </section>
      {training && !pca && (
        <section className="training-cutaway">
          <header>
            <span>
              <BrainCircuit size={20} /> Training, before this forecast
            </span>
            <strong>Future observations stay out of serving</strong>
          </header>
          <div className="training-lanes">
            <div>
              <small>HISTORICAL INPUTS</small>
              <div className="training-card">
                Online encoder <span>252-session history</span>
              </div>
              <ArrowRight size={20} />
              <div className="training-card">
                Predicted state <span>Company response</span>
              </div>
            </div>
            <div>
              <small>COMPLETED FUTURE</small>
              <div className="training-card target">
                EMA target encoder{' '}
                <span>Next 20-session return/activity packet</span>
              </div>
              <ArrowRight size={20} />
              <div className="training-card target">
                Target state <span>Stop gradient</span>
              </div>
            </div>
          </div>
          <div className="training-comparison">
            <span>Online → target parameters: EMA 0.995</span>
            <ArrowDown size={17} />
            <strong>State-matching loss</strong>
            <span>
              Detached completed market summary also enters this loss.
            </span>
          </div>
          <p>
            Observable forecast, conditional-return, risk and activity losses
            also train the online model. This panel explains fitting; no weights
            change while this animation plays.
          </p>
        </section>
      )}
    </div>
  );
}
