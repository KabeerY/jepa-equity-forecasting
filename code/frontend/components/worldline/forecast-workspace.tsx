'use client';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  ArrowDownRight,
  ArrowRight,
  ChartNoAxesCombined,
  LineChart,
  LoaderCircle,
  RefreshCw,
  Workflow,
  FileJson2,
  ChevronDown,
} from 'lucide-react';
import { StockBrowser } from './stock-browser';
import { PriceChart } from './market-charts';
import { ForecastDensity } from './forecast-density';
import { ForecastDates } from './forecast-dates';
import { InputInspector } from './input-inspector';
import { useProjectExport } from './project-exports';
import { day, modelName, percent, summaryFor } from '@/lib/forecast-display';
import {
  marketQuotes,
  money,
  move,
  type MarketQuotes,
  type MarketQuote,
} from '@/lib/market-api';
import {
  forecastJob,
  forecastReceipt,
  issueForecast,
  type ForecastBatch,
  type ForecastJob,
} from '@/lib/serving-api';
import type {
  ForecastContext,
  ModelAlias,
  ProjectSection,
  ProjectSummary,
} from '@/lib/project-api';

export function ForecastWorkspace({
  project,
  requestedExample,
  onContext,
  onNavigate,
  requestedStock,
}: {
  project: ProjectSummary | null;
  requestedExample: number;
  onContext: (context: ForecastContext) => void;
  onNavigate: (section: ProjectSection) => void;
  requestedStock?: { ticker: string; request: number } | null;
}) {
  const [ticker, setTicker] = useState('AAPL');
  const [model, setModel] = useState<ModelAlias>('hybrid');
  const [batch, setBatch] = useState<ForecastBatch | null>(null);
  const [horizon, setHorizon] = useState(1);
  const [mode, setMode] = useState<'chart' | 'forecast'>('chart');
  const [quotes, setQuotes] = useState<MarketQuotes | null>(null);
  const [priceError, setPriceError] = useState('');
  const [calibrated, setCalibrated] = useState(true);
  const [refresh, setRefresh] = useState(true);
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<ForecastJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [runSummary, setRunSummary] = useState('');
  const [scope, setScope] = useState<'one' | 'all'>('one');
  const runStarted = useRef(0);
  const runScope = useRef<'one' | 'all'>('one');
  const recent = useRef(new Map<string, string>());
  const recentAll = useRef(new Map<ModelAlias, string>());
  const active = useRef(false);
  const applied = useRef(-1);
  const appliedStock = useRef(0);
  const requestedTicker = useRef('AAPL');
  const cache = useRef(new Map<string, ForecastBatch>());
  const saveExport = useProjectExport();
  const loadPrices = useCallback(async () => {
    try {
      setQuotes(await marketQuotes());
      setPriceError('');
    } catch (e) {
      setPriceError(e instanceof Error ? e.message : 'Price data unavailable.');
    }
  }, []);
  useEffect(() => {
    const timer = window.setTimeout(() => void loadPrices(), 0);
    return () => window.clearTimeout(timer);
  }, [loadPrices]);
  const accept = useCallback(
    (saved: ForecastBatch, preferred: string) => {
      const record = saved.forecasts.find(
        (f) => f.ticker === preferred && f.status === 'forecast_available',
      );
      if (!record)
        throw new Error(
          `No saved ${preferred} forecast is available in this record.`,
        );
      cache.current.set(saved.receipt_id, saved);
      setBatch(saved);
      setTicker(preferred);
      setModel(saved.model_alias as ModelAlias);
      setCalibrated(true);
      onContext({
        ticker: preferred,
        model: saved.model_alias as ModelAlias,
        receiptId: saved.receipt_id,
        record,
      });
    },
    [onContext],
  );
  const loadSaved = useCallback(
    async (alias: ModelAlias, preferred: string, id?: string) => {
      if (active.current) return;
      const receipt =
        id ??
        recent.current.get(`${alias}:${preferred}`) ??
        recentAll.current.get(alias) ??
        project?.receipts?.[alias]?.receipt_id;
      if (!receipt) {
        setError(
          'No saved forecast for this model. Generate a prediction to continue.',
        );
        return;
      }
      active.current = true;
      setBusy(true);
      setError(null);
      try {
        accept(
          cache.current.get(receipt) ?? (await forecastReceipt(receipt)),
          preferred,
        );
        setJob(null);
      } catch (e) {
        setError(
          e instanceof Error
            ? e.message
            : 'Saved forecast could not be loaded.',
        );
      } finally {
        active.current = false;
        setBusy(false);
      }
    },
    [accept, project?.receipts],
  );
  useEffect(() => {
    if (!project?.example || applied.current === requestedExample) return;
    applied.current = requestedExample;
    void loadSaved(
      project.example.model,
      project.example.ticker,
      project.example.receipt_id,
    );
  }, [project?.example, requestedExample, loadSaved]);
  useEffect(() => {
    if (!job?.id) return;
    let mounted = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const next = await forecastJob(job.id);
        if (!mounted) return;
        setJob(next);
        if (next.status === 'completed' && next.result) {
          const result = await forecastReceipt(next.result.receipt_id);
          if (!mounted) return;
          if (runScope.current === 'all') {
            recentAll.current.set(
              result.model_alias as ModelAlias,
              result.receipt_id,
            );
            for (const item of result.forecasts) {
              if (item.status === 'forecast_available')
                recent.current.set(
                  `${result.model_alias}:${item.ticker}`,
                  result.receipt_id,
                );
            }
          } else
            recent.current.set(
              `${result.model_alias}:${requestedTicker.current}`,
              result.receipt_id,
            );
          const seconds = (performance.now() - runStarted.current) / 1000;
          setRunSummary(
            `${runScope.current === 'all' ? `${result.eligible} forecasts ready · ${result.unsupported} unavailable` : `${requestedTicker.current} forecast ready`} · ${seconds.toFixed(1)}s · inputs through ${day(result.as_of)}`,
          );
          setBusy(false);
          active.current = false;
          if (
            result.forecasts.some(
              (f) =>
                f.ticker === requestedTicker.current &&
                f.status === 'forecast_available',
            )
          ) {
            accept(result, requestedTicker.current);
            setError(null);
          } else {
            setBatch(result);
            setError(
              `The run completed, but ${requestedTicker.current} is unavailable on this input snapshot. Select another company to inspect its forecast.`,
            );
          }
          setMode('forecast');
          void loadPrices();
        } else if (next.status === 'failed') {
          setError(next.error ?? 'Prediction failed. Please retry.');
          setBusy(false);
          active.current = false;
        } else timer = window.setTimeout(() => void poll(), 900);
      } catch (e) {
        if (mounted)
          setError(
            e instanceof Error
              ? e.message
              : 'Connection interrupted. Resume to check the running prediction.',
          );
      }
    };
    void poll();
    return () => {
      mounted = false;
      window.clearTimeout(timer);
    };
  }, [job?.id, retry, accept, loadPrices]);
  const rows = useMemo<MarketQuote[]>(
    () =>
      quotes?.items ??
      project?.companies.map((q) => ({
        ...q,
        close: null,
        previous_close: null,
        change: null,
      })) ??
      [],
    [quotes, project?.companies],
  );
  const company = rows.find((q) => q.ticker === ticker);
  const record =
    batch?.model_alias === model
      ? batch.forecasts.find(
          (f) => f.ticker === ticker && f.status === 'forecast_available',
        )
      : null;
  const forecast = record?.marginal_forecasts?.find(
    (f) => f.horizon_sessions === horizon,
  );
  const summary = summaryFor(forecast, calibrated);
  const select = useCallback(
    (symbol: string) => {
      if (active.current) return;
      setTicker(symbol);
      void loadSaved(model, symbol);
    },
    [loadSaved, model],
  );
  useEffect(() => {
    if (!requestedStock || appliedStock.current === requestedStock.request)
      return;
    const timer = window.setTimeout(() => {
      appliedStock.current = requestedStock.request;
      select(requestedStock.ticker);
      setMode('chart');
    }, 0);
    return () => window.clearTimeout(timer);
  }, [requestedStock, select]);
  async function run(all = false) {
    if (active.current || !company) return;
    active.current = true;
    requestedTicker.current = ticker;
    runScope.current = all ? 'all' : 'one';
    setScope(all ? 'all' : 'one');
    runStarted.current = performance.now();
    setBusy(true);
    setRunSummary('');
    setError(null);
    try {
      setJob(await issueForecast(all, model, ticker, refresh));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not start prediction.');
      active.current = false;
      setBusy(false);
    }
  }
  return (
    <div
      className="terminal-workspace"
      data-receipt-id={batch?.receipt_id}
      data-ticker={ticker}
    >
      <StockBrowser
        quotes={rows}
        selected={ticker}
        busy={busy}
        onSelect={select}
      />
      <div className="terminal-canvas">
        <div className="forecast-command-bar">
          <div className="forecast-command-label">
            <ChartNoAxesCombined size={19} />
            <span>
              Run a forecast<small>Saved models · daily inputs</small>
            </span>
          </div>
          <div className="terminal-predict-controls">
            <label>
              <span className="sr-only">Prediction model</span>
              <select
                aria-label="Forecast model"
                value={model}
                disabled={busy}
                onChange={(e) => {
                  const alias = e.target.value as ModelAlias;
                  setModel(alias);
                  void loadSaved(alias, ticker);
                }}
              >
                <option value="hybrid">JEPA + PCA</option>
                <option value="jepa">Market JEPA</option>
                <option value="pca">PCA-ridge</option>
              </select>
              <ChevronDown size={14} />
            </label>
            <button
              className="forecast-current-button"
              onClick={() => void run(false)}
              disabled={busy || !company}
            >
              {busy && scope === 'one' ? (
                <LoaderCircle size={17} className="is-spinning" />
              ) : (
                <LineChart size={17} />
              )}
              Predict {ticker}
            </button>
            <button
              className="terminal-predict"
              onClick={() => void run(true)}
              disabled={busy || !company}
            >
              {busy && scope === 'all' ? (
                <LoaderCircle size={17} className="is-spinning" />
              ) : (
                <ChartNoAxesCombined size={17} />
              )}
              Predict all
            </button>
          </div>
          <label className="terminal-refresh">
            <input
              type="checkbox"
              checked={refresh}
              disabled={busy}
              onChange={(e) => setRefresh(e.target.checked)}
            />
            <RefreshCw size={15} /> Refresh daily data first
          </label>
        </div>
        {runSummary && (
          <output className="forecast-run-summary">
            <b>Last run</b> {runSummary}
          </output>
        )}
        <div className="terminal-market-bar">
          <span>
            <i /> U.S. stocks <b>Daily close</b>
          </span>
          <span>
            {quotes
              ? day(quotes.as_of)
              : project?.qualified_source_date
                ? day(project.qualified_source_date)
                : 'Connecting to saved prices'}
          </span>
        </div>
        <div className="terminal-company">
          <div className="terminal-company-identity">
            <span className="ticker-avatar">{ticker.slice(0, 2)}</span>
            <div>
              <div>
                <h1>{ticker}</h1>
                <span>{company?.sector ?? 'U.S. equity'}</span>
              </div>
              <p>{company?.company ?? 'Loading company'}</p>
            </div>
          </div>
          <div className="terminal-price">
            <strong>
              {money(company?.close)}
              <small>USD</small>
            </strong>
            <span className={(company?.change ?? 0) >= 0 ? 'up' : 'down'}>
              {(company?.change ?? 0) >= 0 ? (
                <ArrowUpRight size={17} />
              ) : (
                <ArrowDownRight size={17} />
              )}{' '}
              {move(company?.change)} <small>last session</small>
            </span>
          </div>
        </div>
        <div className="terminal-toolbar">
          <div
            className="terminal-view-tabs"
            role="tablist"
            aria-label="Market view"
          >
            {[
              { id: 'chart', label: 'Chart', icon: LineChart },
              { id: 'forecast', label: 'Forecast', icon: ChartNoAxesCombined },
            ].map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                role="tab"
                aria-selected={mode === id}
                onClick={() => setMode(id as typeof mode)}
              >
                <Icon size={17} />
                {label}
              </button>
            ))}
          </div>
          <span className="terminal-scope-note">
            {ticker} · {modelName(model)}
          </span>
        </div>
        {error && (
          <div className="project-error" role="alert">
            {error}
            {busy && job && (
              <button
                className="research-button"
                onClick={() => setRetry((n) => n + 1)}
              >
                Resume prediction
              </button>
            )}
          </div>
        )}
        {priceError && <div className="terminal-data-note">{priceError}</div>}
        {job && busy && (
          <output className="terminal-job">
            <span>{job.message}</span>
            <progress
              aria-label="Prediction progress"
              value={job.progress}
              max={100}
            />
          </output>
        )}
        {mode === 'chart' ? (
          <PriceChart ticker={ticker} />
        ) : (
          <section className="terminal-forecast-chart">
            <div className="market-chart-toolbar">
              <div>
                <strong>Return forecast</strong>
                <small>
                  {modelName(model)} ·{' '}
                  {record
                    ? `inputs through ${day(record.as_of)}`
                    : 'Loading saved forecast'}
                </small>
              </div>
              <label className="terminal-calibrated">
                <input
                  type="checkbox"
                  checked={calibrated}
                  onChange={(e) => setCalibrated(e.target.checked)}
                />{' '}
                Calibrated
              </label>
            </div>
            {forecast ? (
              <ForecastDensity
                key={`${batch?.receipt_id}:${ticker}:${horizon}`}
                forecast={forecast}
                calibrated={calibrated}
              />
            ) : (
              <div className="market-chart-empty">
                {busy
                  ? 'Opening the selected forecast…'
                  : 'Generate a forecast to see its distribution.'}
              </div>
            )}
          </section>
        )}
        {
          <section className="terminal-prediction-summary">
            <div className="terminal-summary-heading">
              <div>
                <span className="terminal-model-tag">MODEL FORECAST</span>
                <strong>
                  {horizon === 1 ? 'Next session' : `Next ${horizon} sessions`}
                </strong>
              </div>
              <fieldset aria-label="Forecast horizon">
                {[1, 5, 20].map((h) => (
                  <button
                    key={h}
                    aria-pressed={h === horizon}
                    onClick={() => setHorizon(h)}
                  >
                    {h === 1 ? '1 session' : `${h} sessions`}
                  </button>
                ))}
              </fieldset>
            </div>
            <div className="terminal-metrics">
              <div>
                <span>Expected return</span>
                <strong
                  className={
                    (summary?.mean_capital_return ?? 0) >= 0 ? 'up' : 'down'
                  }
                >
                  {summary ? percent(summary.mean_capital_return) : '—'}
                </strong>
                <small>Mean of the return distribution</small>
              </div>
              <div>
                <span>Chance of a gain</span>
                <strong>
                  {summary
                    ? `${(summary.probability_up * 100).toFixed(1)}%`
                    : '—'}
                </strong>
                <small>Model probability, not accuracy</small>
              </div>
              <div>
                <span>Middle 80% range</span>
                <strong>
                  {summary
                    ? `${percent(summary.capital_return_p10)} to ${percent(summary.capital_return_p90)}`
                    : '—'}
                </strong>
                <small>
                  {forecast
                    ? `Horizon ends ${day(forecast.horizon_end)}`
                    : 'Pending a saved prediction'}
                </small>
              </div>
            </div>
            <div className="terminal-summary-actions">
              <div>
                {record && batch && (
                  <InputInspector
                    key={`${batch.receipt_id}:${ticker}`}
                    receipt={batch.receipt_id}
                    ticker={ticker}
                  />
                )}
                <button
                  className="research-text-button"
                  onClick={() => onNavigate('journey')}
                >
                  <Workflow size={16} /> Explore the model{' '}
                  <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </section>
        }
        {record && forecast && batch && (
          <details className="terminal-provenance">
            <summary>Forecast timing & saved record</summary>
            <ForecastDates
              inputsThrough={record.as_of}
              generated={record.issued_at ?? batch.issued_at}
              horizonEnd={forecast.horizon_end}
            />
            <button
              className="research-text-button"
              onClick={() => void saveExport('forecasts', batch)}
            >
              <FileJson2 size={15} /> Save forecast receipt
            </button>
          </details>
        )}
      </div>
    </div>
  );
}
