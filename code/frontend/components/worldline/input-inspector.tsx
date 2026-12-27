'use client';

import { useProjectExport } from '@/components/worldline/project-exports';

import { useRef, useState, useEffect } from 'react';
import {
  ArrowDownToLine,
  CheckCircle2,
  Database,
  Eye,
  Layers3,
  LoaderCircle,
  Search,
  TriangleAlert,
} from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { day } from '@/lib/forecast-display';
import {
  inspectForecastInputs,
  type InputFeature,
  type InputInspection,
} from '@/lib/serving-api';

export function InputInspector({
  receipt,
  ticker,
}: {
  receipt: string;
  ticker: string;
}) {
  const saveExport = useProjectExport();
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<InputInspection | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [group, setGroup] = useState('stock');
  const [query, setQuery] = useState('');
  const [scaled, setScaled] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const [saveFailed, setSaveFailed] = useState(false);
  const mounted = useRef(true);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  async function inspect() {
    setOpen(true);
    if (data || loading) return;
    setLoading(true);
    setError(null);
    try {
      const result = await inspectForecastInputs(receipt, ticker);
      if (mounted.current) setData(result);
    } catch (e) {
      if (mounted.current)
        setError(
          e instanceof Error ? e.message : 'Could not load model inputs.',
        );
    } finally {
      if (mounted.current) setLoading(false);
    }
  }
  async function saveInputs() {
    if (!data) return;
    const path = await saveExport('inputs', data);
    if (!mounted.current) return;
    setSavedPath(path ?? null);
    setSaveFailed(!path);
  }
  const active = data?.groups.find((item) => item.key === group);
  const rows =
    active?.features.filter((item) =>
      `${item.label} ${item.key} ${item.description}`
        .toLowerCase()
        .includes(query.toLowerCase()),
    ) ?? [];
  function value(feature: InputFeature) {
    if (!feature.available) return 'Missing';
    if (scaled) return feature.model_value.toFixed(4);
    if (feature.raw_value == null) return 'Missing';
    return feature.unit === 'percent'
      ? `${(feature.raw_value * 100).toFixed(3)}%`
      : feature.raw_value.toLocaleString('en-GB', { maximumFractionDigits: 5 });
  }
  return (
    <>
      <button
        ref={trigger}
        className="research-button"
        onClick={() => void inspect()}
      >
        <Eye size={15} /> View model inputs
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="research-input-dialog" finalFocus={trigger}>
          <DialogHeader>
            <span className="research-kicker">
              WHAT THE MODEL ACTUALLY READS
            </span>
            <DialogTitle>{ticker} · model inputs</DialogTitle>
            <DialogDescription>
              {data
                ? `Forecast data through ${day(data.as_of)}. These values belong to this saved forecast, not a newer market snapshot.`
                : 'Inspect the dated values, availability masks and historical window used by this forecast.'}
            </DialogDescription>
          </DialogHeader>
          {loading ? (
            <div className="research-empty">
              <LoaderCircle className="is-spinning" size={28} />
              <h3>Reading the forecast inputs…</h3>
            </div>
          ) : error ? (
            <div className="research-notice is-error" role="alert">
              <TriangleAlert size={18} />
              <div>
                <strong>Inputs are unavailable</strong>
                <p>{error}</p>
              </div>
              <button
                className="research-button"
                onClick={() => void inspect()}
              >
                Try again
              </button>
            </div>
          ) : (
            data && (
              <>
                <div className="research-input-overview">
                  <div>
                    <Layers3 size={18} />
                    <span>
                      History window
                      <strong>{data.history_sessions} trading days</strong>
                      <small>
                        {day(data.history_start)} — {day(data.history_end)}
                      </small>
                    </span>
                  </div>
                  <div>
                    <Database size={18} />
                    <span>
                      Feature families
                      <strong>
                        12 company · 8 market · 8 financial · 13 risk
                      </strong>
                      <small>
                        Missingness and age channels are also included.
                      </small>
                    </span>
                  </div>
                  <button
                    className="research-button"
                    onClick={() => void saveInputs()}
                  >
                    <ArrowDownToLine size={15} /> Save full inputs
                  </button>
                </div>
                {savedPath && (
                  <output>
                    Saved in the project folder: <code>{savedPath}</code>
                  </output>
                )}
                {saveFailed && (
                  <p role="alert">
                    Inputs could not be saved. Check the connection to the local
                    API and try again.
                  </p>
                )}
                <div
                  className="research-input-family-tabs"
                  aria-label="Input feature families"
                >
                  {data.groups.map((item) => (
                    <button
                      key={item.key}
                      aria-pressed={group === item.key}
                      onClick={() => {
                        setGroup(item.key);
                        setQuery('');
                      }}
                    >
                      <span>{item.title}</span>
                      <strong>
                        {
                          item.features.filter((feature) => feature.available)
                            .length
                        }
                        <small> / {item.features.length} available</small>
                      </strong>
                    </button>
                  ))}
                </div>
                <div className="research-input-toolbar">
                  <div>
                    <h3>{active?.title}</h3>
                    <p>{active?.description}</p>
                  </div>
                  <label>
                    <input
                      type="checkbox"
                      checked={scaled}
                      onChange={(e) => setScaled(e.target.checked)}
                    />{' '}
                    Show model-scaled values
                  </label>
                </div>
                <label className="research-search research-input-search">
                  <Search size={15} />
                  <input
                    aria-label="Search model input features"
                    placeholder="Search features…"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <div className="research-input-table">
                  <table className="research-table">
                    <thead>
                      <tr>
                        <th scope="col">Feature / meaning</th>
                        <th scope="col" className="numeric">
                          {scaled ? 'Model-scaled value' : 'Latest value'}
                        </th>
                        <th scope="col">Availability</th>
                        <th scope="col">
                          {group === 'facts'
                            ? 'Filing age'
                            : 'Observed history'}
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((feature) => (
                        <tr key={feature.key}>
                          <td>
                            <strong>{feature.label}</strong>
                            <p>{feature.description}</p>
                            <code>{feature.key}</code>
                          </td>
                          <td className="numeric">{value(feature)}</td>
                          <td>
                            <span
                              className={`research-status ${feature.available ? 'is-available' : 'is-unsupported'}`}
                            >
                              <i />
                              {feature.available ? 'Available' : 'Masked out'}
                            </span>
                          </td>
                          <td>
                            {group === 'facts' ? (
                              <>
                                {feature.publication_age_days == null
                                  ? 'No known filing'
                                  : `${feature.publication_age_days} days`}
                                <small>
                                  {feature.filing_date
                                    ? `Filed ${day(feature.filing_date)}`
                                    : 'Not treated as zero economic value'}
                                </small>
                              </>
                            ) : feature.observed_sessions != null ? (
                              <>
                                {feature.observed_sessions} / 252 sessions
                                <small>
                                  Latest{' '}
                                  {day(
                                    feature.last_observed_session ?? undefined,
                                  )}
                                </small>
                              </>
                            ) : (
                              <span>Past-only risk reference</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!rows.length && (
                    <div className="research-empty research-table-empty">
                      <Search size={24} />
                      <h3>No matching features</h3>
                    </div>
                  )}
                </div>
                <div className="research-input-explainer">
                  <CheckCircle2 size={18} />
                  <p>
                    <strong>Missing does not mean zero.</strong> The model
                    receives a separate mask for missing inputs.{' '}
                    {scaled
                      ? data.normalization
                      : 'Turn on model-scaled values to see the fit-normalized numerical input.'}{' '}
                    Extra stored channels and filing memory are disabled in the
                    retained model view.
                  </p>
                </div>
                <details className="research-input-technical">
                  <summary>Technical details & exact tensor shapes</summary>
                  <div>
                    <p>
                      View: {data.view}. No future targets are included in this
                      export.
                    </p>
                    <p>
                      Stored channels excluded:{' '}
                      {data.excluded_stored_channels.stock} company,{' '}
                      {data.excluded_stored_channels.context} market,{' '}
                      {data.excluded_stored_channels.facts} financial.
                    </p>
                    <code>{data.source_version}</code>
                    <code>{data.model_id}</code>
                    <p>
                      The full JSON contains the exact normalized history
                      tensors, masks, publication/period ages, prior, driver
                      risk and loading inputs.
                    </p>
                  </div>
                </details>
              </>
            )
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
