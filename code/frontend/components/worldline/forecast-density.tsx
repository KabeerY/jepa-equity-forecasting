'use client';

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { HorizonForecast } from '@/lib/serving-api';
import {
  capitalReturnCdf,
  capitalReturnDensity,
  percent,
  summaryFor,
  validMixture,
} from '@/lib/forecast-display';

export function ForecastDensity({
  forecast,
  calibrated,
}: {
  forecast: HorizonForecast;
  calibrated: boolean;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(680);
  const [threshold, setThreshold] = useState<number | null>(null);
  const id = useId().replaceAll(':', '');
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(260, entry.contentRect.width)),
    );
    if (host.current) observer.observe(host.current);
    return () => observer.disconnect();
  }, []);

  const data = summaryFor(forecast, calibrated)!;
  const mixture = calibrated
    ? (forecast.calibrated_distribution ?? forecast.raw_distribution)
    : forecast.raw_distribution;
  const plot = useMemo(() => {
    const span = Math.max(
      data.capital_return_p90 - data.capital_return_p10,
      0.01,
    );
    const low = Math.max(
      -0.99,
      Math.min(0, data.capital_return_p10 - span * 0.4),
    );
    const high = Math.max(0, data.capital_return_p90 + span * 0.4);
    const left = 12,
      right = width - 12,
      baseline = 207;
    const x = (value: number) =>
      left + ((value - low) / (high - low)) * (right - left);
    const points = validMixture(mixture)
      ? Array.from({ length: 241 }, (_, i) => {
          const value = low + ((high - low) * i) / 240;
          return { value, density: capitalReturnDensity(value, mixture) };
        })
      : [];
    const peak = Math.max(...points.map((point) => point.density), 1e-8);
    const line = points
      .map(
        (point, i) =>
          `${i ? 'L' : 'M'}${x(point.value).toFixed(2)},${(baseline - (point.density / peak) * 153).toFixed(2)}`,
      )
      .join(' ');
    return {
      low,
      high,
      x,
      left,
      right,
      baseline,
      line,
      count: width < 440 ? 4 : 6,
    };
  }, [data, mixture, width]);

  const inspected =
    threshold == null
      ? null
      : Math.max(plot.low, Math.min(plot.high, threshold));
  const below =
    inspected != null && validMixture(mixture)
      ? capitalReturnCdf(inspected, mixture)
      : null;

  return (
    <div className="research-density" ref={host}>
      <button
        type="button"
        className="research-distribution-plot"
        aria-label={`Inspect ${forecast.horizon_sessions}-session return threshold`}
        aria-describedby={`density-instructions-${id}`}
        onPointerDown={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const x = ((event.clientX - rect.left) / rect.width) * width;
          setThreshold(
            plot.low +
              ((Math.max(plot.left, Math.min(plot.right, x)) - plot.left) /
                (plot.right - plot.left)) *
                (plot.high - plot.low),
          );
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            setThreshold(inspected ?? 0);
            return;
          }
          if (event.key === 'Escape') {
            setThreshold(null);
            return;
          }
          if (event.key === 'Home' || event.key === 'End') {
            event.preventDefault();
            setThreshold(event.key === 'Home' ? plot.low : plot.high);
          }
          if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
            event.preventDefault();
            setThreshold(
              Math.max(
                plot.low,
                Math.min(
                  plot.high,
                  (inspected ?? 0) +
                    ((plot.high - plot.low) / 100) *
                      (event.key === 'ArrowLeft' ? -1 : 1),
                ),
              ),
            );
          }
        }}
      >
        <svg viewBox={`0 0 ${width} 250`} aria-hidden="true">
          <defs>
            <linearGradient id={`density-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop
                offset="0%"
                stopColor="var(--chart-area, #367866)"
                stopOpacity="0.24"
              />
              <stop
                offset="100%"
                stopColor="var(--chart-area, #367866)"
                stopOpacity="0.015"
              />
            </linearGradient>
            <clipPath id={`central-${id}`}>
              <rect
                x={plot.x(data.capital_return_p10)}
                y="25"
                width={Math.max(
                  0,
                  plot.x(data.capital_return_p90) -
                    plot.x(data.capital_return_p10),
                )}
                height="183"
              />
            </clipPath>
          </defs>
          {[0, 1, 2].map((row) => (
            <line
              key={row}
              x1={plot.left}
              x2={plot.right}
              y1={65 + row * 71}
              y2={65 + row * 71}
              stroke="var(--chart-grid, #e8ece7)"
              strokeDasharray={row === 2 ? undefined : '3 5'}
            />
          ))}
          <line
            x1={plot.x(0)}
            x2={plot.x(0)}
            y1="28"
            y2={plot.baseline}
            stroke="var(--chart-reference, #a5b2aa)"
            strokeDasharray="4 5"
          />
          {plot.line ? (
            <>
              <path
                d={`${plot.line} L${plot.right},${plot.baseline} L${plot.left},${plot.baseline} Z`}
                fill={`url(#density-${id})`}
              />
              <path
                d={`${plot.line} L${plot.right},${plot.baseline} L${plot.left},${plot.baseline} Z`}
                fill="var(--chart-area, #367866)"
                fillOpacity="0.12"
                clipPath={`url(#central-${id})`}
              />
              <path
                d={plot.line}
                stroke="var(--chart-line, #2a6857)"
                strokeWidth="2.4"
                fill="none"
                strokeLinecap="round"
              />
            </>
          ) : (
            <>
              <rect
                x={plot.x(data.capital_return_p10)}
                y="95"
                width={
                  plot.x(data.capital_return_p90) -
                  plot.x(data.capital_return_p10)
                }
                height="42"
                rx="8"
                fill="var(--chart-area, #d8e8df)"
              />
              <line
                x1={plot.x(data.capital_return_p10)}
                x2={plot.x(data.capital_return_p90)}
                y1="116"
                y2="116"
                stroke="var(--chart-line, #2a6857)"
                strokeWidth="2"
              />
            </>
          )}
          <line
            x1={plot.x(data.capital_return_p50)}
            x2={plot.x(data.capital_return_p50)}
            y1="33"
            y2={plot.baseline}
            stroke="var(--chart-line, #2a6857)"
            strokeWidth="1.5"
            strokeDasharray="3 4"
          />
          <rect
            x={Math.max(
              10,
              Math.min(width - 130, plot.x(data.capital_return_p50) - 59),
            )}
            y="8"
            width="118"
            height="25"
            rx="6"
            fill="var(--chart-label-bg, #edf4ef)"
          />
          <text
            x={Math.max(
              69,
              Math.min(width - 71, plot.x(data.capital_return_p50)),
            )}
            y="25"
            textAnchor="middle"
            fill="var(--chart-label-text, #245847)"
            fontSize="12"
            fontWeight="600"
          >
            Median {percent(data.capital_return_p50)}
          </text>
          {inspected != null && (
            <>
              <line
                x1={plot.x(inspected)}
                x2={plot.x(inspected)}
                y1="40"
                y2={plot.baseline}
                stroke="var(--chart-threshold, #9b783f)"
                strokeWidth="1.5"
              />
              <circle
                cx={plot.x(inspected)}
                cy={plot.baseline}
                r="4"
                fill="var(--chart-threshold, #9b783f)"
              />
            </>
          )}
          {Array.from({ length: plot.count }, (_, i) => {
            const value =
              plot.low + ((plot.high - plot.low) * i) / (plot.count - 1);
            return (
              <text
                key={i}
                x={plot.x(value)}
                y="235"
                textAnchor={
                  i === 0 ? 'start' : i === plot.count - 1 ? 'end' : 'middle'
                }
                fill="var(--chart-axis, #526555)"
                fontSize="12"
              >
                {percent(value, 0)}
              </text>
            );
          })}
        </svg>
      </button>
      <div className="research-chart-legend">
        <span>
          <i className="legend-area" />
          {plot.line ? 'Return distribution' : 'Forecast range'}
        </span>
        <span>
          <i className="legend-band" />
          Central 80% interval
        </span>
        <span>
          <i className="legend-dash" />
          Median
        </span>
      </div>
      <div
        className={`research-chart-inspector ${inspected != null ? 'is-inspecting' : ''}`}
        aria-live="polite"
        id={`density-instructions-${id}`}
      >
        {inspected == null ? (
          <span>
            Click the chart to inspect a return threshold. Arrow keys work too.{' '}
            <span aria-hidden="true">↗</span>
          </span>
        ) : (
          <>
            <span>
              At <strong>{percent(inspected)}</strong> return
            </span>
            {below != null ? (
              <span>
                <strong>{((1 - below) * 100).toFixed(1)}%</strong> probability
                above <span className="research-inspector-divider">·</span>{' '}
                {(below * 100).toFixed(1)}% below
              </span>
            ) : (
              <span>Full distribution not supplied for this forecast</span>
            )}
            <button onClick={() => setThreshold(null)}>Reset</button>
          </>
        )}
      </div>
    </div>
  );
}
