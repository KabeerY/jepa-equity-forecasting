'use client';
import { useEffect, useMemo, useState, useCallback } from 'react';
import type { EChartsOption } from 'echarts';
import { EChart } from './e-chart';
import {
  marketHistory,
  money,
  move,
  type MarketHistory,
  type MarketQuote,
} from '@/lib/market-api';
import { day } from '@/lib/forecast-display';

export function PriceChart({ ticker }: { ticker: string }) {
  const [history, setHistory] = useState<MarketHistory | null>(null);
  const [error, setError] = useState('');
  const [range, setRange] = useState(126);
  useEffect(() => {
    let active = true;
    marketHistory(ticker)
      .then((d) => {
        if (active) {
          setHistory(d);
          setError('');
        }
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [ticker]);
  const valid = history?.ticker === ticker ? history : null;
  const rows = useMemo(
    () => valid?.history.slice(-range) ?? [],
    [valid, range],
  );
  const first = rows.find((r) => r.close != null)?.close;
  const last = rows.at(-1)?.close;
  const change = first && last ? last / first - 1 : null;
  const option = useMemo<EChartsOption>(
    () => ({
      animationDuration: 450,
      backgroundColor: 'transparent',
      textStyle: { fontFamily: 'Arial', fontSize: 14 },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross' },
        valueFormatter: (v) => money(Number(v)),
      },
      grid: { left: 18, right: 65, top: 30, bottom: 45, containLabel: true },
      xAxis: {
        type: 'category',
        data: rows.map((r) => r.date),
        boundaryGap: false,
        axisLine: { lineStyle: { color: '#a5b5a9' } },
        axisTick: { show: false },
        axisLabel: {
          fontSize: 13,
          color: '#526555',
          formatter: (v: string) =>
            new Date(v + 'T12:00:00').toLocaleDateString('en-US', {
              month: 'short',
              day: 'numeric',
            }),
        },
      },
      yAxis: {
        type: 'value',
        position: 'right',
        scale: true,
        splitNumber: 5,
        axisLabel: { fontSize: 13, color: '#526555' },
        splitLine: { lineStyle: { color: '#e2e8dc', type: 'dashed' } },
      },
      series: [
        {
          name: 'Comparable close (USD)',
          type: 'line',
          showSymbol: false,
          connectNulls: false,
          lineStyle: { width: 2.5, color: '#2d705b' },
          itemStyle: { color: '#2d705b' },
          areaStyle: { color: '#2d705b', opacity: 0.1 },
          data: rows.map((r) => (r.unsafe_transition ? null : r.close)),
        },
      ],
    }),
    [rows],
  );
  return (
    <section className="market-price-chart">
      <div className="market-chart-toolbar">
        <div>
          <strong>Price history</strong>
          <span className={change != null && change < 0 ? 'down' : 'up'}>
            {move(change)} <small>in selected range</small>
          </span>
        </div>
        <fieldset aria-label="Price chart range">
          {[
            [21, '1M'],
            [63, '3M'],
            [126, '6M'],
            [252, '1Y'],
          ].map(([n, label]) => (
            <button
              key={n}
              aria-pressed={range === n}
              onClick={() => setRange(Number(n))}
            >
              {label}
            </button>
          ))}
        </fieldset>
      </div>
      {error ? (
        <div className="market-chart-empty">{error}</div>
      ) : valid ? (
        <EChart
          option={option}
          className="market-price-canvas"
          label={`${ticker} daily closing price chart`}
        />
      ) : (
        <div className="market-chart-empty">
          Loading {ticker} price history…
        </div>
      )}
      <div className="market-chart-foot">
        <span>Daily closes · {valid ? day(valid.as_of) : 'Loading'}</span>
        <span>Comparable-capital prices in USD · not live quotes</span>
      </div>
    </section>
  );
}

export function MarketHeatmap({
  quotes,
  onSelect,
}: {
  quotes: MarketQuote[];
  onSelect: (ticker: string) => void;
}) {
  const option = useMemo<EChartsOption>(() => {
    const sectors = new Map<string, MarketQuote[]>();
    for (const q of quotes)
      sectors.set(q.sector || 'Other', [
        ...(sectors.get(q.sector || 'Other') ?? []),
        q,
      ]);
    const color = (n: number | null) =>
      n == null
        ? '#73818a'
        : n > 0.02
          ? '#167558'
          : n > 0
            ? '#3b8a70'
            : n < -0.02
              ? '#b64b58'
              : n < 0
                ? '#ab737b'
                : '#73818a';
    return {
      animationDuration: 350,
      tooltip: {
        formatter: (p: unknown) => {
          const data = (
            p as {
              data?: {
                ticker?: string;
                name?: string;
                close?: number;
                change?: number;
              };
            }
          ).data;
          return data?.ticker
            ? `${data.ticker}<br/>Close: ${money(data.close)} USD<br/>Day: ${move(data.change)}`
            : (data?.name ?? '');
        },
      },
      series: [
        {
          type: 'treemap',
          top: 8,
          left: 8,
          right: 8,
          bottom: 8,
          roam: false,
          nodeClick: false,
          breadcrumb: { show: false },
          upperLabel: {
            show: true,
            formatter: '{b}',
            height: 28,
            fontSize: 13,
            color: '#fff',
          },
          label: {
            show: true,
            fontSize: 15,
            fontWeight: 600,
            formatter: (p: unknown) => {
              const q = (p as { data: MarketQuote }).data;
              return q.ticker ? `${q.ticker}\n${move(q.change)}` : '';
            },
          },
          itemStyle: {
            borderColor: 'transparent',
            borderWidth: 3,
            gapWidth: 3,
          },
          levels: [
            { itemStyle: { borderWidth: 0, gapWidth: 6 } },
            {
              itemStyle: {
                borderWidth: 2,
                borderColor: '#283c43',
                gapWidth: 2,
              },
              upperLabel: {
                show: true,
                formatter: '{b}',
                height: 28,
                color: '#fff',
                fontSize: 13,
              },
              label: { show: false },
            },
            {
              label: { show: true },
              itemStyle: { borderWidth: 1, gapWidth: 1 },
            },
          ],
          data: [...sectors].map(([name, list]) => ({
            name,
            children: list.map((q) => ({
              ...q,
              name: q.ticker,
              value: Math.max(q.index_weight ?? 0, 0.00025),
              itemStyle: { color: color(q.change) },
            })),
          })),
        },
      ],
    } as EChartsOption;
  }, [quotes]);
  const click = useCallback(
    (e: { name?: string }) => {
      if (e.name && quotes.some((q) => q.ticker === e.name)) onSelect(e.name);
    },
    [onSelect, quotes],
  );
  return (
    <section className="market-map">
      <div className="market-chart-toolbar">
        <div>
          <strong>Market heatmap</strong>
          <small>Click a company to open its chart</small>
        </div>
        <span className="market-map-key">
          <i className="negative" /> Declining <i /> Advancing
        </span>
      </div>
      <EChart
        option={option}
        onPointClick={click}
        className="market-map-canvas"
        label="Stock heatmap grouped by sector"
      />
      <div className="market-chart-foot">
        Color: one-session price change · Size: dated SPY weight (minimum
        visible tile for unweighted names)
      </div>
    </section>
  );
}
