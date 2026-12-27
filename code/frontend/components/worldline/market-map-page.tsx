'use client';
import { useEffect, useState } from 'react';
import { Grid2X2, ArrowUpRight } from 'lucide-react';
import { MarketHeatmap } from './market-charts';
import { marketQuotes, type MarketQuotes } from '@/lib/market-api';
import { day } from '@/lib/forecast-display';
export function MarketMapPage({
  onSelect,
}: {
  onSelect: (ticker: string) => void;
}) {
  const [quotes, setQuotes] = useState<MarketQuotes | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    marketQuotes()
      .then((q) => {
        if (active) setQuotes(q);
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, []);
  return (
    <div className="market-map-page">
      <div className="project-section-title">
        <div>
          <span className="project-eyebrow">
            <Grid2X2 size={15} /> THE MARKET AT A GLANCE
          </span>
          <h1>One market. Many moving parts.</h1>
          <p>
            Explore the supported companies by sector. Open any tile to see its
            chart and forecast.
          </p>
        </div>
        <span className="project-tag">
          {quotes
            ? `${quotes.items.length} stocks · ${day(quotes.as_of)}`
            : 'Reading saved prices…'}
        </span>
      </div>
      {error && (
        <p role="alert" className="project-error">
          {error}
        </p>
      )}
      {quotes && (
        <>
          <MarketHeatmap quotes={quotes.items} onSelect={onSelect} />
          <p className="market-map-page-note">
            <ArrowUpRight size={16} /> Select a stock to return to Markets ·
            dated daily closes, rather than live quotes.
          </p>
        </>
      )}
    </div>
  );
}
