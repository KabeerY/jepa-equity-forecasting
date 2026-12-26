'use client';
import { useEffect, useMemo, useState } from 'react';
import { Search, Star, ArrowDownUp } from 'lucide-react';
import { money, move, type MarketQuote } from '@/lib/market-api';

export function StockBrowser({
  quotes,
  selected,
  busy,
  onSelect,
}: {
  quotes: MarketQuote[];
  selected: string;
  busy: boolean;
  onSelect: (ticker: string) => void;
}) {
  const [search, setSearch] = useState('');
  const [sector, setSector] = useState('All sectors');
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [favorites, setFavorites] = useState<string[]>([]);
  const [sort, setSort] = useState('weight');
  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        const v = JSON.parse(
          localStorage.getItem('worldline-watchlist') ?? '[]',
        );
        if (Array.isArray(v))
          setFavorites(v.filter((x) => typeof x === 'string'));
      } catch {}
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);
  const toggle = (ticker: string) => {
    const next = favorites.includes(ticker)
      ? favorites.filter((x) => x !== ticker)
      : [...favorites, ticker];
    setFavorites(next);
    try {
      localStorage.setItem('worldline-watchlist', JSON.stringify(next));
    } catch {}
  };
  const sectors = useMemo(
    () => [...new Set(quotes.map((q) => q.sector).filter(Boolean))].sort(),
    [quotes],
  );
  const rows = useMemo(
    () =>
      quotes
        .filter(
          (q) =>
            (!favoriteOnly || favorites.includes(q.ticker)) &&
            (sector === 'All sectors' || q.sector === sector) &&
            `${q.ticker} ${q.company}`
              .toLowerCase()
              .includes(search.toLowerCase()),
        )
        .sort((a, b) =>
          sort === 'name'
            ? a.ticker.localeCompare(b.ticker)
            : sort === 'change'
              ? (b.change ?? -Infinity) - (a.change ?? -Infinity)
              : (b.index_weight ?? -1) - (a.index_weight ?? -1),
        ),
    [quotes, search, sector, favoriteOnly, favorites, sort],
  );
  return (
    <aside className="stock-browser" aria-label="Stock browser">
      <div className="stock-browser-heading">
        <h2>
          Stocks <span>{quotes.length}</span>
        </h2>
        <span className="market-small">U.S. equities</span>
      </div>
      <label className="stock-search">
        <Search size={18} />
        <input
          aria-label="Search stocks"
          placeholder="Search symbol or company"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <kbd>⌕</kbd>
      </label>
      <div className="stock-list-tabs">
        <button
          className={!favoriteOnly ? 'active' : ''}
          onClick={() => setFavoriteOnly(false)}
        >
          All stocks
        </button>
        <button
          className={favoriteOnly ? 'active' : ''}
          onClick={() => setFavoriteOnly(true)}
        >
          <Star size={14} /> Watchlist <span>{favorites.length}</span>
        </button>
      </div>
      <div className="stock-list-filters">
        <select
          aria-label="Filter stocks by sector"
          value={sector}
          onChange={(e) => setSector(e.target.value)}
        >
          <option>All sectors</option>
          {sectors.map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
        <label>
          <ArrowDownUp size={13} />
          <select
            aria-label="Sort stocks"
            value={sort}
            onChange={(e) => setSort(e.target.value)}
          >
            <option value="weight">Index weight</option>
            <option value="change">Day change</option>
            <option value="name">Symbol</option>
          </select>
        </label>
      </div>
      <div className="stock-list-columns">
        <span>Symbol / company</span>
        <span>Close / change</span>
      </div>
      <ul className="stock-list" aria-label="Available stocks">
        {rows.map((q) => (
          <li
            className={`stock-row ${selected === q.ticker ? 'selected' : ''}`}
            key={q.ticker}
          >
            <button
              className="stock-pick"
              disabled={busy}
              onClick={() => onSelect(q.ticker)}
              aria-label={`Open ${q.ticker} ${q.company}`}
              aria-pressed={selected === q.ticker}
            >
              <span className="stock-symbol">
                <b>{q.ticker}</b>
                <small>{q.company}</small>
              </span>
              <span className="stock-price">
                <b>{money(q.close)}</b>
                <small
                  className={
                    q.change == null ? '' : q.change >= 0 ? 'up' : 'down'
                  }
                >
                  {move(q.change)}
                </small>
              </span>
            </button>
            <button
              className={`stock-star ${favorites.includes(q.ticker) ? 'starred' : ''}`}
              aria-label={`${favorites.includes(q.ticker) ? 'Remove' : 'Add'} ${q.ticker} ${favorites.includes(q.ticker) ? 'from' : 'to'} watchlist`}
              onClick={() => toggle(q.ticker)}
            >
              <Star
                size={14}
                fill={favorites.includes(q.ticker) ? 'currentColor' : 'none'}
              />
            </button>
          </li>
        ))}
        {!rows.length && (
          <li className="stock-list-empty">
            <Search size={24} />
            <strong>
              {favoriteOnly ? 'Your watchlist is empty' : 'No matching stocks'}
            </strong>
            <p>
              {favoriteOnly
                ? 'Tap a star beside any stock to keep it here.'
                : 'Try a different company or sector.'}
            </p>
          </li>
        )}
      </ul>
      <div className="stock-browser-bottom">
        {rows.length} {rows.length === 1 ? 'company' : 'companies'} · daily
        closing data
        <small>Default order: dated SPY holding weights</small>
      </div>
    </aside>
  );
}
