'use client';

import { useEffect, useState } from 'react';
import { Clock3 } from 'lucide-react';
import { day, generatedAfterPeriod, timestamp } from '@/lib/forecast-display';
import { forecastSessionClock } from '@/lib/serving-api';

const closeCache = new Map<string, string>();

export function ForecastDates({
  inputsThrough,
  generated,
  horizonEnd,
}: {
  inputsThrough: string;
  generated: string;
  horizonEnd: string;
}) {
  const [clock, setClock] = useState<{ session: string; close_at: string }>();
  useEffect(() => {
    let active = true;
    const cached = closeCache.get(horizonEnd);
    if (!cached) {
      void forecastSessionClock(horizonEnd)
        .then((result) => {
          closeCache.set(result.session, result.close_at);
          if (active) setClock(result);
        })
        .catch(() => {
          // Dates remain visible if the local calendar endpoint is unavailable.
        });
    }
    return () => {
      active = false;
    };
  }, [horizonEnd]);
  const close =
    closeCache.get(horizonEnd) ??
    (clock?.session === horizonEnd ? clock.close_at : undefined);
  const late = generatedAfterPeriod(generated, horizonEnd, close);
  return (
    <div className="research-forecast-dates" aria-label="Forecast dates">
      <dl>
        <div>
          <dt>Inputs through</dt>
          <dd>{day(inputsThrough)}</dd>
        </div>
        <div>
          <dt>Generated</dt>
          <dd>{timestamp(generated)}</dd>
        </div>
        <div>
          <dt>Horizon ends</dt>
          <dd>{day(horizonEnd)}</dd>
        </div>
      </dl>
      {late && (
        <div className="forecast-clock-explainer">
          <Clock3 size={18} />
          <div>
            <strong>
              Historical replay: this forecast period had already ended.
            </strong>
            <p>
              Inputs end on {day(inputsThrough)}, so this horizon ends on{' '}
              {day(horizonEnd)}. The model ran after that close. You can run
              Predict again at any time; a new forecast period requires newer
              daily inputs.
            </p>
            <small>
              New daily data are admitted after 6 p.m. New York time (4:30 a.m.
              IST in December), once the source checks pass. This model uses
              daily data, rather than intraday ticks.
            </small>
          </div>
        </div>
      )}
    </div>
  );
}
