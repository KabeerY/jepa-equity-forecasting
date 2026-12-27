import assert from 'node:assert/strict';
import test from 'node:test';
import {
  percent,
  returnTone,
  generatedAfterPeriod,
} from '../lib/forecast-display.ts';

test('displayed zero has no directional sign or colour', () => {
  for (const value of [
    0, -0, 0.000002984939923900143, -0.000002984939923900143,
  ]) {
    assert.equal(percent(value), '0.00%');
    assert.equal(returnTone(value), 'research-neutral');
  }
  assert.equal(percent(0.009553505118416128), '+0.96%');
  assert.equal(returnTone(0.009553505118416128), 'research-positive');
  assert.equal(percent(-0.1119), '−11.19%');
  assert.equal(returnTone(-0.1119), 'research-negative');
});

test('missing values and different displayed precisions stay neutral when appropriate', () => {
  for (const value of [undefined, NaN, Infinity]) {
    assert.equal(percent(value), '—');
    assert.equal(returnTone(value), 'research-neutral');
  }
  assert.equal(percent(0.000049, 2), '0.00%');
  assert.equal(returnTone(0.000049, 3), 'research-positive');
});

test('a receipt generated after the actual cash close is marked late', () => {
  const end = '2026-12-01';
  const close = '2026-12-01T21:00:00+00:00';
  assert.equal(generatedAfterPeriod('2026-12-01T20:59:59Z', end, close), false);
  assert.equal(generatedAfterPeriod('2026-12-01T21:00:01Z', end, close), true);
  assert.equal(generatedAfterPeriod('2026-12-02T17:47:51Z', end, close), true);
});

test('half-days use the supplied exchange close rather than a fixed 16:00 clock', () => {
  assert.equal(
    generatedAfterPeriod(
      '2026-11-27T19:00:00Z',
      '2026-11-27',
      '2026-11-27T18:00:00Z',
    ),
    true,
  );
  assert.equal(
    generatedAfterPeriod(
      '2026-11-27T17:59:59Z',
      '2026-11-27',
      '2026-11-27T18:00:00Z',
    ),
    false,
  );
});

test('missing calendar data preserves uncertainty on the same NY date', () => {
  assert.equal(
    generatedAfterPeriod('2026-12-02T02:00:00Z', '2026-12-01'),
    null,
  );
  assert.equal(
    generatedAfterPeriod('2026-12-02T17:47:51Z', '2026-12-01'),
    true,
  );
  assert.equal(
    generatedAfterPeriod('2026-11-30T23:00:00Z', '2026-12-01'),
    false,
  );
  // A stale clock for another selected horizon cannot determine this one.
  assert.equal(
    generatedAfterPeriod(
      '2026-12-01T20:00:00Z',
      '2026-12-01',
      '2026-12-07T21:00:00Z',
    ),
    null,
  );
  assert.equal(generatedAfterPeriod('invalid', '2026-12-01'), null);
  assert.equal(generatedAfterPeriod(undefined, undefined), null);
});
