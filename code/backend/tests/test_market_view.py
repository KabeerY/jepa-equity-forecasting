import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from worldline_api.market_view import market_history, market_quotes


def source(root):
    runtime = root / 'data/runtime/serving'
    inputs = runtime / 'example/inputs'
    inputs.mkdir(parents=True)
    meta = {'sessions': ['2026-12-02', '2026-12-03', '2026-12-04'],
            'tickers': ['AAA', 'BBB'], 'source_version': 'qualified-test'}
    (inputs / 'source.json').write_text(json.dumps(meta))
    (runtime / 'latest_admitted.json').write_text(json.dumps({'source': str(inputs), 'as_of': '2026-12-04'}))
    np.save(inputs / 'close.npy', [[10., 20.], [11., np.nan], [12., 22.]])
    np.save(inputs / 'unsafe_transition.npy', [[False, False], [False, False], [True, False]])
    companies = [{'ticker': 'AAA', 'company': 'A', 'sector': 'Tech', 'index_weight': .1},
                 {'ticker': 'BBB', 'company': 'B', 'sector': 'Other', 'index_weight': None}]
    return SimpleNamespace(data_dir=root / 'data'), companies, inputs


def test_quotes_keep_cohort_missingness_and_corporate_action_boundaries(tmp_path):
    settings, companies, inputs = source(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    quotes = market_quotes(settings, companies)
    assert quotes['as_of'] == '2026-12-04'
    assert quotes['items'][0]['close'] == 12
    assert quotes['items'][0]['change'] is None  # unsafe capital transition
    assert quotes['items'][1]['change'] is None  # no previous session, no forward fill
    assert [q['ticker'] for q in market_quotes(settings, companies[:1])['items']] == ['AAA']
    history = market_history(settings, 'BBB', companies)
    assert history['history'][1]['close'] is None
    assert history['history'][-1]['date'] == quotes['as_of']
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_returns_use_adjacent_observations_and_reject_outside_company(tmp_path):
    settings, companies, inputs = source(tmp_path)
    np.save(inputs / 'unsafe_transition.npy', np.zeros((3, 2), dtype=bool))
    assert market_quotes(settings, companies)['items'][0]['change'] == pytest.approx(12 / 11 - 1)
    with pytest.raises(KeyError):
        market_history(settings, 'BBB', companies[:1])


def test_source_cannot_cross_admission_clock_or_escape_serving_folder(tmp_path):
    settings, companies, inputs = source(tmp_path)
    pointer = inputs.parents[1] / 'latest_admitted.json'
    value = json.loads(pointer.read_text())
    value['as_of'] = '2026-12-03'
    pointer.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='dates'):
        market_quotes(settings, companies)
    value['source'] = str(tmp_path)
    pointer.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='outside'):
        market_quotes(settings, companies)


def test_source_only_project_has_no_invented_quotes(tmp_path):
    with pytest.raises(ValueError, match='No qualified'):
        market_quotes(SimpleNamespace(data_dir=tmp_path), [])
