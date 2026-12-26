import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from worldline_api import input_inspection
from worldline_final_build.inputs import InputSnapshot


@pytest.fixture
def inspection_fixture(tmp_path, monkeypatch):
    release, runtime = tmp_path / 'release', tmp_path / 'runtime'
    folder = release / 'models' / 'jepa'
    source = folder / 'inputs'
    source.mkdir(parents=True)
    runtime.mkdir()
    sessions = pd.bdate_range('2025-01-02', periods=253).strftime('%Y-%m-%d').tolist()
    arrays = {
        'stock': np.full((253, 1, 13), .01, np.float32),
        'context': np.full((253, 40), .02, np.float32),
        'facts': np.full((253, 1, 12), .1, np.float32),
        'prior': np.full((253, 1, 13), .2, np.float32),
        'facts_publication_age': np.full((253, 1, 12), 30, np.int32),
        'facts_period_age': np.full((253, 1, 12), 60, np.int32),
        'filing_memory': np.full((253, 1, 4), -1, np.int32),
        'loading_counts': np.full((253, 1), 252, np.int32),
        'close': np.full((253, 1), 100, np.float32),
        'sigma_daily': np.full((253, 1), .02, np.float32),
        'factor_rms': np.full((253, 3), .01, np.float32),
    }
    arrays['stock'][251, 0, 9] = np.nan
    arrays['facts'][251, 0, 1] = np.nan
    arrays['stock'][..., 12] = 99
    arrays['context'][..., 8:] = 99
    arrays['facts'][..., 8:] = 99
    for key, value in arrays.items():
        np.save(source / (key + '.npy'), value)
    meta = {'arrays': {key: key + '.npy' for key in arrays}, 'sessions': sessions,
            'tickers': ['AAA'], 'ciks': ['0000000001'], 'issuer_split': ['fit'],
            'segment': [0] * 253, 'exchange_calendar': sessions, 'source_version': 'fixture_v1',
            'contains_training_targets': False}
    (source / 'source.json').write_text(json.dumps(meta))
    normal = {key: {'center': [0] * width, 'scale': [1] * width}
              for key, width in [('stock', 13), ('context', 40), ('facts', 12), ('prior', 13)]}
    (folder / 'normalization.json').write_text(json.dumps(normal))
    (release / 'registry.json').write_text(json.dumps({'aliases': {'jepa': 'model1'}, 'models': {'model1': 'models/jepa'}}))
    record = {'ticker': 'AAA', 'as_of': sessions[251], 'status': 'forecast_available'}
    receipt = {'receipt_id': 'fixture_receipt', 'model_alias': 'jepa', 'model_id': 'model1',
               'issued_at': sessions[251] + 'T23:00:00Z', 'source_version': 'fixture_v1',
               'refresh': {'source': str(source)}, 'forecasts': [record]}
    monkeypatch.setattr(input_inspection, '_snapshot_class', lambda _: InputSnapshot)
    return receipt, release, runtime, source, arrays


def read_fixture(value):
    receipt, release, runtime, _, _ = value
    return input_inspection.inspect_saved_inputs(receipt, 'AAA', release=release, runtime=runtime)


def test_inspection_matches_actual_retained_view_and_missing_masks(inspection_fixture):
    result = read_fixture(inspection_fixture)
    assert result['used_feature_counts'] == {'stock': 12, 'context': 8, 'facts': 8, 'prior': 13}
    assert result['excluded_stored_channels'] == {'stock': 1, 'context': 32, 'facts': 4}
    missing = result['groups'][0]['features'][9]
    assert missing['raw_value'] is None and missing['model_value'] == 0
    assert missing['available'] is False and missing['observed_sessions'] == 251
    h = result['model_input_tensors']['history']
    assert np.asarray(h['stock']).shape == (252, 13)
    assert not np.asarray(h['stock_mask'])[:, 12:].any()
    assert not np.asarray(h['context_mask'])[:, 8:].any()
    assert not np.asarray(h['facts_mask'])[8:].any()
    assert not np.asarray(h['filing_available']).any()
    assert (np.asarray(h['context'])[:, 8:] == 0).all()
    json.dumps(result, allow_nan=False)


def test_future_rows_cannot_change_the_receipt_input_view(inspection_fixture):
    before = read_fixture(inspection_fixture)
    _, _, _, source, arrays = inspection_fixture
    for key, values in arrays.items():
        values[-1] = 777
        np.save(source / (key + '.npy'), values)
    after = read_fixture(inspection_fixture)
    assert before == after
    assert after['history_end'] == after['as_of']
    assert after['future_information_included'] is False


@pytest.mark.parametrize('invalid_version', [False, True])
def test_inspection_releases_mappings_even_after_rejection(inspection_fixture, monkeypatch, invalid_version):
    mappings = []

    def snapshot_class(_):
        def open_snapshot(*args):
            snapshot = InputSnapshot(*args)
            mappings.extend(value._mmap for value in snapshot.arrays.values())
            return snapshot
        return open_snapshot

    monkeypatch.setattr(input_inspection, '_snapshot_class', snapshot_class)
    if invalid_version:
        inspection_fixture[0]['source_version'] = 'wrong-version'
        with pytest.raises(ValueError, match='version'):
            read_fixture(inspection_fixture)
    else:
        read_fixture(inspection_fixture)
    assert mappings and all(mapping.closed for mapping in mappings)


def test_inspection_rejects_version_mismatch_and_untrusted_paths(inspection_fixture, tmp_path):
    receipt, release, runtime, _, _ = inspection_fixture
    receipt['source_version'] = 'another_version'
    with pytest.raises(ValueError, match='version'):
        read_fixture(inspection_fixture)
    receipt['refresh']['source'] = str(tmp_path / 'outside_source')
    with pytest.raises(ValueError, match='permitted'):
        input_inspection.inspect_saved_inputs(receipt, 'AAA', release=release, runtime=runtime)


def test_inspection_refuses_unknown_symbols_and_target_snapshots(inspection_fixture):
    receipt, release, runtime, source, _ = inspection_fixture
    with pytest.raises(KeyError):
        input_inspection.inspect_saved_inputs(receipt, 'UNKNOWN', release=release, runtime=runtime)
    meta = json.loads((source / 'source.json').read_text())
    meta['contains_training_targets'] = True
    (source / 'source.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='training targets'):
        read_fixture(inspection_fixture)
