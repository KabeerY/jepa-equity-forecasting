import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from fastapi import FastAPI
from fastapi.testclient import TestClient

from worldline_api.project_presentation import presentation_router
from worldline_api.settings import Settings
import worldline_api.project_presentation as presentation


def fixture_client(root):
    settings = Settings(project_root=root, data_dir=root / 'data', artifact_dir=root / 'artifacts')
    app = FastAPI()
    app.include_router(presentation_router(settings))
    return TestClient(app)


def test_source_only_project_has_no_fabricated_support_or_results(tmp_path):
    before = list(tmp_path.rglob('*'))
    with fixture_client(tmp_path) as client:
        summary = client.get('/api/v1/project/summary').json()
        assert summary['coverage']['supported'] is None
        assert summary['companies'] == [] and summary['example'] is None
        assert 'registered_days' not in summary and 'scored_days' not in summary
        assert summary['receipts'] == {} and summary['source_version'] is None
        assert client.get('/api/v1/evaluation/summary').status_code == 404
        assert sum(g['count'] for g in summary['model']['feature_groups']) == 41
        assert client.get('/api/v1/market/quotes').status_code == 503
        assert client.get('/api/v1/market/history/UNKNOWN').status_code == 404
        assert client.get('/api/v1/market/history/UNKNOWN?limit=1261').status_code == 422
    assert list(tmp_path.rglob('*')) == before


def admitted_fixture(root):
    runtime = root / 'data/runtime/serving'
    source = runtime / 'fixture/inputs'
    source.mkdir(parents=True)
    names = ['AAPL', 'BBB', 'CCC', 'DDD', 'EEE']
    sessions = np.busday_offset(np.datetime64('2026-01-02'), np.arange(252)).astype(str).tolist()
    meta = {'sessions': sessions, 'tickers': names, 'source_version': 'qualified-fixture',
            'contains_training_targets': False, 'ciks': list(range(5)),
            'issuer_split': ['fit'] * 5, 'segment': [0] * 252,
            'exchange_calendar': sessions,
            'arrays': {'close': 'close.npy', 'stock': 'stock.npy', 'prior': 'prior.npy'}}
    (source / 'source.json').write_text(json.dumps(meta))
    (runtime / 'latest_admitted.json').write_text(json.dumps({'source': str(source), 'as_of': sessions[-1]}))
    close = np.full((252, 5), 10., np.float32)
    close[-1, 1] = np.nan
    stock = np.zeros((252, 5, 12), np.float32)
    stock[:30, 2, 0] = np.nan
    prior = np.zeros((252, 5, 13), np.float32)
    prior[-1, 3, 0] = np.nan
    for key, values in [('close', close), ('stock', stock), ('prior', prior)]:
        np.save(source / (key + '.npy'), values)
    release = root / 'artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery'
    model = release / 'models/jepa/app/worldline_final_build'
    model.mkdir(parents=True)
    gate = Path(__file__).resolve().parents[3] / 'code/research/worldline_final_build/inputs.py'
    shutil.copy2(gate, model / 'inputs.py')
    (release / 'registry.json').write_text(json.dumps({'aliases': {'jepa': 'test'}, 'models': {'test': 'models/jepa'}}))
    processed = root / 'data/processed'
    processed.mkdir()
    pd.DataFrame({'ticker': names, 'company': names, 'sector': ['Technology'] * 5}).to_parquet(processed / 'universe_current.parquet')
    return runtime, source, meta


def test_stock_list_uses_the_actual_model_gate_without_a_trial_or_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    runtime, source, meta = admitted_fixture(tmp_path)
    monkeypatch.setattr(presentation, 'load_display_weights', lambda _: {'items': [
        {'ticker': 'EEE', 'weight': .2}, {'ticker': 'AAPL', 'weight': .1}]})
    before = {str(p): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    with fixture_client(tmp_path) as client:
        result = client.get('/api/v1/project/summary').json()
        assert result['coverage'] == {'supported': 2, 'requested': 5, 'excluded': 3, 'as_of': meta['sessions'][-1]}
        assert [r['ticker'] for r in result['companies']] == ['EEE', 'AAPL']
        assert result['excluded'] == {'BBB': 'missing_known_comparable_close',
            'CCC': 'insufficient_observed_return_history', 'DDD': 'missing_issue_risk_reference'}
        assert result['source_version'] == meta['source_version']
        assert result['example'] is None and result['receipts'] == {} and not result['errors']
        quotes = client.get('/api/v1/market/quotes').json()
        assert [r['ticker'] for r in quotes['items']] == ['EEE', 'AAPL']
        assert client.get('/api/v1/market/history/AAPL').status_code == 200
        assert client.get('/api/v1/market/history/BBB').status_code == 404
    assert not (runtime.parent / 'forward_evaluation').exists()
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_saved_demo_uses_the_current_source_and_prefers_a_complete_company_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    runtime, source, meta = admitted_fixture(tmp_path)
    receipts = runtime / 'receipts'
    receipts.mkdir()
    complete = str(uuid4())
    for receipt_id, version, names, issued in [
        (complete, meta['source_version'], ['AAPL', 'EEE'], '2026-12-25T10:00:00+00:00'),
        (str(uuid4()), meta['source_version'], ['AAPL'], '2026-12-25T11:00:00+00:00'),
        (str(uuid4()), 'older-source', ['AAPL', 'EEE'], '2026-12-25T12:00:00+00:00')]:
        (receipts / (receipt_id + '.json')).write_text(json.dumps({
            'receipt_id': receipt_id, 'model_alias': 'hybrid', 'as_of': meta['sessions'][-1],
            'source_version': version, 'issued_at': issued,
            'forecasts': [{'ticker': name, 'status': 'forecast_available'} for name in names]}))
    before = {str(p): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    with fixture_client(tmp_path) as client:
        result = client.get('/api/v1/project/summary').json()
        assert result['example']['receipt_id'] == complete
        assert result['example']['ticker'] == 'AAPL' and result['example']['model'] == 'hybrid'
        assert result['receipts']['hybrid']['receipt_id'] == complete
        assert result['coverage']['supported'] == 2
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_target_containing_source_cannot_be_presented_as_supported(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    runtime, source, meta = admitted_fixture(tmp_path)
    meta['contains_training_targets'] = True
    (source / 'source.json').write_text(json.dumps(meta))
    with fixture_client(tmp_path) as client:
        result = client.get('/api/v1/project/summary').json()
        assert result['coverage']['supported'] is None and result['companies'] == []
        assert 'input-only' in result['errors'][0]['reason']
        assert client.get('/api/v1/market/quotes').status_code == 503


def test_history_exposes_recorded_content_and_unknown_ids_fail(tmp_path):
    folder = tmp_path / 'experiments'
    folder.mkdir()
    (folder / 'studies.json').write_text(json.dumps({'studies': [
        {'id': 'E99', 'title': 'A recorded test', 'narrative': 'A saved negative result.', 'status': 'completed',
         'readouts': [], 'code': [], 'evidence_scope': 'Recorded'}]}))
    with fixture_client(tmp_path) as client:
        items = client.get('/api/v1/project/experiments').json()['items']
        assert len(items) == 1 and items[0]['id'] == 'E99'
        assert 'narrative' not in items[0] and items[0]['architecture'] == ['See recorded method']
        details = client.get('/api/v1/project/experiments/E99').json()
        assert details['narrative'] == 'A saved negative result.'
        assert client.get('/api/v1/project/experiments/unknown').status_code == 404


def test_all_presentation_stages_map_to_the_actual_ledger():
    root = Path(__file__).resolve().parents[3]
    recorded = json.loads((root / 'experiments/studies.json').read_text())['studies']
    labels = json.loads((root / 'config/dashboard_experiments.json').read_text())['items']
    assert {r['id'] for r in labels} == {r['id'] for r in recorded}
    assert len(labels) == len({r['id'] for r in labels})
    assert all(r['architecture'] and r['data'] and r['finding'] and r['compute'] and r['duration'] for r in labels)
