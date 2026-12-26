"""Information-expansion source and temporal contracts."""

import json

import pandas as pd
import numpy as np

from information_expansion.common import issuer_split
from information_expansion.facts import cashflow_events, extract, payload_cik
from worldline_models.response_v2.windows import SessionClock


def blob(rows, unit="USD"):
    return (
        '{"facts":{"us-gaap":{"Assets":{"units":{"'
        + unit
        + '":['
        + ",".join(rows)
        + "]}}}}}"
    ).encode()


def test_reserved_or_cross_reserve_values_are_filtered_before_json_numeric_decode():
    good = json.dumps(
        {
            "end": "2020-12-31",
            "filed": "2020-12-31",
            "val": 10,
            "accn": "a",
            "fy": 2020,
            "form": "10-Q",
        }
    )
    forbidden = [
        '{"start":"2021-01-01","end":"2021-12-31","filed":"2022-02-01","val":DO_NOT_DECODE}',
        '{"end":"2022-01-01","filed":"2022-02-01","fy":2021,"val":DO_NOT_DECODE}',
        '{"end":"2020-12-31","filed":"2022-02-01","val":DO_NOT_DECODE}',
    ]
    rows = extract(blob([good, *forbidden]), "0000000001")
    assert len(rows) == 1 and rows[0]["value"] == 10


def test_non_usd_assets_cannot_enter_ratios():
    item = json.dumps(
        {
            "end": "2018-01-01",
            "filed": "2018-02-01",
            "val": 10,
            "accn": "a",
            "form": "10-Q",
        }
    )
    assert extract(blob([item], "shares"), "0000000001") == []


def test_sec_integer_and_quoted_cik_headers_preserve_issuer_identity():
    assert payload_cik(b'{"cik":1713445,"facts":{}}') == "0001713445"
    assert payload_cik(b'{"cik":"0001713445","facts":{}}') == "0001713445"


def test_protected_issuer_and_sibling_claims_share_split():
    assert issuer_split("0000000001", {"0000000001"}) == "protected_original_cohort"
    assert issuer_split("0000000002", set()) == issuer_split("0000000002", set())


def flow_rows(
    start="2018-01-01", prior_concept="NetCashProvidedByUsedInOperatingActivities"
):
    result = []
    for acc, end, filed, amount in [
        ("q1", "2018-03-31", "2018-05-01", 10),
        ("q2", "2018-06-30", "2018-08-01", 25),
    ]:
        for tag, value, begin in [
            ("Assets", 100, None),
            (
                prior_concept
                if acc == "q1"
                else "NetCashProvidedByUsedInOperatingActivities",
                amount,
                start,
            ),
        ]:
            result.append(
                dict(
                    cik="0000000001",
                    accession=acc,
                    period_end=end,
                    filed_at=filed,
                    period_start=begin,
                    concept=tag,
                    value=value,
                )
            )
    return pd.DataFrame(result)


def test_compatible_ytd_difference_uses_prior_public_accession():
    events = cashflow_events(flow_rows(), SessionClock())
    second = events[-1]
    assert second["values"]["operating_cash_flow_quarter_assets"] == 0.15
    assert (
        second["evidence"]["operating_cash_flow_quarter_assets"]["prior_accession"]
        == "q1"
    )
    assert second["available_session"] > "2018-08-01"


def test_incompatible_cashflow_concept_cannot_be_subtracted():
    events = cashflow_events(
        flow_rows(prior_concept="DifferentConcept"), SessionClock()
    )
    assert not any(
        e["accession"] == "q2" and "operating_cash_flow_quarter_assets" in e["values"]
        for e in events
    )


def test_later_filing_cannot_repair_earlier_quarter():
    frame = flow_rows()
    frame.loc[frame.accession.eq("q1"), "filed_at"] = "2018-09-01"
    events = cashflow_events(frame, SessionClock())
    assert not any(
        e["accession"] == "q2" and "operating_cash_flow_quarter_assets" in e["values"]
        for e in events
    )


def test_reserve_gap_resets_rolling_warmup():
    from information_expansion.panel import segments, rolling

    days = [
        "2020-12-29",
        "2020-12-30",
        "2020-12-31",
        "2022-01-03",
        "2022-01-04",
        "2022-01-05",
    ]
    parts = segments(days)
    assert [v.tolist() for v in parts] == [[0, 1, 2], [3, 4, 5]]
    result = rolling(
        np.array([[1.0], [1.0], [1.0], [100.0], [100.0], [100.0]]), 3, "mean", parts
    )
    assert np.isnan(result[3:5]).all()
    assert result[5, 0] == 100


def test_current_vendor_comparable_price_is_not_split_adjusted_twice():
    from information_expansion.panel import physical_view

    n = 280
    rng = np.random.default_rng(91)
    f = rng.normal(0, 0.005, (n, 3))
    close = np.ones((n, 1)) * 10
    p = {k: close.copy() for k in ("close", "open", "high", "low")}
    p["high"] += 1
    p["low"] -= 1
    p["volume"] = np.ones_like(close) * 100
    p["splits"] = np.ones_like(close)
    p["splits"][150] = 2
    _, _, returns, _, _ = physical_view(p, f, [np.arange(n)], np.array([True]))
    assert returns[150, 0] == 0


def test_future_append_cannot_change_physical_prefix_features():
    from information_expansion.panel import physical_view

    n = 400
    rng = np.random.default_rng(92)
    f = rng.normal(0, 0.005, (n, 3))
    close = np.exp(np.cumsum(f[:, :1], axis=0)) * 100
    p = {k: close.copy() for k in ("close", "open")}
    p["high"] = close * 1.01
    p["low"] = close * 0.99
    p["volume"] = rng.uniform(100, 200, (n, 1))
    p["splits"] = np.ones_like(close)
    full = physical_view(p, f, [np.arange(n)], np.array([True]))[0]
    prefix = physical_view(
        {k: v[:320] for k, v in p.items()}, f[:320], [np.arange(320)], np.array([True])
    )[0]
    np.testing.assert_allclose(full[:320], prefix, rtol=0, atol=0, equal_nan=True)


def test_asof_history_does_not_consume_issue_or_future_price_rows():
    from information_expansion.dataset import View

    view = View.__new__(View)
    rng = np.random.default_rng(93)
    t, n = 500, 2
    view.ciks = np.array(["a", "b"])
    view.segment = np.zeros(t, int)
    view.arrays = {
        "stock": rng.normal(size=(t, n, 12)),
        "context": rng.normal(size=(t, 8)),
        "facts": rng.normal(size=(t, n, 8)),
        "facts_publication_age": np.zeros((t, n, 8)),
        "facts_period_age": np.zeros((t, n, 8)),
        "loading_counts": np.ones((t, n)) * 252,
    }
    view.normalization = {
        k: {"center": np.zeros(width), "scale": np.ones(width)}
        for k, width in [("stock", 12), ("context", 8), ("facts", 8)]
    }
    a = view.history(400, "R")
    view.arrays["stock"][400:] = 999
    view.arrays["context"][400:] = 999
    view.arrays["facts"][401:] = 999
    b = view.history(400, "R")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c = view.history(400, "C")
    assert not c["stock_mask"][..., 8:].any() and not c["facts_mask"][..., 4:].any()


def test_fit_statistics_exclude_heldout_siblings_and_later_values(monkeypatch):
    import information_expansion.dataset as module

    view = module.View.__new__(module.View)
    view.population = "test"
    view.sessions = np.array(["2018-12-27", "2018-12-28", "2018-12-31", "2019-01-02"])
    view.folds = {"fit": ["2018-01-01", "2018-12-31"]}
    view.fit = np.array([True, True, False])
    view.canonical = np.array([True, False, True])
    view.ciks = np.array(["a", "a", "b"])
    view.meta = {"tickers": ["A", "A2", "B"]}
    view.arrays = {
        "stock": np.ones((4, 3, 12)),
        "context": np.ones((4, 8)),
        "facts": np.ones((4, 3, 8)),
        "close": np.ones((4, 3)),
    }
    monkeypatch.setattr(module, "save", lambda *args: None)
    a = view.fit_transforms()
    view.arrays["stock"][:, 1:] = 999
    view.arrays["facts"][:, 1:] = 999
    view.arrays["stock"][3] = 999
    view.arrays["context"][3] = 999
    b = view.fit_transforms()
    assert a == b and a["context"]["observations"] == [3] * 8


def test_pre_reserve_fact_cannot_be_carried_as_post_gap_state():
    from information_expansion.panel import fact_cube

    events = {
        "core": [
            {
                "cik": "1",
                "filed": "2020-12-29",
                "period": "2020-09-30",
                "available_session": "2020-12-30",
                "accession": "a",
                "values": {"cash_assets": 0.2},
                "evidence": {},
                "stale_days": 460,
            }
        ],
        "cashflow": [],
    }
    values, *_ = fact_cube(["2020-12-30", "2020-12-31", "2022-01-03"], ["1"], events)
    assert values[0, 0, 0] == np.float32(0.2) and np.isnan(values[-1, 0, 0])


def test_future_peer_condition_excludes_entire_issuer_lineage():
    import torch
    from information_expansion.model import leave_issuer_out

    u = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    groups = torch.tensor([1, 1, 2, 3])
    a, _ = leave_issuer_out(u, groups)
    changed = u.clone()
    changed[:2] += 10000
    b, _ = leave_issuer_out(changed, groups)
    torch.testing.assert_close(a[:2], b[:2], rtol=0, atol=0)
    allowed = torch.tensor([True, True, True, False])
    a, _ = leave_issuer_out(u, groups, allowed)
    changed = u.clone()
    changed[3] += 10000
    b, _ = leave_issuer_out(changed, groups, allowed)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_training_only_paths_have_no_future_gradients_or_inference_effect():
    import torch
    from information_expansion.model import MatchedModel, future_history

    torch.set_num_threads(1)
    torch.manual_seed(94)
    norm = {"stock": {"center": [0] * 12, "scale": [1] * 12}}
    h = future_history(torch.randn(4, 126), norm)
    future = torch.randn(4, 20, requires_grad=True)
    f = future_history(future, norm)
    model = MatchedModel()
    q = torch.randn(4, 8)
    valid = torch.ones(4, 8, dtype=torch.bool)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss, stats = model.training_loss(
        h,
        f,
        q,
        valid,
        torch.arange(4),
        torch.ones(4, dtype=torch.bool),
        auxiliary="jepa",
        aux_weight=0.25,
    )
    loss.backward()
    assert future.grad is None and all(
        p.grad is None for p in model.teacher.parameters()
    )
    assert (
        sum(
            p.grad.abs().sum().item()
            for p in model.encoder.parameters()
            if p.grad is not None
        )
        > 0
    )
    optimizer.step()
    model.after_step(stats)
    model.eval()
    before = {k: v.detach().clone() for k, v in model.serve(h).items()}
    with torch.no_grad():
        for branch in (
            model.teacher,
            model.latent,
            model.latent_loading,
            model.condition_projector,
            model.observable_loading,
        ):
            for p in branch.parameters():
                p.fill_(10000)
        model.target_mean.fill_(10000)
        model.condition_mean.fill_(10000)
    after = model.serve(h)
    for k in before:
        torch.testing.assert_close(before[k], after[k], rtol=0, atol=0)


def test_direct_and_jepa_share_identical_observable_information_at_initialization():
    import copy
    import torch
    from information_expansion.model import MatchedModel, future_history

    torch.set_num_threads(1)
    torch.manual_seed(95)
    norm = {"stock": {"center": [0] * 12, "scale": [1] * 12}}
    h = future_history(torch.randn(4, 126), norm)
    future = future_history(torch.randn(4, 20), norm)
    direct = MatchedModel()
    jepa = copy.deepcopy(direct)
    q = torch.randn(4, 8)
    valid = torch.ones(4, 8, dtype=torch.bool)
    groups = torch.arange(4)
    scored = torch.ones(4, dtype=torch.bool)
    _, a = direct.training_loss(h, future, q, valid, groups, scored)
    _, b = jepa.training_loss(
        h, future, q, valid, groups, scored, auxiliary="jepa", aux_weight=0.25
    )
    torch.testing.assert_close(
        a["observable_loss"], b["observable_loss"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        a["future_conditions"], b["future_conditions"], rtol=0, atol=0
    )


def test_control_design_statistics_do_not_fit_validation_values():
    from information_expansion.controls import design

    train = np.c_[np.arange(100.0), np.ones(100)]
    a, _, meta = design(train, [np.ones((10, 2))])
    b, _, other = design(train, [np.ones((10, 2)) * 1e9])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(meta["center"], other["center"])
    assert meta["keep"].tolist() == [True, False]


def test_date_weighting_does_not_multiply_a_shared_market_date_by_its_assets():
    from information_expansion.controls import date_weights, date_mean

    issues = np.array([1, 1, 1, 2])
    weights = date_weights(issues)
    assert weights[:3].sum() == weights[3]
    assert date_mean(np.array([1.0, 1.0, 1.0, 3.0]), issues) == 2


def test_rare_availability_flag_is_retained_without_fitting_validation_values():
    from information_expansion.controls import design

    train = np.c_[np.arange(100.0), np.r_[np.zeros(95), np.ones(5)], np.ones(100)]
    transformed, _, meta = design(train, [np.ones((10, 3)) * 1e6])
    assert meta["keep"].tolist() == [True, True, False]
    assert transformed[-1, 2] != transformed[0, 2]


def test_response_control_log_score_matches_independent_student_likelihood():
    from information_expansion.controls import conditional_score
    from scipy.special import gammaln
    from scipy.stats import t

    rng = np.random.default_rng(96)
    f = rng.normal(0, 0.01, (3, 20, 3))
    beta = np.ones((3, 3))
    r = np.einsum("ntf,nf->nt", f, beta) + 0.01
    sigma = np.ones(3) * 0.02
    data = {
        "future_factors": f,
        "future_returns": r,
        "risk": sigma,
        "issue": np.arange(3),
    }
    result = conditional_score(beta, data, np.ones(3, bool))
    independent = -t.logpdf(0.01, 7, scale=0.02 * np.sqrt(5 / 7)) - (
        0.5 * np.log(5 * np.pi) + gammaln(3.5) - gammaln(4)
    )
    assert abs(result["student_nll_without_shared_constant"] - independent) < 1e-12


def test_sparse_origin_calendar_blocks_keep_neighbours_and_separate_reserved_gap():
    from information_expansion.analysis import calendar_blocks

    clock = SessionClock()
    sessions = clock.span("2020-07-01", "2020-12-31") + clock.span(
        "2022-01-03", "2022-06-30"
    )
    issues = np.arange(0, len(sessions), 5)
    blocks = calendar_blocks(sessions, issues)
    assert len(blocks) < len(issues) // 3
    for block in blocks:
        assert len({sessions[i][:4] for i in issues[block]}) == 1


def test_synthetic_change_has_no_pre_onset_effect_and_common_shift_cancels():
    from information_expansion.falsifiers import panel

    x, y, onset = panel(141149, "stable")
    for mechanism in (
        "issuer_equity_change",
        "hidden_sector_change",
        "correlation_shift",
        "nonlinear_environment_shift",
    ):
        xx, yy, changed = panel(141149, mechanism)
        assert changed == onset
        np.testing.assert_array_equal(xx[:onset], x[:onset])
        np.testing.assert_array_equal(yy[:onset], y[:onset])
    xx, yy, _ = panel(141149, "common_change")
    np.testing.assert_allclose(yy, y, atol=1e-14, rtol=0)


def test_extra_synthetic_driver_requires_identifiable_excitation():
    from information_expansion.falsifiers import fit, panel

    x, y, _ = panel(141150, "weak_excitation")
    assert fit(x[:252, :1], y[:252]) is not None
    assert fit(x[:252, :2], y[:252]) is None
