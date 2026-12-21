"""Math de la surface Gradient : signes, unités, cohérence avec greeks.py."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from gex import gradient, greeks
from gex.metrics import YEAR_SECONDS


R = 0.045
SPOT = 100.0
DAY = date(2026, 12, 21)


def _chain(rows):
    return pd.DataFrame(rows)


def _one(strike, typ, expiry, iv=0.20, oi=1000.0, contract=None):
    root = "SPXW" if expiry == DAY else "SPXW"
    yymmdd = expiry.strftime("%y%m%d")
    cp = typ
    k = f"{int(strike * 1000):08d}"
    return {
        "contract": contract or f"{root}{yymmdd}{cp}{k}",
        "expiry": expiry,
        "type": typ,
        "strike": float(strike),
        "iv": iv,
        "open_interest": oi,
        "volume": 10.0,
    }


def test_charm_signe_contre_difference_finie_du_delta():
    """L'exposition charm dealer a le même signe que Δdelta/Δt (temps qui passe)."""
    chain = gradient.prepare_chain(
        _chain([_one(100.0, "C", DAY, oi=500.0)]),
        SPOT, DAY, "0dte")
    when = datetime(2026, 12, 21, 12, 0)
    spots = np.array([100.0])
    expo = gradient._exposure_at(spots, chain, when, "charm", R)[0]

    t0 = (datetime(2026, 12, 21, 16, 0) - when).total_seconds() / YEAR_SECONDS
    # pas d'une minute, ramené à l'heure : la FD d'une heure entière est
    # trop grossière sur un 0DTE (charm varie vite près de l'échéance)
    dt_years = 60.0 / YEAR_SECONDS
    d_now = float(greeks.call_delta(SPOT, 100.0, t0, R, 0.20))
    d_later = float(greeks.call_delta(SPOT, 100.0, t0 - dt_years, R, 0.20))
    fd_per_hour = (d_later - d_now) * 60.0
    expected = fd_per_hour * 500.0 * 100.0 * SPOT
    assert np.sign(expo) == np.sign(expected)
    assert expo == pytest.approx(expected, rel=0.02, abs=1.0)


def test_gamma_egale_module_greeks_a_t_now():
    """Au spot et à l'instant du snapshot, le gamma agrégé = formule GEX."""
    expiry = date(2026, 12, 28)
    df = _chain([
        _one(100.0, "C", expiry, oi=200.0),
        _one(100.0, "P", expiry, oi=50.0),
    ])
    when = datetime(2026, 12, 21, 11, 0)
    chain = gradient.prepare_chain(df, SPOT, DAY, "all")
    spots = np.array([SPOT])
    expo = gradient._exposure_at(spots, chain, when, "gamma", R)[0]

    t = (datetime(2026, 12, 28, 16, 0) - when).total_seconds() / YEAR_SECONDS
    t = max(t, 300.0 / YEAR_SECONDS)
    g = float(greeks.gamma(SPOT, 100.0, t, R, 0.20))
    expected = (+1.0 * g * 200.0 - 1.0 * g * 50.0) * 100.0 * SPOT ** 2 * 0.01
    assert expo == pytest.approx(expected, rel=1e-9)


def test_gamma_au_spot_courant_proche_de_metrics_gex():
    """Même convention de signe que metrics.enrich / GEX."""
    expiry = DAY
    df = _chain([_one(100.0, "C", expiry, oi=300.0),
                 _one(105.0, "P", expiry, oi=300.0)])
    when = datetime(2026, 12, 21, 10, 0)
    chain = gradient.prepare_chain(df, SPOT, DAY, "0dte")
    gex_grad = gradient._exposure_at(np.array([SPOT]), chain, when, "gamma", R)[0]
    # reconstruction manuelle avec le même t
    total = 0.0
    for row in chain.itertuples():
        secs = (row.expiry_dt - when).total_seconds()
        t = max(secs, 300.0) / YEAR_SECONDS
        g = float(greeks.gamma(SPOT, row.strike, t, R, row.iv))
        total += row.sign * g * row.open_interest * 100.0 * SPOT ** 2 * 0.01
    assert gex_grad == pytest.approx(total, rel=1e-9)
    assert gex_grad != 0.0


def test_filtre_oi_nul_et_fenetre_strikes():
    df = _chain([
        _one(100.0, "C", DAY, oi=10.0),
        _one(100.0, "P", DAY, oi=0.0),
        _one(200.0, "C", DAY, oi=10.0),  # hors ±6 %
    ])
    chain = gradient.prepare_chain(df, SPOT, DAY, "0dte")
    assert len(chain) == 1
    assert chain.iloc[0]["strike"] == 100.0


def test_am_vs_pm_settlement():
    assert gradient.is_am_settled("SPX261218C06000000")
    assert gradient.is_am_settled("SPXO261216C06000000")
    assert gradient.is_am_settled("NDX261218C20000000")
    assert not gradient.is_am_settled("SPXW261221C06000000")
    assert not gradient.is_am_settled("NDXP261221C20000000")
    am = gradient.expiry_datetime("SPX261218C06000000", date(2026, 12, 18))
    pm = gradient.expiry_datetime("SPXW261218C06000000", date(2026, 12, 18))
    assert am.hour == 9 and am.minute == 30
    assert pm.hour == 16 and pm.minute == 0


def test_grille_temps_depuis_reouverture_globex():
    times = gradient.time_grid(DAY)  # lundi 2026-12-21
    assert times[0] == datetime(2026, 12, 20, 18, 0)  # dimanche 18:00
    assert times[-1] == datetime(2026, 12, 21, 16, 0)
    assert (times[1] - times[0]).total_seconds() == 300
    mardi = gradient.time_grid(date(2026, 12, 22))
    assert mardi[0] == datetime(2026, 12, 21, 18, 0)


def test_flux_de_couverture_inverse_le_delta_dealer():
    z = np.array([[1.5, -2.0]])
    np.testing.assert_array_equal(gradient.apply_display(z, "dealer"), z)
    np.testing.assert_array_equal(gradient.apply_display(z, "hedge"), -z)


def test_fenetre_strikes_couvre_3pct_plus_marge():
    # spot 100, ±3 % = 97..103 ; la marge 6 % doit garder 95 et 105
    df = _chain([_one(95.0, "C", DAY), _one(105.0, "P", DAY), _one(120.0, "C", DAY)])
    chain = gradient.prepare_chain(df, SPOT, DAY, "all")
    assert set(chain["strike"]) == {95.0, 105.0}


def test_surface_0dte_rapide_et_forme():
    rows = []
    for k in range(95, 106):
        rows.append(_one(float(k), "C", DAY, oi=100.0 + k))
        rows.append(_one(float(k), "P", DAY, oi=80.0 + k))
    surf = gradient.compute_surface(_chain(rows), SPOT, "SPX", DAY, greek="charm")
    assert surf.values.shape == (len(surf.spots), len(surf.times))
    assert surf.n_contracts == len(rows)
    assert np.isfinite(surf.values).all()


def test_cache_renvoie_le_meme_objet():
    gradient.clear_cache()
    df = _chain([_one(100.0, "C", DAY)])
    ts = datetime(2026, 12, 21, 9, 35)
    a = gradient.compute_surface_cached(df, SPOT, "SPX", DAY, snapshot_ts=ts)
    b = gradient.compute_surface_cached(df, SPOT, "SPX", DAY, snapshot_ts=ts)
    assert a is b
    gradient.clear_cache()


def test_future_overnight_converti_par_le_basis():
    """ES 7423 avec basis 68.6 doit revenir vers le cash ~7354, pas rester à 7423."""
    fut = pd.DataFrame({
        "timestamp": [datetime(2026, 12, 21, 18, 0), datetime(2026, 12, 21, 18, 35)],
        "open": [7417.25, 7423.5],
        "high": [7419.0, 7425.0],
        "low": [7414.25, 7422.0],
        "close": [7417.25, 7423.0],
    })
    basis = 7417.75 - 7349.16  # ES − SPX à la clôture cash précédente
    converted = gradient.apply_future_basis(fut, basis)
    assert converted["close"].iloc[-1] == pytest.approx(7423.0 - basis, abs=1e-6)
    assert converted["close"].iloc[-1] < 7400
    # sans recouvrement cash, l'ancien repli renvoyait le future brut
    raw = gradient._scale_future_to_index(fut, pd.DataFrame(), basis=None)
    assert raw.empty
    scaled = gradient._scale_future_to_index(fut, pd.DataFrame(), basis=basis)
    assert scaled["close"].iloc[-1] == pytest.approx(7354.41, abs=0.05)


def test_seance_pas_commencee_prend_le_dernier_snapshot(tmp_path, monkeypatch):
    from gex.config import SETTINGS
    from gex import store

    monkeypatch.setattr(SETTINGS, "data_dir", tmp_path)
    df = _chain([_one(100.0, "C", DAY)])
    df["spot"] = 7349.16
    store.save_snapshot("SPX", df, datetime(2026, 12, 21, 12, 38))
    now = datetime(2026, 12, 21, 18, 45)  # avant l'open du 22
    loaded = gradient.snapshot_for_session("SPX", date(2026, 12, 22), now=now)
    assert loaded is not None
    assert loaded[1] == datetime(2026, 12, 21, 12, 38)
    warn = gradient.oi_stale_warning(loaded[1], date(2026, 12, 22), now=now)
    assert warn is not None and "open interest" in warn


def test_vanna_unites_point_de_vol():
    df = _chain([_one(90.0, "C", DAY, oi=100.0)])
    when = datetime(2026, 12, 21, 12, 0)
    chain = gradient.prepare_chain(df, SPOT, DAY, "0dte")
    expo = gradient._exposure_at(np.array([SPOT]), chain, when, "vanna", R)[0]
    t = max((datetime(2026, 12, 21, 16, 0) - when).total_seconds(), 300) / YEAR_SECONDS
    v = float(greeks.vanna(SPOT, 90.0, t, R, 0.20))
    expected = 1.0 * v * 0.01 * 100.0 * 100.0 * SPOT
    assert expo == pytest.approx(expected, rel=1e-9)
