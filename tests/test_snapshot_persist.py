"""Persistance périodique des snapshots de chaîne (cibles CBOE).

Régression du 2026-12-21 : une séance entière n'avait écrit que le snapshot
du pull forcé au démarrage, alors que les flux parquet du jour existaient.
Deux causes combinées : APScheduler sautait les `pull_all` en retard de
plus d'une seconde (`misfire_grace_time` par défaut), et la décision de
persister comptait les itérations au lieu du temps écoulé.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from gex import scheduler
from gex.config import SETTINGS, UNDERLYINGS
from gex.ingest import ChainSnapshot
from gex.metrics import ET


def _fake_chain(symbol: str) -> ChainSnapshot:
    df = pd.DataFrame({
        "contract": ["SPXW261221C06000000"],
        "expiry": [date(2026, 12, 21)],
        "type": ["C"],
        "strike": [6000.0],
        "bid": [10.0], "ask": [11.0], "iv": [0.15],
        "open_interest": [100.0], "volume": [10.0],
        "delta_cboe": [0.5], "gamma_cboe": [0.001],
        "last_trade_price": [10.5],
    })
    return ChainSnapshot(
        symbol=symbol, spot=6000.0,
        feed_timestamp=datetime(2026, 12, 21, 12, 0, 0),
        fetched_at=datetime(2026, 12, 21, 17, 0, 0),
        options=df,
    )


def _isolate_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(SETTINGS, "data_dir", tmp_path)
    monkeypatch.setattr(scheduler, "market_is_open", lambda *a, **k: True)
    monkeypatch.setattr(scheduler, "fetch_chain",
                        lambda symbol, cboe, timeout=60: _fake_chain(symbol))
    monkeypatch.setattr(scheduler, "pull_vix", lambda: None)
    monkeypatch.setattr(scheduler.metrics, "summarize",
                        lambda snap, df, with_basis=True: scheduler.SummaryMetrics(
                            timestamp=snap.feed_timestamp, symbol=snap.symbol,
                            spot=snap.spot, net_gex=0.0, zero_gamma=None,
                            pc_oi=1.0, pc_volume=1.0))
    for key, u in list(UNDERLYINGS.items()):
        if u.role != "target" or u.source != "cboe":
            monkeypatch.setitem(UNDERLYINGS, key,
                                u.__class__(**{**u.__dict__, "enabled": False}))
    scheduler._LAST_TARGET_SNAPSHOT_MONO = None
    scheduler.STATE.per_symbol.clear()
    # Horodatage mural distinct à chaque pull : save_snapshot nomme le
    # fichier HHMMSS, deux écritures dans la même seconde s'écraseraient.
    wall = {"now": datetime(2026, 12, 21, 10, 0, 0, tzinfo=ET)}

    class _ClockDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall["now"] if tz is None else wall["now"].astimezone(tz)

    monkeypatch.setattr(scheduler, "datetime", _ClockDateTime)
    return wall


def _advance(clock, wall, seconds):
    clock["t"] += seconds
    wall["now"] = wall["now"] + timedelta(seconds=seconds)


def test_premier_pull_persiste_puis_respecte_lintervalle(tmp_path, monkeypatch):
    wall = _isolate_targets(monkeypatch, tmp_path)
    clock = {"t": 1_000.0}
    monkeypatch.setattr(scheduler.time_mod, "monotonic", lambda: clock["t"])

    scheduler.pull_all(force=False)
    snaps = list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))
    assert len(snaps) == 1

    _advance(clock, wall, SETTINGS.snapshot_interval_s - 1)
    scheduler.pull_all(force=False)
    snaps = list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))
    assert len(snaps) == 1  # intervalle pas encore écoulé

    _advance(clock, wall, 1)
    scheduler.pull_all(force=False)
    snaps = list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))
    assert len(snaps) == 2


def test_saut_de_ticks_ne_bloque_pas_le_snapshot_suivant(tmp_path, monkeypatch):
    """Même si beaucoup de ticks APScheduler ont sauté, le prochain pull
    réussi après snapshot_interval_s doit écrire un snapshot."""
    wall = _isolate_targets(monkeypatch, tmp_path)
    clock = {"t": 5_000.0}
    monkeypatch.setattr(scheduler.time_mod, "monotonic", lambda: clock["t"])

    scheduler.pull_all(force=True)
    assert len(list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))) == 1

    # 9 h plus tard, un seul pull (les autres ticks ont misfiré)
    _advance(clock, wall, 9 * 3600)
    scheduler.pull_all(force=False)
    assert len(list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))) == 2


def test_force_persiste_meme_si_lintervalle_nest_pas_ecoule(tmp_path, monkeypatch):
    wall = _isolate_targets(monkeypatch, tmp_path)
    clock = {"t": 50.0}
    monkeypatch.setattr(scheduler.time_mod, "monotonic", lambda: clock["t"])
    scheduler.pull_all(force=True)
    _advance(clock, wall, 10)
    scheduler.pull_all(force=True)
    snaps = list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))
    assert len(snaps) == 2


def test_echec_de_pull_ne_consomme_pas_lintervalle(tmp_path, monkeypatch):
    wall = _isolate_targets(monkeypatch, tmp_path)
    clock = {"t": 10.0}
    monkeypatch.setattr(scheduler.time_mod, "monotonic", lambda: clock["t"])

    def boom(*a, **k):
        raise RuntimeError("cboe down")

    monkeypatch.setattr(scheduler, "fetch_chain", boom)
    scheduler.pull_all(force=True)
    assert scheduler._LAST_TARGET_SNAPSHOT_MONO is None

    monkeypatch.setattr(scheduler, "fetch_chain",
                        lambda symbol, cboe, timeout=60: _fake_chain(symbol))
    scheduler.pull_all(force=False)
    assert len(list((tmp_path / "snapshots" / "SPX").rglob("*.parquet"))) == 1


def test_job_pull_all_tolere_un_retard_superieur_a_une_seconde(monkeypatch):
    """Le job planifié ne doit plus utiliser le grace time APScheduler de 1 s."""
    captured = {}

    class FakeSched:
        def add_job(self, func, trigger, **kwargs):
            if func is scheduler.pull_all:
                captured.update(kwargs)
                captured["trigger"] = trigger

        def start(self):
            return None

    monkeypatch.setattr(scheduler, "BackgroundScheduler", lambda **kw: FakeSched())
    monkeypatch.setattr(scheduler.threading, "Thread",
                        lambda *a, **k: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(scheduler.rates, "refresh", lambda: None)
    scheduler.start_scheduler(embedded_capture=False)
    assert captured.get("misfire_grace_time", 1) >= 60
