"""Surface Gradient : exposition dealers agrégée sur une grille (prix, heure).

Réplique la lecture VS3D « Gradient View » : en chaque point (S, t) on
recalcule les Greeks Black-Scholes de la chaîne, avec le temps restant
mesuré depuis t, puis on agrège l'exposition dealer.

Hypothèses (documentées, volontaires) :
- IV sticky-strike : l'IV de chaque contrat est celle du snapshot, figée
  sur toute la grille. On ne reprice pas le smile quand S ou t bougent.
- Open interest = taille de position (l'OI ne bouge qu'une fois par jour).
- Multiplicateur 100, taux SOFR du jour (repli constante).
- Signe dealer identique au GEX / CEX / VEX du reste de l'appli :
  dealers longs calls, courts puts (`sign = +1` call, `-1` put).
  L'affichage par défaut est le **flux de couverture** (−dDelta_dealer),
  comme VS3D : positif = les dealers doivent acheter. Le toggle
  « delta dealer » montre la variation de delta elle-même.
- q = 0, comme `gex.greeks`.
- Échéance PM (SPXW, NDXP, SPY, QQQ, ajustées) : 16:00 ET.
  Échéance AM (SPX mensuel, SPXO, NDX mensuel) : 09:30 ET.
- Plancher 5 min sur t, comme `metrics.enrich`, pour éviter les Greeks
  explosifs à la cloche.

Unités affichées :
- charm : $ de delta dealer par HEURE écoulée
- gamma : $ par 1 % de move (même définition que le GEX)
- vanna : $ de delta dealer par POINT de vol (1 %)
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from . import rates, store
from .config import CONTRACT_MULTIPLIER
from .metrics import ET, YEAR_SECONDS

log = logging.getLogger(__name__)

GreekName = Literal["charm", "gamma", "vanna"]
ExpiryFilter = Literal["0dte", "all", "ndays"]

# Racines à règlement AM (Special Opening Quotation à l'open cash).
# SPXO : weeklys AM ajoutées par Cboe en nov. 2026. NDX mensuel = AM ;
# NDXP (weekly) = PM. SPXW / ETF / racines ajustées = PM.
AM_ROOTS = frozenset({"SPX", "SPXO", "NDX"})
PM_EXPIRY = time(16, 0)
AM_EXPIRY = time(9, 30)
SESSION_CLOSE = time(16, 0)
SESSION_OPEN = time(9, 30)
MIN_T_SECONDS = 300.0
TIME_STEP_MIN = 5
PRICE_RANGE = 0.03
# ±3 % affichés + 3 % de marge : un strike juste hors de la grille
# porte encore du gamma / charm visible sur le bord.
STRIKE_WINDOW = 0.06
GLOBEX_REOPEN = time(18, 0)
FUTURE_FOR = {"SPX": "ES", "NDX": "NQ", "SPY": "ES", "QQQ": "NQ"}
DISPLAY_HEDGE = "hedge"
DISPLAY_DEALER = "dealer"

PRICE_STEP = {
    "SPX": 1.0,
    "NDX": 5.0,
    "SPY": 0.25,
    "QQQ": 0.25,
    "ES": 1.0,
    "NQ": 5.0,
}

YAHOO_TICKER = {
    "SPX": "^GSPC",
    "NDX": "^NDX",
    "SPY": "SPY",
    "QQQ": "QQQ",
    "ES": "ES=F",
    "NQ": "NQ=F",
}

_ROOT_RE = re.compile(r"^([A-Z]+)")
_CACHE: dict[tuple, "GradientSurface"] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 24
_INV_SQRT_2PI = 0.3989422804014327
_EPS = 1e-12
# Au-delà de J+1, les Greeks bougent peu en 5 min : on calcule toutes les
# 15 min et on interpole, pour tenir le budget « quelques secondes » sur
# une chaîne SPX complète un lundi (72 h × 5 min).
FAR_EXPIRY_DAYS = 1
FAR_TIME_STRIDE = 12         # 60 min, interpolé ensuite à 5 min
FAR_PRICE_STRIDE = 8         # 8 pts SPX, interpolé ensuite au pas d'affichage


@dataclass
class GradientSurface:
    """Résultat d'un calcul de surface, prêt à tracer."""
    symbol: str
    greek: str
    expiry_filter: str
    session_day: str
    spots: np.ndarray          # axe Y, prix hypothétiques
    times: list[datetime]      # axe X, naïfs ET
    values: np.ndarray         # shape (n_spots, n_times), unités du greek
    spot_ref: float
    snapshot_ts: datetime | None
    n_contracts: int
    units: str
    assumption: str


def contract_root(contract: str) -> str:
    m = _ROOT_RE.match(str(contract).strip().upper())
    return m.group(1) if m else ""


def is_am_settled(contract: str) -> bool:
    return contract_root(contract) in AM_ROOTS


def expiry_datetime(contract: str, expiry: date) -> datetime:
    """Horodatage ET naïf de l'expiration, AM 09:30 ou PM 16:00."""
    clock = AM_EXPIRY if is_am_settled(contract) else PM_EXPIRY
    return datetime.combine(expiry, clock)


def previous_session_day(day: date) -> date:
    d = day - timedelta(days=1)
    while d.weekday() >= 5 or _is_holiday(d):
        d -= timedelta(days=1)
    return d


def _is_holiday(day: date) -> bool:
    """Jours fériés US si un calendrier local est présent, sinon aucun."""
    for candidate in (
        store.SETTINGS.data_dir / "us_market_holidays.json",
        store.SETTINGS.data_dir.parent / "us_market_holidays.json",
    ):
        if not candidate.exists():
            continue
        try:
            import json
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        days = raw if isinstance(raw, list) else raw.get("holidays", raw.get("days", []))
        wanted = day.isoformat()
        for item in days:
            if isinstance(item, str) and item[:10] == wanted:
                return True
            if isinstance(item, dict) and str(item.get("date", ""))[:10] == wanted:
                return True
        return False
    return False


def globex_reopen(session_day: date) -> datetime:
    """Réouverture Globex la plus récente avant la séance cash.

    18:00 ET la veille calendaire, en sautant samedi (pas de réouverture).
    Lundi → dimanche 18:00 ; mardi → lundi 18:00. Un férié en semaine
    recule encore d'un jour.
    """
    d = session_day - timedelta(days=1)
    while d.weekday() == 5 or (d.weekday() < 5 and _is_holiday(d)):
        d -= timedelta(days=1)
    return datetime.combine(d, GLOBEX_REOPEN)


def session_bounds(day: date) -> tuple[datetime, datetime]:
    """Fenêtre VS3D : réouverture Globex → 16:00 ET du jour de séance."""
    return globex_reopen(day), datetime.combine(day, SESSION_CLOSE)


def session_cash_started(day: date, now: datetime | None = None) -> bool:
    """True dès l'open cash 09:30 ET du jour de séance."""
    now = now or datetime.now(ET).replace(tzinfo=None)
    if now.tzinfo is not None:
        now = now.replace(tzinfo=None)
    return now >= datetime.combine(day, SESSION_OPEN)


def time_grid(day: date, step_min: int = TIME_STEP_MIN) -> list[datetime]:
    start, end = session_bounds(day)
    out = []
    t = start
    delta = timedelta(minutes=step_min)
    while t <= end:
        out.append(t)
        t += delta
    return out


def price_step_for(symbol: str, spot: float) -> float:
    if symbol in PRICE_STEP:
        return PRICE_STEP[symbol]
    # repli : ~1 bp du spot, borné
    return max(0.05, round(spot * 0.00015, 2))


def price_grid(symbol: str, spot: float, range_pct: float = PRICE_RANGE) -> np.ndarray:
    step = price_step_for(symbol, spot)
    lo = spot * (1.0 - range_pct)
    hi = spot * (1.0 + range_pct)
    # aligne sur le pas pour des ticks lisibles
    start = np.floor(lo / step) * step
    stop = np.ceil(hi / step) * step
    grid = np.arange(start, stop + step * 0.5, step)
    return grid.astype(float)


def _expiry_mask(df: pd.DataFrame, session_day: date, expiry_filter: str,
                 max_days: int) -> pd.Series:
    exp = pd.to_datetime(df["expiry"]).dt.date
    if expiry_filter == "0dte":
        # 0DTE de CETTE séance : échéance du jour, ou la plus proche encore
        # listée si le jour n'a pas d'échéance (week-end / férié).
        same = exp == session_day
        if same.any():
            return same
        future = exp[exp >= session_day]
        if future.empty:
            return pd.Series(False, index=df.index)
        return exp == future.min()
    if expiry_filter == "ndays":
        return exp <= session_day + timedelta(days=int(max_days))
    return pd.Series(True, index=df.index)


def prepare_chain(df: pd.DataFrame, spot: float, session_day: date,
                  expiry_filter: str = "all", max_days: int = 7,
                  strike_window: float = STRIKE_WINDOW) -> pd.DataFrame:
    """Filtre OI>0, IV exploitable, fenêtre de strikes, échéances."""
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    if "open_interest" not in d.columns:
        return pd.DataFrame()
    d = d[d["open_interest"] > 0]
    if "iv" in d.columns:
        d = d[d["iv"] > 1e-4]
    lo, hi = spot * (1.0 - strike_window), spot * (1.0 + strike_window)
    d = d[d["strike"].between(lo, hi)]
    d = d[_expiry_mask(d, session_day, expiry_filter, max_days)]
    if d.empty:
        return d.reset_index(drop=True)
    if "contract" not in d.columns:
        d["contract"] = ""
    d = d.reset_index(drop=True)
    d["expiry_dt"] = [
        expiry_datetime(c, e if isinstance(e, date) else pd.Timestamp(e).date())
        for c, e in zip(d["contract"], d["expiry"])
    ]
    d["sign"] = np.where(d["type"].to_numpy() == "C", 1.0, -1.0)
    return d


def _years_to_expiry(expiry_dt: np.ndarray, when: datetime) -> np.ndarray:
    """Années jusqu'à l'expiration ; négatif = déjà expiré."""
    when64 = np.datetime64(when)
    secs = (expiry_dt - when64) / np.timedelta64(1, "s")
    return secs.astype(float)


def _pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _d1_d2(s, k, t, r, sigma):
    t = np.maximum(t, _EPS)
    sigma = np.maximum(sigma, _EPS)
    d1 = (np.log(s / k) + (r + 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    return d1, d2


def _greek_grid(spots: np.ndarray, k: np.ndarray, t: np.ndarray,
                iv: np.ndarray, r: float, greek: str) -> np.ndarray:
    """Greeks BS. `t` peut être (n_contrats,) ou (n_batch, n_contrats).

    Retour (n_spots, n_contrats) ou (n_spots, n_batch, n_contrats).
    Mêmes formules que gex.greeks.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim == 1:
        s = spots[:, None]
        kk = k[None, :]
        tt = t[None, :]
        vv = iv[None, :]
    else:
        s = spots[:, None, None]
        kk = k[None, None, :]
        tt = t[None, :, :]
        vv = iv[None, None, :]
    d1, d2 = _d1_d2(s, kk, tt, r, vv)
    pdf = _pdf(d1)
    if greek == "gamma":
        return pdf / (s * np.maximum(vv, _EPS) * np.sqrt(np.maximum(tt, _EPS)))
    if greek == "vanna":
        return -pdf * d2 / np.maximum(vv, _EPS)
    if greek == "charm":
        t_safe = np.maximum(tt, _EPS)
        sig = np.maximum(vv, _EPS)
        sqrt_t = np.sqrt(t_safe)
        annual = -pdf * (2 * r * t_safe - d2 * sig * sqrt_t) / (2 * t_safe * sig * sqrt_t)
        return annual / (365.0 * 24.0)
    raise ValueError(f"greek inconnu: {greek}")


def _dollarize(greek: str, raw: np.ndarray, sign: np.ndarray, oi: np.ndarray,
               spots: np.ndarray) -> np.ndarray:
    s = spots[:, None]
    w = sign[None, :] * oi[None, :] * CONTRACT_MULTIPLIER
    if greek == "gamma":
        return w * raw * (s ** 2) * 0.01
    # vanna déjà ∂delta/∂σ ; ×0.01 = par point de vol. charm déjà par heure.
    if greek == "vanna":
        return w * raw * 0.01 * s
    return w * raw * s


def _chain_arrays(chain: pd.DataFrame):
    return (
        chain["expiry_dt"].to_numpy(dtype="datetime64[s]"),
        chain["strike"].to_numpy(dtype=float),
        chain["iv"].to_numpy(dtype=float),
        chain["open_interest"].to_numpy(dtype=float),
        chain["sign"].to_numpy(dtype=float),
    )


def _exposure_at(spots: np.ndarray, chain: pd.DataFrame, when: datetime,
                 greek: str, r: float) -> np.ndarray:
    """Exposition nette dealers pour tous les spots, à l'instant `when`."""
    return _exposure_many(spots, chain, [when], greek, r)[:, 0]


def _exposure_many(spots: np.ndarray, chain: pd.DataFrame, times: list[datetime],
                   greek: str, r: float) -> np.ndarray:
    """Exposition (n_spots, n_times) pour une liste d'instants, par lots."""
    n_s, n_t = spots.shape[0], len(times)
    out = np.zeros((n_s, n_t), dtype=float)
    if chain.empty or n_t == 0:
        return out
    exp_dt, k_all, iv_all, oi_all, sign_all = _chain_arrays(chain)
    batch = 16 if len(k_all) < 2000 else 2
    s = spots[:, None]
    for start in range(0, n_t, batch):
        sl = times[start:start + batch]
        secs = np.stack([_years_to_expiry(exp_dt, when) for when in sl], axis=0)
        # contrats encore vivants sur TOUT le lot : on garde un masque commun
        # et on annule ensuite ceux déjà expirés à un instant donné
        alive_any = np.any(secs > 0, axis=0)
        if not np.any(alive_any):
            continue
        k = k_all[alive_any]
        iv = iv_all[alive_any]
        oi = oi_all[alive_any]
        sign = sign_all[alive_any]
        secs_a = secs[:, alive_any]
        t = np.maximum(secs_a, MIN_T_SECONDS) / YEAR_SECONDS
        raw = _greek_grid(spots, k, t, iv, r, greek)  # (n_s, n_b, n_c)
        dollars = _dollarize_batch(greek, raw, sign, oi, spots)
        dead = secs_a <= 0
        if np.any(dead):
            dollars = np.where(dead[None, :, :], 0.0, dollars)
        out[:, start:start + len(sl)] = dollars.sum(axis=2)
    return out


def _dollarize_batch(greek: str, raw: np.ndarray, sign: np.ndarray, oi: np.ndarray,
                     spots: np.ndarray) -> np.ndarray:
    """raw (n_s, n_b, n_c) → dollars même forme."""
    s = spots[:, None, None]
    w = sign[None, None, :] * oi[None, None, :] * CONTRACT_MULTIPLIER
    if greek == "gamma":
        return w * raw * (s ** 2) * 0.01
    if greek == "vanna":
        return w * raw * 0.01 * s
    return w * raw * s


def _fill_times(spots: np.ndarray, chain: pd.DataFrame, times: list[datetime],
                greek: str, r: float, stride: int = 1,
                price_stride: int = 1) -> np.ndarray:
    n_s, n_t = spots.shape[0], len(times)
    out = np.zeros((n_s, n_t), dtype=float)
    if chain.empty or n_t == 0:
        return out
    p_idx = np.arange(0, n_s, max(price_stride, 1))
    if p_idx[-1] != n_s - 1:
        p_idx = np.append(p_idx, n_s - 1)
    spots_c = spots[p_idx]
    knots = list(range(0, n_t, max(stride, 1)))
    if knots[-1] != n_t - 1:
        knots.append(n_t - 1)
    knot_times = [times[j] for j in knots]
    computed = _exposure_many(spots_c, chain, knot_times, greek, r)
    coarse = np.zeros((spots_c.shape[0], n_t), dtype=float)
    for i, j in enumerate(knots):
        coarse[:, j] = computed[:, i]
    if len(knots) < n_t:
        knot_x = np.asarray(knots, dtype=float)
        all_x = np.arange(n_t, dtype=float)
        for i in range(coarse.shape[0]):
            coarse[i, :] = np.interp(all_x, knot_x, coarse[i, knots])
    if price_stride <= 1:
        return coarse
    for j in range(n_t):
        out[:, j] = np.interp(spots, spots_c, coarse[:, j])
    return out


def units_for(greek: str, display: str = DISPLAY_HEDGE) -> str:
    hedge = display != DISPLAY_DEALER
    if greek == "charm":
        return ("$ flux de couverture / heure (+ = dealers achètent)"
                if hedge else "$ delta dealer / heure")
    if greek == "gamma":
        return ("$ flux de couverture / 1% (+ = dealers achètent)"
                if hedge else "$ / 1% move")
    return ("$ flux de couverture / point de vol (+ = dealers achètent)"
            if hedge else "$ delta dealer / point de vol")


def apply_display(values: np.ndarray, display: str = DISPLAY_HEDGE) -> np.ndarray:
    """Passe de l'exposition dealer au flux de couverture (−exposition)."""
    if display == DISPLAY_DEALER:
        return values
    return -np.asarray(values, dtype=float)


def compute_surface(df: pd.DataFrame, spot: float, symbol: str, session_day: date,
                    greek: str = "charm", expiry_filter: str = "all",
                    max_days: int = 7, snapshot_ts: datetime | None = None,
                    range_pct: float = PRICE_RANGE) -> GradientSurface:
    """Calcule la surface (spots × times). Vectorisé numpy, un cran de temps à la fois."""
    chain = prepare_chain(df, spot, session_day, expiry_filter, max_days)
    spots = price_grid(symbol, spot, range_pct)
    times = time_grid(session_day)
    r = rates.current_rate()
    if chain.empty:
        values = np.zeros((spots.shape[0], len(times)), dtype=float)
    else:
        exp_dates = pd.to_datetime(chain["expiry"]).dt.date
        near_cut = session_day + timedelta(days=FAR_EXPIRY_DAYS)
        near = chain[exp_dates <= near_cut]
        far = chain[exp_dates > near_cut]
        values = _fill_times(spots, near, times, greek, r, stride=1)
        if not far.empty:
            values = values + _fill_times(spots, far, times, greek, r,
                                          stride=FAR_TIME_STRIDE,
                                          price_stride=FAR_PRICE_STRIDE)
    return GradientSurface(
        symbol=symbol, greek=greek, expiry_filter=expiry_filter,
        session_day=session_day.isoformat(), spots=spots, times=times,
        values=values, spot_ref=float(spot), snapshot_ts=snapshot_ts,
        n_contracts=int(len(chain)), units=units_for(greek, DISPLAY_DEALER),
        assumption=("IV sticky-strike, OI du snapshot, dealers longs calls / shorts puts. "
                    "Échéances > J+1 : Greeks évalués toutes les 60 min et sur un spot "
                    "sur huit, puis interpolés (les 0-1 DTE restent au pas plein)."),
    )


def cache_key(symbol: str, snapshot_ts: datetime | None, greek: str,
              expiry_filter: str, max_days: int, session_day: date,
              spot: float) -> tuple:
    ts = snapshot_ts.isoformat() if snapshot_ts is not None else "none"
    return (symbol, ts, greek, expiry_filter, int(max_days),
            session_day.isoformat(), round(float(spot), 4))


def compute_surface_cached(df: pd.DataFrame, spot: float, symbol: str,
                           session_day: date, greek: str = "charm",
                           expiry_filter: str = "all", max_days: int = 7,
                           snapshot_ts: datetime | None = None) -> GradientSurface:
    key = cache_key(symbol, snapshot_ts, greek, expiry_filter, max_days,
                    session_day, spot)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
    surf = compute_surface(df, spot, symbol, session_day, greek, expiry_filter,
                           max_days, snapshot_ts)
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = surf
    return surf


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def snapshot_for_session(symbol: str, day: date | str, now: datetime | None = None
                         ) -> tuple[pd.DataFrame, datetime] | None:
    """Snapshot de position pour une séance.

    Si la séance cash n'a pas encore commencé, on prend le dernier snapshot
    disponible, même s'il date de l'intraday de la séance précédente : c'est
    la chaîne la plus récente, en attendant la mise à jour overnight de l'OI.
    Sinon, dernier snapshot à ou avant l'open.
    """
    day_d = day if isinstance(day, date) else date.fromisoformat(day)
    if not session_cash_started(day_d, now):
        latest = store.load_latest_snapshot(symbol)
        if latest is not None:
            return latest
    return snapshot_at_or_before_open(symbol, day_d)


def oi_stale_warning(snapshot_ts: datetime, session_day: date,
                     now: datetime | None = None) -> str | None:
    """Avertissement si l'OI du snapshot précède la séance précédente."""
    if session_cash_started(session_day, now):
        return None
    prior = previous_session_day(session_day)
    if snapshot_ts.date() <= prior:
        return (f"Attention : snapshot {snapshot_ts:%Y-%m-%d %H:%M} pris pendant "
                f"ou avant la séance du {prior.isoformat()} ; l'open interest CBOE "
                f"date d'avant cette séance précédente (l'OI est mis à jour overnight).")
    return None


def snapshot_at_or_before_open(symbol: str, day: date | str
                               ) -> tuple[pd.DataFrame, datetime] | None:
    """Dernier snapshot persisté à ou avant l'open cash (09:30 ET) de `day`.

    L'OI n'étant publié qu'une fois par jour, c'est la bonne photo de
    « position d'ouverture ». Repli : dernier snapshot de la séance
    précédente, puis premier snapshot du jour s'il n'y a rien avant l'open.
    """
    day_s = day if isinstance(day, str) else day.isoformat()
    day_d = date.fromisoformat(day_s)
    open_ts = datetime.combine(day_d, SESSION_OPEN)
    found = store.load_snapshot_at_or_before(symbol, open_ts)
    if found is not None:
        return found
    prev = store.load_previous_snapshot(symbol, day_s)
    if prev is not None:
        prev_day, df = prev
        root = store.SETTINGS.data_dir / "snapshots" / symbol / prev_day
        files = sorted(root.glob("*.parquet")) if root.exists() else []
        if files:
            ts = datetime.strptime(f"{prev_day} {files[-1].stem}", "%Y-%m-%d %H%M%S")
            return df, ts
    first = store.load_first_snapshot(symbol, day_s)
    if first is not None:
        root = store.SETTINGS.data_dir / "snapshots" / symbol / day_s
        files = sorted(root.glob("*.parquet")) if root.exists() else []
        ts = datetime.strptime(f"{day_s} {files[0].stem}", "%Y-%m-%d %H%M%S")
        return first, ts
    return None


def _path_usable(df: pd.DataFrame, min_rows: int = 10) -> bool:
    return df is not None and not df.empty and len(df) >= min_rows


def _bars_from_store(symbol: str, days: list[str]) -> pd.DataFrame:
    frames = []
    for d in days:
        px = store.load_prices(symbol, d)
        if px.empty:
            continue
        cols = [c for c in ("timestamp", "open", "high", "low", "close") if c in px.columns]
        frames.append(px.sort_values("timestamp")[cols])
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.drop_duplicates("timestamp").sort_values("timestamp")


def _clip_window(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    ts = pd.to_datetime(df["timestamp"])
    return df[(ts >= start) & (ts <= end)].copy()


def apply_future_basis(fut: pd.DataFrame, basis: float) -> pd.DataFrame:
    """Future → indice : prix_indice = prix_future − basis, basis = F − S."""
    out = fut.copy()
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = out[col] - float(basis)
    return out


def _last_close_at_or_before(df: pd.DataFrame, when: datetime) -> float | None:
    if df is None or df.empty or "close" not in df.columns:
        return None
    ts = pd.to_datetime(df["timestamp"])
    sel = df[ts <= when]
    if sel.empty:
        return None
    return float(sel["close"].iloc[-1])


def futures_cash_basis(symbol: str, session_day: date, allow_yahoo: bool = False,
                       cash_spot: float | None = None,
                       snapshot_ts: datetime | None = None,
                       chain: pd.DataFrame | None = None) -> float | None:
    """Basis F − S à la clôture cash de la séance précédente.

    Repli : spot du snapshot contre le future au même instant, puis basis
    de parité call-put de la chaîne. Sans basis, on ne doit PAS tracer le
    future brut sur l'échelle de l'indice.
    """
    fut_key = FUTURE_FOR.get(symbol)
    if fut_key is None or symbol not in ("SPX", "NDX"):
        return None
    prior = previous_session_day(session_day)
    close_ts = datetime.combine(prior, SESSION_CLOSE)
    prior_s = prior.isoformat()

    cash = _bars_from_store(symbol, [prior_s])
    fut = _bars_from_store(fut_key, [prior_s])
    if allow_yahoo:
        rth_start = datetime.combine(prior, SESSION_OPEN)
        if cash.empty:
            cash = fetch_yahoo_intraday(symbol, prior_s, start=rth_start, end=close_ts)
        if fut.empty:
            fut = fetch_yahoo_intraday(fut_key, prior_s, start=rth_start, end=close_ts)

    if not cash.empty and not fut.empty:
        a = fut.copy()
        b = cash.copy()
        a["timestamp"] = pd.to_datetime(a["timestamp"]).dt.floor("min")
        b["timestamp"] = pd.to_datetime(b["timestamp"]).dt.floor("min")
        merged = a.merge(b, on="timestamp", suffixes=("_f", "_i"))
        merged = merged[(merged["close_f"] > 0) & (merged["close_i"] > 0)]
        if len(merged) >= 5:
            return float((merged["close_f"] - merged["close_i"]).median())
        fut_px = _last_close_at_or_before(fut, close_ts)
        cash_px = _last_close_at_or_before(cash, close_ts)
        if fut_px is not None and cash_px is not None:
            return float(fut_px - cash_px)

    cash_px = _last_close_at_or_before(cash, close_ts) if not cash.empty else None
    if cash_px is None:
        cash_px = cash_spot
    if cash_px is not None and snapshot_ts is not None and not fut.empty:
        fut_px = _last_close_at_or_before(fut, snapshot_ts)
        if fut_px is not None:
            return float(fut_px - cash_px)
    if cash_px is not None and allow_yahoo and snapshot_ts is not None:
        fut_snap = fetch_yahoo_intraday(
            fut_key, snapshot_ts.date().isoformat(),
            start=snapshot_ts - timedelta(minutes=15),
            end=snapshot_ts + timedelta(minutes=1))
        fut_px = _last_close_at_or_before(fut_snap, snapshot_ts)
        if fut_px is not None:
            return float(fut_px - cash_px)

    if chain is not None and cash_px is not None:
        try:
            from .metrics import futures_basis
            b = futures_basis(chain, float(cash_px), prior)
            if b is not None:
                return float(b)
        except Exception:  # noqa: BLE001
            log.exception("Basis de parité indisponible pour %s", symbol)
    return None


def _scale_future_to_index(fut: pd.DataFrame, index: pd.DataFrame,
                           basis: float | None = None) -> pd.DataFrame:
    """Ramène un parcours future sur l'échelle cash par le basis F − S.

    Un ratio médian mélangeait le portage et le niveau ; le basis additif
    est la conversion utilisée partout ailleurs (cf. gex/scales.py).
    """
    if fut.empty:
        return fut
    if basis is None and index is not None and not index.empty:
        a = fut.copy()
        b = index.copy()
        a["timestamp"] = pd.to_datetime(a["timestamp"]).dt.floor("min")
        b["timestamp"] = pd.to_datetime(b["timestamp"]).dt.floor("min")
        merged = a.merge(b, on="timestamp", suffixes=("_f", "_i"))
        merged = merged[(merged["close_f"] > 0) & (merged["close_i"] > 0)]
        if len(merged) >= 5:
            basis = float((merged["close_f"] - merged["close_i"]).median())
    if basis is None:
        return pd.DataFrame()
    return apply_future_basis(fut, basis)


def load_price_path(symbol: str, day: str, allow_yahoo: bool = False,
                   cash_spot: float | None = None,
                   snapshot_ts: datetime | None = None,
                   chain: pd.DataFrame | None = None) -> pd.DataFrame:
    """Parcours de la fenêtre Globex → 16:00, en points d'indice.

    Le future overnight (ES/NQ) est converti par le basis F − S de la
    clôture cash précédente. Sans basis, le future brut n'est jamais
    renvoyé sur l'échelle SPX/NDX.
    """
    session_day = date.fromisoformat(day)
    start, end = session_bounds(session_day)
    day_list = sorted({start.date().isoformat(), day,
                       previous_session_day(session_day).isoformat()})

    index_stored = _clip_window(_bars_from_store(symbol, day_list), start, end)
    fut_key = FUTURE_FOR.get(symbol) if symbol in ("SPX", "NDX") else None
    fut_stored = _clip_window(_bars_from_store(fut_key, day_list), start, end) if fut_key else pd.DataFrame()
    basis = futures_cash_basis(symbol, session_day, allow_yahoo=allow_yahoo,
                               cash_spot=cash_spot, snapshot_ts=snapshot_ts,
                               chain=chain)
    if _path_usable(fut_stored):
        converted = _scale_future_to_index(fut_stored, index_stored, basis)
        if _path_usable(converted):
            return converted

    if _path_usable(index_stored):
        return index_stored

    h = store.load_history(symbol)
    hist = pd.DataFrame()
    if not h.empty and "spot" in h.columns:
        hts = pd.to_datetime(h["timestamp"])
        sel = h[(hts >= start) & (hts <= end)].sort_values("timestamp")
        if not sel.empty:
            hist = sel[["timestamp", "spot"]].rename(columns={"spot": "close"})
            hist["open"] = hist["high"] = hist["low"] = hist["close"]

    if allow_yahoo:
        if fut_key:
            fut_y = fetch_yahoo_intraday(fut_key, day, start=start, end=end)
            idx_y = fetch_yahoo_intraday(symbol, day, start=start, end=end)
            if _path_usable(fut_y):
                converted = _scale_future_to_index(
                    fut_y, idx_y if not idx_y.empty else index_stored, basis)
                if _path_usable(converted):
                    return converted
            if _path_usable(idx_y):
                return idx_y
        else:
            y = fetch_yahoo_intraday(symbol, day, start=start, end=end)
            if _path_usable(y):
                return y
    if _path_usable(hist):
        return hist
    if not index_stored.empty:
        return index_stored
    return hist


def session_reference_prices(path: pd.DataFrame | None, fallback: float
                             ) -> tuple[float, float | None]:
    """(dernier prix, open de séance) pour les lignes horizontales."""
    if path is None or path.empty or "close" not in path.columns:
        return float(fallback), None
    last = float(path["close"].iloc[-1])
    open_px = None
    ts = pd.to_datetime(path["timestamp"])
    rth = path[ts.dt.time >= SESSION_OPEN]
    src = rth if not rth.empty else path
    if "open" in src.columns and pd.notna(src["open"].iloc[0]):
        open_px = float(src["open"].iloc[0])
    elif "close" in src.columns:
        open_px = float(src["close"].iloc[0])
    return last, open_px


def fetch_yahoo_intraday(symbol: str, day: str, start: datetime | None = None,
                         end: datetime | None = None) -> pd.DataFrame:
    """Bougies 1 min (ou 5 min) Yahoo. Hors ligne → vide."""
    ticker = YAHOO_TICKER.get(symbol, symbol)
    session_day = date.fromisoformat(day)
    if start is None or end is None:
        start, end = session_bounds(session_day)
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start.date().isoformat(),
                          end=(end.date() + timedelta(days=1)).isoformat(),
                          interval="1m", progress=False, auto_adjust=False,
                          threads=False, prepost=True)
        if raw is None or raw.empty:
            raw = yf.download(ticker, start=start.date().isoformat(),
                              end=(end.date() + timedelta(days=1)).isoformat(),
                              interval="5m", progress=False, auto_adjust=False,
                              threads=False, prepost=True)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        raw = raw.reset_index()
        ts_col = "Datetime" if "Datetime" in raw.columns else raw.columns[0]
        ts = pd.to_datetime(raw[ts_col])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert(ET).dt.tz_localize(None)
        out = pd.DataFrame({
            "timestamp": ts,
            "open": raw["Open"].to_numpy(dtype=float),
            "high": raw["High"].to_numpy(dtype=float),
            "low": raw["Low"].to_numpy(dtype=float),
            "close": raw["Close"].to_numpy(dtype=float),
        }).dropna(subset=["close"])
        return _clip_window(out, start, end)
    except Exception:  # noqa: BLE001 — le CLI doit rester utilisable hors ligne
        log.exception("Yahoo intraday indisponible pour %s %s", symbol, day)
        return _fetch_yahoo_chart_api(ticker, start, end)


def _fetch_yahoo_chart_api(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Repli requests sur l'API chart publique Yahoo, sans yfinance."""
    try:
        import requests
        p1 = int(start.replace(tzinfo=ET).timestamp())
        p2 = int(end.replace(tzinfo=ET).timestamp())
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
               f"?period1={p1}&period2={p2}&interval=1m&includePrePost=true")
        resp = requests.get(url, timeout=20, headers={
            "User-Agent": "Mozilla/5.0",
        })
        resp.raise_for_status()
        result = resp.json()["chart"]["result"][0]
        ts = [datetime.fromtimestamp(t, tz=ET).replace(tzinfo=None)
              for t in result["timestamp"]]
        q = result["indicators"]["quote"][0]
        out = pd.DataFrame({
            "timestamp": ts,
            "open": q["open"], "high": q["high"],
            "low": q["low"], "close": q["close"],
        }).dropna(subset=["close"])
        return _clip_window(out, start, end)
    except Exception:  # noqa: BLE001
        log.exception("API chart Yahoo indisponible pour %s", ticker)
        return pd.DataFrame()


def render_figure(surface: GradientSurface, price_path: pd.DataFrame | None,
                  title: str, lang: str = "fr", display: str = DISPLAY_HEDGE,
                  spot_open: float | None = None):
    """Heatmap Plotly + parcours du prix + ligne de spot + contour zéro."""
    import plotly.graph_objects as go

    z = apply_display(surface.values, display)
    units = units_for(surface.greek, display)
    # échelle robuste : percentile pour ne pas écraser le dégradé
    finite = z[np.isfinite(z)]
    # 90e percentile : le charm 0DTE explose à la cloche et écraserait
    # sinon tout le dégradé de la séance.
    cap = float(np.nanpercentile(np.abs(finite), 90)) if finite.size else 1.0
    cap = cap if cap > 0 else 1.0
    fig = go.Figure()
    fig.add_heatmap(
        x=surface.times, y=surface.spots, z=z,
        zmid=0.0, zmin=-cap, zmax=cap,
        colorscale=[[0.0, "#2166ac"], [0.5, "#1a1a19"], [1.0, "#e6c35c"]],
        colorbar=dict(title=units, tickfont=dict(color="#c3c2b7")),
        hovertemplate=("Heure %{x|%H:%M}<br>Spot %{y:.2f}<br>"
                       + surface.greek + " %{z:.3g}<extra></extra>"),
        name=surface.greek,
    )
    # contour zéro : frontière où l'exposition change de signe
    fig.add_contour(
        x=surface.times, y=surface.spots, z=z,
        contours=dict(start=0, end=0, size=1, coloring="none"),
        line=dict(color="#ffffff", width=1),
        showscale=False, hoverinfo="skip", name="0",
    )
    if price_path is not None and not price_path.empty:
        ts = pd.to_datetime(price_path["timestamp"])
        has_ohlc = (("open" in price_path.columns)
                    and ((price_path["open"] != price_path["close"]).any()
                         or (price_path["high"] != price_path["low"]).any()))
        if has_ohlc:
            fig.add_candlestick(
                x=ts, open=price_path["open"], high=price_path["high"],
                low=price_path["low"], close=price_path["close"],
                name="Spot", increasing=dict(line=dict(color="#3987e5")),
                decreasing=dict(line=dict(color="#e66767")),
            )
        else:
            fig.add_scatter(
                x=ts, y=price_path["close"], mode="lines", name="Spot",
                line=dict(color="#22d3ee", width=1.4),
            )
    fig.add_hline(y=surface.spot_ref, line=dict(color="#ffffff", width=1, dash="dot"),
                  annotation_text="Spot", annotation_font_color="#ffffff")
    if spot_open is not None and abs(spot_open - surface.spot_ref) > 1e-9:
        fig.add_hline(y=spot_open, line=dict(color="#c3c2b7", width=1, dash="dash"),
                      annotation_text="Open", annotation_font_color="#c3c2b7")
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#ffffff"), x=0.01),
        paper_bgcolor="#1a1a19", plot_bgcolor="#1a1a19",
        font=dict(color="#c3c2b7", size=11),
        height=640, margin=dict(l=58, r=18, t=48, b=38),
        xaxis=dict(title="Heure (ET)", gridcolor="#2c2c2a",
                   rangeslider=dict(visible=False)),
        yaxis=dict(title=surface.symbol, gridcolor="#2c2c2a"),
        showlegend=False,
    )
    return fig


def render_png(surface: GradientSurface, price_path: pd.DataFrame | None,
               out_path: str, title: str, display: str = DISPLAY_HEDGE,
               spot_open: float | None = None) -> str:
    """Export PNG pour le CLI : matplotlib, sans dépendre de kaleido."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "gex_grad", ["#2166ac", "#1a1a19", "#e6c35c"])
    z = apply_display(surface.values, display)
    units = units_for(surface.greek, display)
    finite = z[np.isfinite(z)]
    # 90e percentile : le charm 0DTE explose à la cloche et écraserait
    # sinon tout le dégradé de la séance.
    cap = float(np.nanpercentile(np.abs(finite), 90)) if finite.size else 1.0
    cap = cap if cap > 0 else 1.0
    fig, ax = plt.subplots(figsize=(12, 7), facecolor="#1a1a19")
    ax.set_facecolor("#1a1a19")
    extent = [
        0, max(len(surface.times) - 1, 1),
        float(surface.spots[0]), float(surface.spots[-1]),
    ]
    im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap,
                   vmin=-cap, vmax=cap, extent=extent)
    ax.contour(
        np.linspace(extent[0], extent[1], z.shape[1]),
        surface.spots, z, levels=[0.0], colors="white", linewidths=0.8,
    )
    if price_path is not None and not price_path.empty:
        ts = pd.to_datetime(price_path["timestamp"])
        t0, t1 = surface.times[0], surface.times[-1]
        span = max((t1 - t0).total_seconds(), 1.0)
        xs = [((pd.Timestamp(t).to_pydatetime() - t0).total_seconds() / span)
              * extent[1] for t in ts]
        ax.plot(xs, price_path["close"].to_numpy(), color="#22d3ee",
                linewidth=1.2, label="Spot")
    ax.axhline(surface.spot_ref, color="white", linestyle=":", linewidth=0.9)
    if spot_open is not None and abs(spot_open - surface.spot_ref) > 1e-9:
        ax.axhline(spot_open, color="#c3c2b7", linestyle="--", linewidth=0.8)
    n = len(surface.times)
    ticks = list(range(0, n, max(n // 8, 1)))
    ax.set_xticks(ticks)
    ax.set_xticklabels([surface.times[i].strftime("%H:%M") for i in ticks],
                       color="#c3c2b7")
    ax.tick_params(colors="#c3c2b7")
    ax.set_xlabel("Heure (ET)", color="#c3c2b7")
    ax.set_ylabel(surface.symbol, color="#c3c2b7")
    ax.set_title(title, color="white")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(units, color="#c3c2b7")
    cbar.ax.yaxis.set_tick_params(color="#c3c2b7")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#c3c2b7")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
