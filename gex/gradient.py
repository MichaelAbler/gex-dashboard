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
STRIKE_WINDOW = 0.12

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
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def session_bounds(day: date) -> tuple[datetime, datetime]:
    """Fenêtre VS3D : clôture 16:00 de la séance précédente → 16:00 du jour."""
    start = datetime.combine(previous_session_day(day), SESSION_CLOSE)
    end = datetime.combine(day, SESSION_CLOSE)
    return start, end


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
                  expiry_filter: str = "0dte", max_days: int = 7,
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


def units_for(greek: str) -> str:
    return {
        "charm": "$ delta / heure",
        "gamma": "$ / 1% move",
        "vanna": "$ delta / point de vol",
    }[greek]


def compute_surface(df: pd.DataFrame, spot: float, symbol: str, session_day: date,
                    greek: str = "charm", expiry_filter: str = "0dte",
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
        n_contracts=int(len(chain)), units=units_for(greek),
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
                           expiry_filter: str = "0dte", max_days: int = 7,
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


def load_price_path(symbol: str, day: str, allow_yahoo: bool = False) -> pd.DataFrame:
    """Parcours intraday : bougies stockées, sinon spots d'historique, sinon Yahoo.

    Un historique d'un ou deux spots (pull de démarrage) ne suffit pas à
    tracer la séance : on passe alors à Yahoo si `allow_yahoo`.
    """
    fallback = pd.DataFrame()
    px = store.load_prices(symbol, day)
    if not px.empty:
        cols = [c for c in ("timestamp", "open", "high", "low", "close") if c in px.columns]
        path = px.sort_values("timestamp")[cols]
        if _path_usable(path):
            return path
        fallback = path
    h = store.load_history(symbol)
    if not h.empty and "spot" in h.columns:
        hts = pd.to_datetime(h["timestamp"])
        sel = h[hts.dt.strftime("%Y-%m-%d") == day].sort_values("timestamp")
        if not sel.empty:
            out = sel[["timestamp", "spot"]].rename(columns={"spot": "close"})
            out["open"] = out["high"] = out["low"] = out["close"]
            if _path_usable(out):
                return out
            if fallback.empty:
                fallback = out
    if allow_yahoo:
        y = fetch_yahoo_intraday(symbol, day)
        if y is not None and not y.empty:
            return y
    return fallback


def fetch_yahoo_intraday(symbol: str, day: str) -> pd.DataFrame:
    """Bougies 1 min (ou 5 min) Yahoo pour une séance. Hors ligne → vide."""
    ticker = YAHOO_TICKER.get(symbol, symbol)
    try:
        import yfinance as yf
        start = day
        end = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        raw = yf.download(ticker, start=start, end=end, interval="1m",
                          progress=False, auto_adjust=False, threads=False)
        if raw is None or raw.empty:
            raw = yf.download(ticker, start=start, end=end, interval="5m",
                              progress=False, auto_adjust=False, threads=False)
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
        })
        return out.dropna(subset=["close"])
    except Exception:  # noqa: BLE001 — le CLI doit rester utilisable hors ligne
        log.exception("Yahoo intraday indisponible pour %s %s", symbol, day)
        return _fetch_yahoo_chart_api(ticker, day)


def _fetch_yahoo_chart_api(ticker: str, day: str) -> pd.DataFrame:
    """Repli requests sur l'API chart publique Yahoo, sans yfinance."""
    try:
        import requests
        start = int(datetime.combine(date.fromisoformat(day), time(0, 0),
                                     tzinfo=ET).timestamp())
        end = start + 86400
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
               f"?period1={start}&period2={end}&interval=1m&includePrePost=true")
        resp = requests.get(url, timeout=20, headers={
            "User-Agent": "Mozilla/5.0",
        })
        resp.raise_for_status()
        result = resp.json()["chart"]["result"][0]
        ts = [datetime.fromtimestamp(t, tz=ET).replace(tzinfo=None)
              for t in result["timestamp"]]
        q = result["indicators"]["quote"][0]
        return pd.DataFrame({
            "timestamp": ts,
            "open": q["open"], "high": q["high"],
            "low": q["low"], "close": q["close"],
        }).dropna(subset=["close"])
    except Exception:  # noqa: BLE001
        log.exception("API chart Yahoo indisponible pour %s %s", ticker, day)
        return pd.DataFrame()


def render_figure(surface: GradientSurface, price_path: pd.DataFrame | None,
                  title: str, lang: str = "fr"):
    """Heatmap Plotly + parcours du prix + ligne de spot + contour zéro."""
    import plotly.graph_objects as go

    z = surface.values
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
        colorbar=dict(title=surface.units, tickfont=dict(color="#c3c2b7")),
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
               out_path: str, title: str) -> str:
    """Export PNG pour le CLI : matplotlib, sans dépendre de kaleido."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "gex_grad", ["#2166ac", "#1a1a19", "#e6c35c"])
    z = surface.values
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
    cbar.set_label(surface.units, color="#c3c2b7")
    cbar.ax.yaxis.set_tick_params(color="#c3c2b7")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#c3c2b7")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
