#!/usr/bin/env python3
"""Rend la surface Gradient d'une séance passée en PNG.

Usage :
    python scripts/gradient_day.py SPX 2026-12-21 --greek charm --out gradient.png
    python scripts/gradient_day.py NDX 2026-12-18 --greek gamma --expiry all

La chaîne utilisée est le dernier snapshot persisté à ou avant l'open
(09:30 ET) de la séance — l'open interest ne bougeant qu'une fois par jour.
Le parcours du prix vient des bougies futures stockées (ES/NQ) si elles
existent, sinon de l'indice, sinon de Yahoo.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gex import gradient  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Surface Gradient d'une séance (PNG)")
    p.add_argument("symbol", help="SPX, NDX, SPY ou QQQ")
    p.add_argument("day", help="Séance YYYY-MM-DD")
    p.add_argument("--greek", choices=("charm", "gamma", "vanna"), default="charm")
    p.add_argument("--expiry", choices=("0dte", "all", "ndays"), default="all")
    p.add_argument("--max-days", type=int, default=7,
                   help="Horizon en jours si --expiry ndays")
    p.add_argument("--display", choices=("hedge", "dealer"), default="hedge",
                   help="hedge = flux de couverture (défaut VS3D), dealer = delta dealer")
    p.add_argument("--out", default="gradient.png", help="Fichier PNG de sortie")
    p.add_argument("--no-yahoo", action="store_true",
                   help="Ne pas télécharger le parcours de prix depuis Yahoo")
    args = p.parse_args(argv)

    day = date.fromisoformat(args.day)
    loaded = gradient.snapshot_for_session(args.symbol, day)
    if loaded is None:
        print(f"Aucun snapshot persisté pour {args.symbol} avant la séance du {args.day}.",
              file=sys.stderr)
        return 2
    df, ts = loaded
    warn = gradient.oi_stale_warning(ts, day)
    if warn:
        print(warn, file=sys.stderr)
    chain_spot = float(df["spot"].iloc[0]) if "spot" in df.columns else float(df["strike"].median())
    path = gradient.load_price_path(
        args.symbol, args.day, allow_yahoo=not args.no_yahoo,
        cash_spot=chain_spot, snapshot_ts=ts, chain=df)
    last, open_px = gradient.session_reference_prices(path, chain_spot)
    if not gradient.session_cash_started(day) and (path is None or path.empty):
        # séance pas commencée et pas de parcours : clôture cash précédente
        last = chain_spot
    # Grille centrée sur le prix de séance, pas sur le spot parfois périmé
    # du snapshot d'ouverture (clôture de la veille).
    surf = gradient.compute_surface(
        df, last, args.symbol, day, greek=args.greek,
        expiry_filter=args.expiry, max_days=args.max_days, snapshot_ts=ts)
    surf.spot_ref = last
    title = (f"{args.symbol} {args.greek} — {args.day}  "
             f"snapshot {ts:%Y-%m-%d %H:%M}  {gradient.units_for(args.greek, args.display)}")
    gradient.render_png(surf, path, args.out, title, display=args.display, spot_open=open_px)
    print(f"écrit {args.out}  contrats={surf.n_contracts}  "
          f"grille={surf.values.shape[1]}×{surf.values.shape[0]}  "
          f"spot={last:.2f}  {gradient.units_for(args.greek, args.display)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
