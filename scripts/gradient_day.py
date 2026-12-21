#!/usr/bin/env python3
"""Rend la surface Gradient d'une séance passée en PNG.

Usage :
    python scripts/gradient_day.py SPX 2026-12-21 --greek charm --out gradient.png
    python scripts/gradient_day.py NDX 2026-12-18 --greek gamma --expiry all

La chaîne utilisée est le dernier snapshot persisté à ou avant l'open
(09:30 ET) de la séance — l'open interest ne bougeant qu'une fois par jour.
Le parcours du prix vient des bougies stockées, sinon de l'historique de
spots, sinon de Yahoo (^GSPC / ^NDX / SPY / QQQ).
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
    p.add_argument("--expiry", choices=("0dte", "all", "ndays"), default="0dte")
    p.add_argument("--max-days", type=int, default=7,
                   help="Horizon en jours si --expiry ndays")
    p.add_argument("--out", default="gradient.png", help="Fichier PNG de sortie")
    p.add_argument("--no-yahoo", action="store_true",
                   help="Ne pas télécharger le parcours de prix depuis Yahoo")
    args = p.parse_args(argv)

    day = date.fromisoformat(args.day)
    loaded = gradient.snapshot_at_or_before_open(args.symbol, day)
    if loaded is None:
        print(f"Aucun snapshot persisté pour {args.symbol} à ou avant l'open du {args.day}.",
              file=sys.stderr)
        return 2
    df, ts = loaded
    spot = float(df["spot"].iloc[0]) if "spot" in df.columns else float(df["strike"].median())
    surf = gradient.compute_surface(
        df, spot, args.symbol, day, greek=args.greek,
        expiry_filter=args.expiry, max_days=args.max_days, snapshot_ts=ts)
    path = gradient.load_price_path(args.symbol, args.day, allow_yahoo=not args.no_yahoo)
    title = (f"{args.symbol} {args.greek} — {args.day}  "
             f"snapshot {ts:%Y-%m-%d %H:%M}  {surf.units}")
    gradient.render_png(surf, path, args.out, title)
    print(f"écrit {args.out}  contrats={surf.n_contracts}  "
          f"grille={surf.values.shape[1]}×{surf.values.shape[0]}  {surf.units}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
