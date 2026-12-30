# -*- coding: utf-8 -*-
"""Hız figürleri: atın önceki koşulardaki derecelerinden sızıntısız güç ölçüsü.

Her koşuda süre koşu içinde standartlaştırılır:  z = -(süre - ort) / ss   (yüksek = hızlı).
Koşu içi olduğu için mesafe, pist ve günün pist hızı kendiliğinden elenir.
Atın önceki koşularından: hiz_son, hiz_ort3, hiz_max5, fark_son (% birinciden yavaş), derece_n.
Bugünün (program) satırlarında süre yoktur; değerler yalnızca geçmişten gelir.

Test (scripts/walkforward_hiz.py, 2025–Ara 2026, 12.136 koşu): piyasasız LightGBM log-loss 1,948 → 1,901.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import parse_derece

HIZ_FEATURES = ["hiz_son", "hiz_ort3", "hiz_max5", "fark_son", "derece_n"]
_K = ["tarih", "sehir", "kosu_no"]


def hiz_figurleri(d: pd.DataFrame) -> pd.DataFrame:
    """Bellek: hesap tüm tablo yerine yalnızca gereken kolonlarla yapılır, sonuç
    kolonları index üzerinden geri yazılır (eski sürümle birebir aynı değerler)."""
    d = d.copy(deep=False)           # yeni kolonlar çağıranın tablosuna eklenmesin
    s = d[_K + ["at"]].copy()
    sure = d["Derece"].map(parse_derece) if "Derece" in d else pd.Series(np.nan, index=d.index)
    s["_sure"] = pd.to_numeric(sure, errors="coerce")
    g = s.groupby(_K)["_sure"]
    ok = g.transform("count") >= 3
    s["_z"] = np.where(ok, -(s["_sure"] - g.transform("mean")) / g.transform("std"), np.nan)
    s["_fark"] = np.where(ok, s["_sure"] / g.transform("min") - 1, np.nan)
    s = s.sort_values(["at", "tarih", "kosu_no"])
    h = s.groupby("at")
    s["hiz_son"] = h["_z"].shift(1)
    s["fark_son"] = h["_fark"].shift(1)
    s["hiz_ort3"] = h["_z"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    s["hiz_max5"] = h["_z"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).max())
    s["derece_n"] = h["_z"].transform(lambda x: x.shift(1).notna().cumsum())
    for c in ("hiz_son", "fark_son", "hiz_ort3", "hiz_max5", "derece_n"):  # eski kolon sırası
        d[c] = s[c]                  # index hizalı atama
    if not d.index.is_monotonic_increasing:
        d = d.sort_index()
    return d
