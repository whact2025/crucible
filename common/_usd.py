# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Exact accounting for the decimal USD amounts declared by the caller."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from fractions import Fraction


def usd(value: int | float) -> Fraction:
    """Read the declared decimal amount without importing binary roundoff."""

    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError("USD amount must be finite and non-negative")
    return Fraction(str(value))


def sum_usd(values: Iterable[int | float]) -> Fraction:
    return sum(map(usd, values), Fraction())


def usd_text(amount: Fraction) -> str:
    """Show a declared decimal sum even when its float equals the cap."""

    # A denominator built from decimal charges has only factors 2 and 5.
    # Its bit length bounds both exponents and thus the decimal places.
    return f"{amount:.{amount.denominator.bit_length()}f}".rstrip("0").rstrip(".")


def remaining_usd(limit: float, spent: Fraction) -> float:
    """Round down only when the next call would receive excess authority."""

    if spent < 0:
        raise ValueError("USD spend must be non-negative")
    remaining = usd(limit) - spent
    if remaining <= 0:
        return 0.0
    projected = float(remaining)
    if usd(projected) > remaining:
        return math.nextafter(projected, 0.0)
    return projected
