"""Synthetic KIS stock-master zips and LS master rows for listing tests (independent of the parser's constants)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from typing import Any

_REST_A = (9, 5, 5, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2, 3, 1, 3, 12, 12, 8, 15, 21, 2, 7)
_REST_B = (9, 9, 9, 5, 9, 8, 9, 3, 1, 1, 1)
_WIDTHS = {
    "kospi": ((2, 1, 4, 4, 4) + (1,) * 26 + _REST_A + (1,) * 5 + _REST_B, 31),
    "kosdaq": ((2, 1, 4, 4, 4) + (1,) * 21 + _REST_A + (1,) * 4 + _REST_B, 26),
}


def kis_line(
    market: str,
    *,
    ticker: str,
    isin: str,
    name: str,
    group: str = "ST",
    admin: str = "N",
    listed: str = "20200101",
    thousands: str = "1234",
) -> bytes:
    widths, offset = _WIDTHS[market]
    fields = [b" " * width for width in widths]
    fields[0] = group.encode("ascii").ljust(widths[0])
    fields[offset + 5] = admin.encode("ascii")
    fields[offset + 18] = listed.encode("ascii").ljust(widths[offset + 18])
    fields[offset + 19] = thousands.encode("ascii").rjust(widths[offset + 19])
    head = ticker.encode("ascii").ljust(9) + isin.encode("ascii")
    return head + name.encode("cp949") + b"".join(fields)


def kis_member(lines: list[bytes]) -> bytes:
    return b"\r\n".join(lines) + b"\r\n"


def kis_envelope(market: str, member: bytes) -> bytes:
    """The Bronze JSON envelope of one KIS master capture, zip container included."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{market}_code.mst", member)
    zip_bytes = buffer.getvalue()
    return json.dumps(
        {
            "market": market,
            "zip_sha256": hashlib.sha256(zip_bytes).hexdigest(),
            "zip_b64": base64.b64encode(zip_bytes).decode("ascii"),
        },
        sort_keys=True,
    ).encode("utf-8")


def ls_master_row(ticker: str, *, gubun: str = "1", bu12: str = "01", spac: str = "N", etf: str = "0") -> dict[str, Any]:
    return {
        "shcode": ticker,
        "hname": f"name-{ticker}",
        "gubun": gubun,
        "etfgubun": etf,
        "bu12gubun": bu12,
        "spac_gubun": spac,
    }
