"""KIS master capture parsing, evening-capture selection and LS listing filter."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import pytest

from src.core.pit import PITDataError
from src.core.time import KRX_TZ
from src.data import kis_listing
from src.data.evidence_sources import KIS_STOCK_MASTER_SOURCE, LS_QUOTE_MASTER_SOURCE
from src.data.kis_listing import (
    listing_digest,
    parse_kis_master_payload,
    session_kis_listing,
    session_kis_rows,
    session_listing_digest,
    session_ls_listing,
)
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
from tests.fixtures import seed_receipts
from tests.fixtures.kis_listing_fixtures import kis_envelope, kis_line, kis_member, ls_master_row

SESSION = date(2026, 3, 5)


def _kospi_member(thousands: str = "5969782") -> bytes:
    return kis_member([
        kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자", thousands=thousands),
        kis_line("kospi", ticker="012450", isin="KR7012450003", name="한화에어로스페이스"),
    ])


def _kosdaq_member() -> bytes:
    return kis_member([
        kis_line("kosdaq", ticker="086520", isin="KR7086520004", name="에코프로", admin="Y", thousands="1000"),
    ])


def test_layout_widths_sum() -> None:
    """Fixed-width tail lengths of the two KIS master layouts are 227 and 221 bytes."""
    assert sum(kis_listing._KOSPI_WIDTHS) == 227
    assert sum(kis_listing._KOSDAQ_WIDTHS) == 221


def test_parses_kospi_and_kosdaq_rows() -> None:
    kospi = parse_kis_master_payload(kis_envelope("kospi", _kospi_member()))
    kosdaq = parse_kis_master_payload(kis_envelope("kosdaq", _kosdaq_member()))

    row = kospi["005930"]
    assert (row.isin, row.name, row.market, row.group) == ("KR7005930003", "삼성전자", "KOSPI", "ST")
    assert row.administrative is False
    assert row.listed_on == date(2020, 1, 1)
    assert row.listed_shares_thousands == 5969782
    other = kosdaq["086520"]
    assert (other.market, other.administrative, other.listed_shares_thousands) == ("KOSDAQ", True, 1000)


def test_rejects_bad_flag_or_length() -> None:
    bad_flag = kis_member([kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자", admin="X")])
    with pytest.raises(PITDataError, match="administrative"):
        parse_kis_master_payload(kis_envelope("kospi", bad_flag))

    short = kis_member([b"005930   KR7005930003"])
    with pytest.raises(PITDataError, match="shorter"):
        parse_kis_master_payload(kis_envelope("kospi", short))

    duplicate = kis_member([
        kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자"),
        kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자"),
    ])
    with pytest.raises(PITDataError, match="repeats"):
        parse_kis_master_payload(kis_envelope("kospi", duplicate))


def test_rejects_hash_mismatch() -> None:
    raw = json.loads(kis_envelope("kospi", _kospi_member()))
    raw["zip_sha256"] = "0" * 64
    with pytest.raises(PITDataError, match="hash mismatch"):
        parse_kis_master_payload(json.dumps(raw).encode("utf-8"))


def _seed_kis(tmp_path: Path, captures: list[tuple[str, datetime, bytes]]) -> ReceiptCatalog:
    bronze = tmp_path / "bronze"
    entries: list[ReceiptIndexEntry] = []
    for market, retrieved, member in captures:
        raw = kis_envelope(market, member)
        path = bronze / "kis" / hashlib.sha256(raw).hexdigest() / "payload.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        entries.append(
            ReceiptIndexEntry(
                source=KIS_STOCK_MASTER_SOURCE,
                natural_key=f"{market}:{retrieved:%Y-%m-%dT%H%M}",
                as_of=retrieved.date(),
                fiscal_period=None,
                status=EvidenceStatus.SUCCESS,
                content_hash=hashlib.sha256(raw).hexdigest(),
                retrieved_at=retrieved,
                payload_path=path,
            )
        )
    catalog = ReceiptCatalog(bronze / "catalog")
    seed_receipts(catalog, entries)
    return catalog


def test_morning_capture_is_never_used(tmp_path: Path) -> None:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    morning = datetime(2026, 3, 6, 8, 50, tzinfo=KRX_TZ)
    catalog = _seed_kis(
        tmp_path,
        [
            ("kospi", evening, _kospi_member("100")),
            ("kosdaq", evening, _kosdaq_member()),
            ("kospi", morning, _kospi_member("999")),
        ],
    )

    result = session_kis_listing(catalog, SESSION)
    assert result is not None
    assert result[0]["005930"].listed_shares_thousands == 100
    assert session_kis_listing(catalog, date(2026, 3, 6)) is None


def test_latest_evening_capture_wins(tmp_path: Path) -> None:
    early = datetime(2026, 3, 5, 18, 31, tzinfo=KRX_TZ)
    late = datetime(2026, 3, 5, 18, 39, tzinfo=KRX_TZ)
    catalog = _seed_kis(
        tmp_path,
        [
            ("kospi", early, _kospi_member("100")),
            ("kospi", late, _kospi_member("200")),
            ("kosdaq", early, _kosdaq_member()),
        ],
    )

    result = session_kis_listing(catalog, SESSION)
    assert result is not None
    rows, digest = result
    assert rows["005930"].listed_shares_thousands == 200
    assert digest.startswith("bronze:")


def test_listing_needs_both_markets(tmp_path: Path) -> None:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    catalog = _seed_kis(tmp_path, [("kospi", evening, _kospi_member())])
    assert session_kis_listing(catalog, SESSION) is None


def test_ls_listing_keeps_ordinary_equity_rows(tmp_path: Path) -> None:
    rows = [
        ls_master_row("005930"),
        ls_master_row("069500", etf="1", bu12="08"),
        ls_master_row("000070", gubun="2", bu12="03"),
        ls_master_row("999999", bu12="15"),
        ls_master_row("888888", gubun="0"),
    ]
    raw = json.dumps({"rows": rows}, ensure_ascii=False).encode("utf-8")
    path = tmp_path / "bronze" / "ls" / "payload.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    catalog = ReceiptCatalog(tmp_path / "bronze" / "catalog")
    seed_receipts(
        catalog,
        [
            ReceiptIndexEntry(
                source=LS_QUOTE_MASTER_SOURCE,
                natural_key=SESSION.isoformat(),
                as_of=SESSION,
                fiscal_period=None,
                status=EvidenceStatus.SUCCESS,
                content_hash=hashlib.sha256(raw).hexdigest(),
                retrieved_at=datetime(2026, 3, 5, 18, 0, tzinfo=KRX_TZ),
                payload_path=path,
            )
        ],
    )

    result = session_ls_listing(catalog, SESSION)
    assert result is not None
    listing, content_hash = result
    assert sorted(listing) == ["000070", "005930"]
    assert content_hash == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize(
    ("line_kwargs", "match"),
    [
        ({"listed": "20201345"}, "listing date"),
        ({"thousands": "12a"}, "listed shares"),
        ({"ticker": "", "name": "삼성전자"}, "short code"),
        ({"name": "가", "isin": "KR7005930003"}, None),
    ],
)
def test_malformed_fields_fail_closed(line_kwargs: dict[str, str], match: str | None) -> None:
    from tests.fixtures.kis_listing_fixtures import kis_line

    values = {"ticker": "005930", "isin": "KR7005930003", "name": "삼성전자"} | line_kwargs
    line = kis_line("kospi", **values)
    if match is None:
        assert parse_kis_master_payload(kis_envelope("kospi", kis_member([line])))["005930"].name == "가"
        return
    with pytest.raises(PITDataError, match=match):
        parse_kis_master_payload(kis_envelope("kospi", kis_member([line])))


def test_non_cp949_name_fails_closed() -> None:
    from tests.fixtures.kis_listing_fixtures import kis_line

    line = kis_line("kospi", ticker="005930", isin="KR7005930003", name="가").replace("가".encode("cp949"), b"\xff\xfe")
    with pytest.raises(PITDataError, match="not cp949"):
        parse_kis_master_payload(kis_envelope("kospi", kis_member([line])))


def test_blank_listing_date_and_shares_are_absent() -> None:
    from tests.fixtures.kis_listing_fixtures import kis_line

    line = kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자", listed="00000000", thousands="")
    row = parse_kis_master_payload(kis_envelope("kospi", kis_member([line])))["005930"]
    assert (row.listed_on, row.listed_shares_thousands) == (None, None)


def test_empty_member_fails_closed() -> None:
    with pytest.raises(PITDataError, match="has no rows"):
        parse_kis_master_payload(kis_envelope("kospi", kis_member([])))


def _envelope_document(market: str = "kospi") -> dict:
    return json.loads(kis_envelope(market, _kospi_member()))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda: b"not json", "not valid JSON"),
        (lambda: b"[1, 2]", "must be an object"),
        (lambda: json.dumps(_envelope_document("nasdaq")).encode(), "unknown KIS master market"),
        (lambda: json.dumps(_envelope_document() | {"zip_b64": "!!!"}).encode(), "zip is malformed"),
        (lambda: json.dumps(_envelope_document() | {"zip_b64": "AAAA", "zip_sha256": hashlib.sha256(b"\x00\x00\x00").hexdigest()}).encode(), "unreadable"),
    ],
)
def test_malformed_envelope_fails_closed(mutate, match: str) -> None:
    with pytest.raises(PITDataError, match=match):
        parse_kis_master_payload(mutate())


def test_zip_with_two_members_fails_closed() -> None:
    import base64
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("kospi_code.mst", _kospi_member())
        archive.writestr("extra.mst", _kospi_member())
    zip_bytes = buffer.getvalue()
    raw = json.dumps({
        "market": "kospi",
        "zip_sha256": hashlib.sha256(zip_bytes).hexdigest(),
        "zip_b64": base64.b64encode(zip_bytes).decode("ascii"),
    }).encode()
    with pytest.raises(PITDataError, match="one member"):
        parse_kis_master_payload(raw)


def test_unreadable_kis_payload_fails_closed(tmp_path: Path) -> None:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    catalog = _seed_kis(tmp_path, [("kospi", evening, _kospi_member()), ("kosdaq", evening, _kosdaq_member())])
    for path in (tmp_path / "bronze" / "kis").glob("*/payload.json"):
        path.unlink()
    with pytest.raises(PITDataError, match="unreadable"):
        session_kis_listing(catalog, SESSION)


def test_tampered_kis_payload_fails_closed(tmp_path: Path) -> None:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    catalog = _seed_kis(tmp_path, [("kospi", evening, _kospi_member()), ("kosdaq", evening, _kosdaq_member())])
    path = next((tmp_path / "bronze" / "kis").glob("*/payload.json"))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(PITDataError, match="hash mismatch"):
        session_kis_listing(catalog, SESSION)


def test_other_markets_and_cross_market_duplicates(tmp_path: Path) -> None:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    other = kis_member([kis_line("kosdaq", ticker="005930", isin="KR7005930003", name="중복")])
    catalog = _seed_kis(
        tmp_path,
        [
            ("kospi", evening, _kospi_member()),
            ("kosdaq", evening, _kosdaq_member()),
            ("nasdaq", evening, _kosdaq_member()),
        ],
    )
    assert session_kis_listing(catalog, SESSION) is not None

    duplicate_catalog = _seed_kis(
        tmp_path / "dup",
        [("kospi", evening, _kospi_member()), ("kosdaq", evening, other)],
    )
    with pytest.raises(PITDataError, match="repeat ticker 005930"):
        session_kis_listing(duplicate_catalog, SESSION)


def _seed_ls_raw(tmp_path: Path, raw: bytes) -> ReceiptCatalog:
    path = tmp_path / "bronze" / "ls" / "payload.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    catalog = ReceiptCatalog(tmp_path / "bronze" / "catalog")
    seed_receipts(
        catalog,
        [
            ReceiptIndexEntry(
                source=LS_QUOTE_MASTER_SOURCE,
                natural_key=SESSION.isoformat(),
                as_of=SESSION,
                fiscal_period=None,
                status=EvidenceStatus.SUCCESS,
                content_hash=hashlib.sha256(raw).hexdigest(),
                retrieved_at=datetime(2026, 3, 5, 18, 0, tzinfo=KRX_TZ),
                payload_path=path,
            )
        ],
    )
    return catalog


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"not json", "not valid JSON"),
        (b'{"rows": 1}', "no rows list"),
        (b'{"rows": [1]}', "not an object"),
        (b'{"rows": [{"gubun": "1", "etfgubun": "0", "bu12gubun": "01", "shcode": " "}]}', "lacks a short code"),
        (
            b'{"rows": [{"gubun": "1", "etfgubun": "0", "bu12gubun": "01", "shcode": "005930"},'
            b' {"gubun": "1", "etfgubun": "0", "bu12gubun": "01", "shcode": "005930"}]}',
            "repeats ticker",
        ),
        (b'{"rows": [{"gubun": "1", "etfgubun": "0", "shcode": "005930"}]}', "no ordinary equity"),
    ],
)
def test_malformed_ls_master_fails_closed(tmp_path: Path, raw: bytes, match: str) -> None:
    with pytest.raises(PITDataError, match=match):
        session_ls_listing(_seed_ls_raw(tmp_path, raw), SESSION)


def test_negative_shares_fail_and_zero_shares_are_absent() -> None:
    def _parse(thousands: str) -> int | None:
        line = kis_line("kospi", ticker="005930", isin="KR7005930003", name="삼성전자", thousands=thousands)
        return parse_kis_master_payload(kis_envelope("kospi", kis_member([line])))["005930"].listed_shares_thousands

    assert _parse("0") is None
    with pytest.raises(PITDataError, match="negative"):
        _parse("-1")


def _seed_both(tmp_path: Path, tickers: list[str], *, kospi: bytes | None = None) -> ReceiptCatalog:
    evening = datetime(2026, 3, 5, 18, 35, tzinfo=KRX_TZ)
    raw = json.dumps({"rows": [ls_master_row(ticker) for ticker in tickers]}).encode("utf-8")
    _seed_ls_raw(tmp_path, raw)
    return _seed_kis(tmp_path, [("kospi", evening, kospi or _kospi_member()), ("kosdaq", evening, _kosdaq_member())])


def test_listing_digest_needs_plausible_coverage(tmp_path: Path) -> None:
    # Given: usable listings of two tickers
    catalog = _seed_both(tmp_path / "ok", ["005930", "012450"])
    kis, ls = session_kis_listing(catalog, SESSION), session_ls_listing(catalog, SESSION)
    assert kis is not None
    assert ls is not None

    # Then: the digest exists at the floor and is empty below it
    assert session_listing_digest(catalog, SESSION, min_tickers=2) == listing_digest(kis[1], ls[1])
    assert session_listing_digest(catalog, SESSION, min_tickers=3) == ""

    # And: more KIS gaps than the universe build accepts also yields no digest
    gaps = _seed_both(tmp_path / "gaps", ["005930", *(f"10000{i}" for i in range(6))])
    assert session_listing_digest(gaps, SESSION) == ""


def test_unusable_kis_capture_reads_as_absent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # Given: a KIS capture whose fixed-width layout changed
    catalog = _seed_both(tmp_path, ["005930"], kospi=b"changed layout\r\n")
    with pytest.raises(PITDataError):
        session_kis_listing(catalog, SESSION)
    with caplog.at_level("WARNING"):
        assert session_kis_rows(catalog, SESSION) is None
        assert session_listing_digest(catalog, SESSION) == ""
    assert "status=UNUSABLE" in caplog.text
