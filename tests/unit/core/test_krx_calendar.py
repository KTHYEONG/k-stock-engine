"""Invariant guards for the XKRX session calendar."""

from datetime import date


def test_xkrx_calendar_excludes_seollal_holiday() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_session_calendar
    from src.core.time import KRX_TZ

    calendar = xkrx_session_calendar(start=date(2018, 2, 14), end=date(2018, 2, 19))

    assert [s.astimezone(KRX_TZ).date().isoformat() for s in calendar.sessions] == [
        "2018-02-14",
        "2018-02-19",
    ]


def test_xkrx_calendar_open_instant_is_aware_kst_open() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_session_calendar
    from src.core.time import KRX_TZ

    (session,) = xkrx_session_calendar(start=date(2019, 1, 2), end=date(2019, 1, 2)).sessions

    assert session.tzinfo is not None
    assert session.astimezone(KRX_TZ).date() == date(2019, 1, 2)


def test_xkrx_calendar_rejects_inverted_range() -> None:
    from datetime import date

    import pytest

    from src.core.krx_calendar import xkrx_session_calendar

    with pytest.raises(ValueError, match="after"):
        xkrx_session_calendar(start=date(2019, 1, 3), end=date(2019, 1, 2))


def test_xkrx_calendar_rejects_empty_range() -> None:
    from datetime import date

    import pytest

    from src.core.krx_calendar import xkrx_session_calendar

    with pytest.raises(ValueError, match=r"no .* session"):
        xkrx_session_calendar(start=date(2024, 11, 16), end=date(2024, 11, 17))


def test_xkrx_calendar_rejects_out_of_range_bounds() -> None:
    from datetime import date

    import pytest

    from src.core.krx_calendar import xkrx_session_calendar

    with pytest.raises(ValueError, match="outside"):
        xkrx_session_calendar(start=date(1990, 1, 1), end=date(1990, 1, 10))
    with pytest.raises(ValueError, match="outside"):
        xkrx_session_calendar(start=date(2019, 1, 2), end=date(2100, 1, 1))


def test_xkrx_calendar_through_is_stable_within_a_year_and_covers_next_year() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_calendar_through

    early = xkrx_calendar_through(date(2026, 1, 2))
    late = xkrx_calendar_through(date(2026, 12, 30))

    assert early.sessions == late.sessions
    assert early.sessions[0].date() == date(2000, 1, 4)
    assert early.sessions[-1].date().year == 2027
    assert xkrx_calendar_through(date(2027, 1, 4)).sessions[-1].date().year == 2028


def _per_session_reference(calendar_kwargs: dict[str, str], lo: date, hi: date) -> tuple[object, ...]:
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XKRX", **calendar_kwargs)
    opens = [
        calendar.session_open(label).to_pydatetime()
        for label in calendar.sessions
        if lo <= label.date() <= hi
    ]
    return tuple(sorted(opens))


def test_vectorized_opens_match_per_session_reference() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_calendar_through, xkrx_session_calendar
    from src.core.time import KRX_TZ

    for day in (date(2019, 6, 3), date(2026, 3, 2)):
        reference = _per_session_reference(
            {"start": "2000-01-01", "end": f"{day.year + 1}-12-31"}, date(2000, 1, 1), date(day.year + 1, 12, 31)
        )
        actual = xkrx_calendar_through(day).sessions
        assert [s.isoformat() for s in actual] == [s.isoformat() for s in reference]
        assert [type(s) for s in actual] == [type(s) for s in reference]
        assert actual == reference

    late_open = _per_session_reference({}, date(2026, 11, 19), date(2026, 11, 19))
    assert late_open[0].astimezone(KRX_TZ).isoformat().startswith("2026-11-19T09:00")

    partial = xkrx_session_calendar(start=date(2026, 11, 16), end=date(2026, 11, 20))
    assert partial.sessions == _per_session_reference({}, date(2026, 11, 16), date(2026, 11, 20))
    open_bounds = xkrx_session_calendar()
    assert open_bounds.sessions == _per_session_reference({}, date(1900, 1, 1), date(2100, 1, 1))


def test_empty_range_still_raises_without_session() -> None:
    from datetime import date

    import pytest

    from src.core.krx_calendar import xkrx_session_calendar

    with pytest.raises(ValueError, match=r"no XKRX session in range 2024-11-16\.\.2024-11-16"):
        xkrx_session_calendar(start=date(2024, 11, 16), end=date(2024, 11, 16))
