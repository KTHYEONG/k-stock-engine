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

    from src.core.krx_calendar import KSE_XKRX_NAME

    calendar = xcals.get_calendar(KSE_XKRX_NAME, **calendar_kwargs)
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


def _kst_dates(sessions: tuple[object, ...]) -> set[date]:
    from src.core.time import KRX_TZ

    return {moment.astimezone(KRX_TZ).date() for moment in sessions}  # type: ignore[attr-defined]


def test_closure_override_removes_2027_07_19() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_calendar_through
    from src.ops.guards import trading_day

    days = _kst_dates(xkrx_calendar_through(date(2027, 1, 4)).sessions)

    assert date(2027, 7, 19) not in days
    assert {date(2027, 7, 16), date(2027, 7, 20)} <= days
    assert trading_day(date(2027, 7, 19)) is False


def test_closure_override_removes_2026_07_17() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_calendar_through
    from src.ops.guards import trading_day

    days = _kst_dates(xkrx_calendar_through(date(2026, 1, 2)).sessions)

    assert date(2026, 7, 17) not in days
    assert {date(2026, 7, 16), date(2026, 7, 20)} <= days
    assert trading_day(date(2026, 7, 17)) is False


def test_closure_override_ratchet() -> None:
    import exchange_calendars as xcals

    from src.core.krx_calendar import KRX_CLOSED_OVERRIDES

    for day in sorted(KRX_CLOSED_OVERRIDES):
        upstream = xcals.get_calendar("XKRX", start="2000-01-01", end=f"{day.year + 1}-12-31")
        assert upstream.is_session(day), f"remove {day} from KRX_CLOSED_OVERRIDES"


def test_upstream_2027_closures_present() -> None:
    from datetime import date, timedelta

    from src.core.krx_calendar import xkrx_calendar_through

    sessions = _kst_dates(xkrx_calendar_through(date(2027, 6, 1)).sessions)
    weekdays = [date(2027, 1, 1) + timedelta(days=i) for i in range(365)]
    closed = {day for day in weekdays if day.weekday() < 5 and day not in sessions}

    assert closed == {
        date(2027, 1, 1),
        date(2027, 2, 8),
        date(2027, 2, 9),
        date(2027, 3, 1),
        date(2027, 5, 3),
        date(2027, 5, 5),
        date(2027, 5, 13),
        date(2027, 7, 19),
        date(2027, 8, 16),
        date(2027, 9, 14),
        date(2027, 9, 15),
        date(2027, 9, 16),
        date(2027, 10, 4),
        date(2027, 10, 11),
        date(2027, 12, 27),
        date(2027, 12, 31),
    }
    assert date(2026, 12, 31) not in _kst_dates(xkrx_calendar_through(date(2026, 1, 2)).sessions)


def test_first_session_2027_opens_at_ten() -> None:
    from datetime import date

    from src.core.krx_calendar import verified_session_open, xkrx_calendar_through
    from src.core.time import KRX_TZ

    (open_instant,) = [
        moment
        for moment in xkrx_calendar_through(date(2027, 1, 4)).sessions
        if moment.astimezone(KRX_TZ).date() == date(2027, 1, 4)
    ]

    local = open_instant.astimezone(KRX_TZ)
    assert (local.hour, local.minute) == (10, 0)
    assert verified_session_open(date(2027, 1, 4), open_instant) == open_instant


def test_explicit_horizon_reaches_following_year() -> None:
    from datetime import date

    from src.core.krx_calendar import xkrx_calendar_through

    assert xkrx_calendar_through(date(2027, 6, 1)).sessions[-1].date() == date(2028, 12, 28)


def test_previous_session_skips_closure_override() -> None:
    from datetime import date

    from src.ops.jobs import _previous_session

    assert _previous_session(date(2027, 7, 20)) == date(2027, 7, 16)
