"""Profile options (explore_policy.yaml) and location → jurisdiction filter."""

from legalrag.explore.profile import UserProfile, Where, filter_province, profile_options
from legalrag.ingestion.canlegal_loader import _court_config


def test_province_codes_are_strings() -> None:
    """Unquoted YAML codes break silently (ON parses as True)."""
    for p in profile_options()["provinces"]:
        assert isinstance(p["code"], str), p


def test_province_codes_match_ingestion_jurisdictions() -> None:
    """Every province option must be a jurisdiction the index can contain."""
    cfg = _court_config()
    known = {j for _, j in cfg["courts"].values()} | {j for _, j in cfg["rules"]}
    for p in profile_options()["provinces"]:
        if not p.get("all_of_canada"):
            assert p["code"] in known, p


def test_filter_province() -> None:
    assert filter_province("ON") == "ON"
    assert filter_province("BC") == "BC"
    for code in ("all", "outside", "undisclosed", "", "XX"):
        assert filter_province(code) is None


def test_where_sets_what_is_searched() -> None:
    always = ["federal", "unknown"]
    assert Where(province="AB").jurisdictions(always) == ["AB", "federal", "unknown"]
    assert Where(province="AB", federal=False).jurisdictions(always) == ["AB", "unknown"]
    assert Where(province="all").jurisdictions(always) is None
    without_federal = Where(province="all", federal=False).jurisdictions(always)
    assert "federal" not in without_federal and {"BC", "NU", "unknown"} <= set(without_federal)


def test_where_replaces_the_province_of_the_profile_for_one_run() -> None:
    profile = UserProfile(user_id="u", display_name="U", province="BC", familiarity="some")
    assert Where(province="ON").profile(profile).province == "ON"
    assert profile.province == "BC"
    assert Where(province="ON").profile(None) is None
