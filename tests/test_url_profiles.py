from stt import url_profiles

PROFILES = [{"name": "Default", "params": {"fontSize": "30"}}, {"name": "lower3rd", "params": {}}]


def test_revision_changes_with_the_settings_and_not_with_their_order():
    assert url_profiles.revision({"a": "1", "b": "2"}) == url_profiles.revision({"b": "2", "a": "1"})
    assert url_profiles.revision({"a": "1"}) != url_profiles.revision({"a": "2"})


def test_find_ignores_case_and_space():
    assert url_profiles.find(PROFILES, " default ") is PROFILES[0]
    assert url_profiles.find(PROFILES, "missing") is None
    assert url_profiles.find(PROFILES, "") is None


def test_the_page_is_given_the_settings_and_where_they_came_from():
    params = {"fontFamily": "Open Sans", "textColor": "ffffff", "unset": None}
    page = url_profiles.for_page(params, "/profile/Default")
    assert page == {"follow": "/profile/Default", "rev": url_profiles.revision(params),
                    "query": "fontFamily=Open+Sans&textColor=ffffff"}


def test_a_saved_long_address_leads_back_to_its_short_link():
    params = {"fontSize": "30", "layout": "side_by_side"}
    saved = {**params, "follow": "/", "rev": url_profiles.revision(params)}
    assert url_profiles.saved_link(saved) == "/"
    assert url_profiles.saved_link({**saved, "follow": "/profile/lower3rd"}) == "/profile/lower3rd"


def test_an_address_of_somebodys_own_is_left_alone():
    params = {"fontSize": "30"}
    saved = {**params, "follow": "/", "rev": url_profiles.revision(params)}
    assert url_profiles.saved_link(params) is None
    assert url_profiles.saved_link({**saved, "fontSize": "52"}) is None
    for elsewhere in ("//example.com", "https://example.com", "/api/server/restart", "/\n", ""):
        assert url_profiles.saved_link({**saved, "follow": elsewhere}) is None
