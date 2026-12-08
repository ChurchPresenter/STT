from stt import url_profiles

PROFILES = [{"name": "Default", "params": {"fontSize": "30"}}, {"name": "lower3rd", "params": {}}]


def test_revision_changes_with_the_settings_and_not_with_their_order():
    assert url_profiles.revision({"a": "1", "b": "2"}) == url_profiles.revision({"b": "2", "a": "1"})
    assert url_profiles.revision({"a": "1"}) != url_profiles.revision({"a": "2"})


def test_find_ignores_case_and_space():
    assert url_profiles.find(PROFILES, " default ") is PROFILES[0]
    assert url_profiles.find(PROFILES, "missing") is None
    assert url_profiles.find(PROFILES, "") is None


def test_link_params_keep_the_settings_and_say_where_they_came_from():
    params = PROFILES[0]["params"]
    linked = url_profiles.link_params(params, "/profile/Default")
    assert linked["fontSize"] == "30"
    assert linked["follow"] == "/profile/Default"
    assert linked["rev"] == url_profiles.revision(params)
    assert params == {"fontSize": "30"}, "the stored profile is not modified"
