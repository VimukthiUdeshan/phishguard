from src.features import FEATURE_NAMES, extract, feature_matrix


def test_feature_count_consistent():
    assert feature_matrix(["http://a.com", "b.org/x?y=1"]).shape == (2, len(FEATURE_NAMES))


def test_ip_and_keywords():
    f = extract("http://192.168.0.1/secure/login.php")
    assert f["has_ip_host"] == 1 and f["n_susp_words"] >= 2


def test_https_flag():
    assert extract("https://example.com")["is_https"] == 1
    assert extract("example.com")["is_https"] == 0


def test_garbage_does_not_crash():
    extract("http://[::1")
    extract("")
