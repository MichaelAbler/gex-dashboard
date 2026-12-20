"""Session HTTP des pulls CBOE (gex/ingest.py).

Hors ligne, comme le reste de la suite : on vérifie que la session partagée
envoie le Referer désormais exigé par cdn-api.cboe.com, et que le retry
n'a pas bougé. fetch_chain et fetch_index_spot (VIX) passent tous les deux
par cette session.
"""
from gex.ingest import _CBOE_HEADERS, _SESSION


def test_session_cboe_envoie_le_referer_exige():
    """Sans Referer cboe.com, le CDN répond 403 même avec un User-Agent
    navigateur — c'est ce qui cassait le dashboard."""
    assert _SESSION.headers.get("Referer") == "https://www.cboe.com/"
    assert _SESSION.headers.get("Accept") == _CBOE_HEADERS["Accept"]
    assert "Mozilla/5.0" in _SESSION.headers.get("User-Agent", "")


def test_session_cboe_conserve_le_retry():
    retry = _SESSION.get_adapter("https://cdn.cboe.com/").max_retries
    assert retry.total == 4
    assert retry.backoff_factor == 2.0
    assert set(retry.status_forcelist) >= {429, 500, 502, 503, 504}
