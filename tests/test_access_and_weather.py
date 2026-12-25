"""Who may see the admin page, and what happens when the weather service does not answer."""
import types

import pytest
import requests
from test_first_start import start_copy

ACCOUNT = {"username": "farmer", "password": "secret-1"}
SOIL = {"nitrogen": "90", "phosphorous": "42", "pottasium": "43", "ph": "6.5", "rainfall": "202", "city": "Mysore"}


@pytest.fixture
def module(tmp_path, monkeypatch):
    module = start_copy(tmp_path, monkeypatch)
    module.app.config["WTF_CSRF_ENABLED"] = False
    return module


@pytest.fixture
def client(module):
    return module.app.test_client()


def log_in_as_user(client):
    client.post("/signup", data=ACCOUNT)
    assert client.post("/login", data=ACCOUNT).headers["Location"].endswith("/dashboard")


def test_a_normal_user_cannot_open_the_admin_page(client):
    log_in_as_user(client)
    answer = client.get("/admindashboard")
    assert answer.status_code == 302
    assert answer.headers["Location"].endswith("/AdminLogin")


def test_nobody_can_make_himself_an_administrator(module, client):
    client.post("/reg", data=ACCOUNT)
    log_in_as_user(client)
    client.post("/reg", data=ACCOUNT)
    with module.app.app_context():
        assert module.UserAdmin.query.count() == 0


def test_an_administrator_stays_an_administrator(module, client):
    client.post("/signup", data={"username": "somebody", "password": "secret-1"})
    made = module.app.test_cli_runner().invoke(args=["create-admin", "chief", "--password", "secret-2"])
    assert made.exit_code == 0, made.output
    client.post("/AdminLogin", data={"username": "chief", "password": "secret-2"})
    page = client.get("/admindashboard")
    assert page.status_code == 200
    assert b"somebody" in page.data
    client.post("/reg", data={"username": "second", "password": "secret-3"})
    with module.app.app_context():
        assert [a.username for a in module.UserAdmin.query.all()] == ["chief", "second"]


def service(module, monkeypatch, answer):
    def get(url, params=None, timeout=None):
        assert timeout, "a request without a time limit can block the server"
        found = answer(url)
        if isinstance(found, Exception):
            raise found
        return types.SimpleNamespace(json=lambda: found)

    monkeypatch.setattr(module, "requests", types.SimpleNamespace(get=get, RequestException=requests.RequestException))


@pytest.mark.parametrize("answer", [{"results": []}, {}, {"error": True}, requests.ConnectionError("no network")])
def test_a_missing_weather_answer_gives_a_page_and_no_crash(module, client, monkeypatch, answer):
    service(module, monkeypatch, lambda url: answer)
    page = client.post("/crop-predict", data=SOIL)
    assert page.status_code == 200
    assert b"ry again" in page.data


def test_the_weather_of_the_indian_city_is_used(module, monkeypatch):
    places = {"results": [{"latitude": 1, "longitude": 1, "country_code": "US"}, {"latitude": 12.3, "longitude": 76.6, "country_code": "IN"}]}
    service(module, monkeypatch, lambda url: places if "geocoding" in url else {"current": {"temperature_2m": 24.37, "relative_humidity_2m": 61}})
    assert module.weather_fetch("Mysore") == (24.37, 61)
