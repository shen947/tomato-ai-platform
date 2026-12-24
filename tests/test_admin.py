import pytest

from tests.conftest import auth
from tomato.controlplane.admin import COOKIE, Sessions

H = {"X-Requested-With": "tomato"}
MSG = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}


def sign_in(client, role):
    client.app.state.settings.public_dashboard = client.app.state.settings.judge_access = True
    client.cookies.clear()
    if role == "admin":
        assert client.post("/admin/api/login", json={"token": "change-me"}).json() == {"role": "admin"}
    elif role == "judge":
        assert client.post("/admin/api/judge").json() == {"role": "judge"}


def create(client, **fields):
    return client.post("/admin/api/teams", json={"name": "Checkout", **fields}, headers=H)


def test_private_unless_switched_on(client):
    assert client.get("/admin/api/teams").status_code == 401
    assert client.post("/admin/api/judge").status_code == 403


def test_viewer_may_look_but_not_change(client):
    sign_in(client, "viewer")
    for path in ("teams", "prompts", "datasets", "runs", "audit"):
        assert client.get(f"/admin/api/{path}").status_code == 200
    assert create(client).status_code == 403


def test_wrong_tokens_are_slowed_down(client):
    codes = [client.post("/admin/api/login", json={"token": "guess"}).status_code for _ in range(12)]
    assert codes == [401] * 10 + [429] * 2


def test_forged_and_foreign_cookies_are_refused(client):
    sessions = client.app.state.sessions
    client.cookies.set(COOKIE, "admin.9999999999." + "0" * 64)
    assert client.get("/admin/api/session").json()["role"] is None
    expired = "admin.1000000000"
    client.cookies.clear()
    client.cookies.set(COOKIE, f"{expired}.{sessions._sign(expired)}")
    assert client.get("/admin/api/session").json()["role"] is None


def test_default_token_is_useless_once_deployed(client):
    settings = client.app.state.settings.model_copy(update={"render_external_url": "https://x"})
    sessions = Sessions(settings)
    assert not sessions.check_admin_token("change-me")
    assert sessions._sign("admin.1") != client.app.state.sessions._sign("admin.1")


def test_changes_need_the_custom_header(client):
    sign_in(client, "admin")
    assert client.post("/admin/api/teams", json={"name": "x"}).status_code == 400


def test_team_changes_apply_to_the_next_request(client):
    sign_in(client, "admin")
    team = create(client, routing_policy="quality").json()
    ask = lambda: client.post("/v1/chat/completions", json=MSG, headers=auth(team["api_key"]))
    assert ask().headers["x-tomato-model"] == "gemini-3.8-flash"
    patch = lambda **f: client.patch(f"/admin/api/teams/{team['id']}", json=f, headers=H)
    assert patch(routing_policy="cheapest").status_code == 200
    assert ask().headers["x-tomato-model"] == "openai/gpt-oss-20b"
    patch(budget_inr=0)
    assert ask().json()["error"]["code"] == "budget_exceeded"
    patch(budget_inr=None, rpm_limit=0)
    assert ask().json()["error"]["code"] == "rate_limit_exceeded"
    shown = next(t for t in client.get("/admin/api/teams").json()["teams"] if t["id"] == team["id"])
    assert shown["budget_inr"] is None and shown["rpm_limit"] == 0 and shown["name"] == "Checkout" and shown["tokens"] == 30
    assert team["api_key"] not in str(shown) and shown["keys"][0]["prefix"] == team["api_key"][:10]


@pytest.mark.parametrize("bad", [{"routing_policy": "random"}, {"rpm_limit": -1}, {"name": ""}, {"is_system": True},
                                 {"cache_threshold": 0.1}, {"name": None}])
def test_bad_values_are_refused(client, bad):
    sign_in(client, "admin")
    team = create(client).json()
    assert client.patch(f"/admin/api/teams/{team['id']}", json=bad, headers=H).status_code in (400, 422)


def test_revoked_key_stops_at_once(client):
    sign_in(client, "admin")
    team = create(client).json()
    key = client.post(f"/admin/api/teams/{team['id']}/keys", headers=H).json()
    assert client.post("/v1/chat/completions", json=MSG, headers=auth(key["api_key"])).status_code == 200
    assert client.delete(f"/admin/api/teams/{team['id']}/keys/{key['id']}", headers=H).status_code == 200
    assert client.post("/v1/chat/completions", json=MSG, headers=auth(key["api_key"])).status_code == 401
    assert client.post("/v1/chat/completions", json=MSG, headers=auth(team["api_key"])).status_code == 200


def test_judge_can_only_change_what_judges_made(client):
    other = client.post("/api/eval/team", json={}).json()["team_id"]
    sign_in(client, "judge")
    mine = create(client).json()["id"]
    assert client.patch(f"/admin/api/teams/{mine}", json={"rpm_limit": 5}, headers=H).status_code == 200
    assert client.patch(f"/admin/api/teams/{other}", json={"rpm_limit": 0}, headers=H).status_code == 403
    assert client.post(f"/admin/api/teams/{other}/keys", headers=H).status_code == 403

    async def protect():
        await client.app.state.prompts.create_version("guarded", [{"role": "user", "content": "x"}])
        await client.app.state.store.pool.execute("UPDATE prompts SET protected = TRUE WHERE name = 'guarded'")
    client.portal.call(protect)
    assert client.post("/admin/api/prompts/guarded/promote", json={"version": 1}, headers=H).status_code == 403
    sign_in(client, "admin")
    assert client.post("/admin/api/prompts/guarded/promote", json={"version": 1}, headers=H).status_code == 200


def test_judge_loses_access_when_it_is_switched_off(client):
    sign_in(client, "judge")
    client.app.state.settings.judge_access = False
    assert create(client).status_code == 403


def test_changes_are_audited_without_secrets(client):
    sign_in(client, "admin")
    team = create(client).json()
    client.patch(f"/admin/api/teams/{team['id']}", json={"rpm_limit": 7}, headers=H)
    entries = [e for e in client.get("/admin/api/audit").json()["entries"] if e["target"] == team["id"]]
    assert [e["action"] for e in entries] == ["changed team", "created team"]
    assert entries[0]["detail"] == {"rpm_limit": {"from": None, "to": 7}} and entries[0]["actor"] == "admin"
    assert team["api_key"] not in str(entries)
