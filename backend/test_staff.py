"""Admins manage guards and admins, who sign in with the Google address that was added.
Run: python -m pytest test_staff.py"""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app_for_tests import auth, load_app

ADMIN, GMAIL = "admin@iiitd.ac.in", "j.doe@gmail.com"


@pytest.fixture()
def main(tmp_path):
    return load_app(tmp_path)


@pytest.fixture()
def client(main):
    return TestClient(main.app)


def add(client, headers, email=GMAIL, role="guard", name="J Doe"):
    return client.post("/api/staff", json={"name": name, "email": email, "role": role}, headers=headers)


def google(main, email, verified=True):
    return main._upsert_google_user({"email": email, "name": "G", "picture": "", "email_verified": verified})


def bearer(main, user):
    return {"Authorization": "Bearer " + main.generate_token(user)}


def test_only_admins_manage_staff(main, client):
    for role in ("student", "guard"):
        who = auth(main, f"{role}@iiitd.ac.in", role)
        assert client.get("/api/staff", headers=who).status_code == 403
        assert add(client, who).status_code == 403
        assert client.delete("/api/staff/1", headers=who).status_code == 403


@pytest.mark.parametrize("role", ["guard", "admin"])
def test_added_gmail_can_sign_in_with_google(main, client, role):
    with pytest.raises(HTTPException) as e:
        google(main, GMAIL)
    assert e.value.status_code == 403
    assert add(client, auth(main, ADMIN, "admin"), role=role).status_code == 200
    user = google(main, GMAIL)
    assert (user["email"], user["role"]) == (GMAIL, role)
    # Google may report the same mailbox with different dots
    assert google(main, "jdoe@gmail.com")["email"] == GMAIL
    for other in ("jdoe2@gmail.com", "jdoe@evil.example", "x@iiitd.ac.in.evil.example"):
        with pytest.raises(HTTPException):
            google(main, other)


def test_unverified_google_addresses_are_refused(main, client):
    add(client, auth(main, ADMIN, "admin"))
    for flag in (False, "false", None):
        with pytest.raises(HTTPException):
            google(main, GMAIL, flag)
    assert google(main, GMAIL, "true")["role"] == "guard"


def test_campus_google_accounts_still_become_students(main):
    assert google(main, "new@iiitd.ac.in")["role"] == "student"


def test_removal_signs_out_at_once(main, client):
    admin = auth(main, ADMIN, "admin")
    member = add(client, admin).json()["staff"]
    guard = bearer(main, google(main, GMAIL))
    assert client.get("/api/users", headers=guard).status_code == 200
    assert client.delete(f"/api/staff/{member['id']}", headers=admin).status_code == 200
    assert client.get("/api/users", headers=guard).status_code == 401
    token = guard["Authorization"].split()[1]
    assert client.get("/api/notifications/stream", params={"token": token}).status_code == 401
    with pytest.raises(HTTPException):
        google(main, GMAIL)
    assert client.delete(f"/api/staff/{member['id']}", headers=admin).status_code == 404


def test_students_cannot_be_removed_here(main, client):
    auth(main, "s@iiitd.ac.in")
    sid = main.db.get_user_by_email("s@iiitd.ac.in")["id"]
    assert client.delete(f"/api/staff/{sid}", headers=auth(main, ADMIN, "admin")).status_code == 404


def test_an_admin_always_remains(main, client):
    admin = auth(main, ADMIN, "admin")
    me = next(s for s in client.get("/api/staff", headers=admin).json()["staff"] if s["email"] == ADMIN)
    assert client.delete(f"/api/staff/{me['id']}", headers=admin).status_code == 400
    others = [s["id"] for s in client.get("/api/staff", headers=admin).json()["staff"] if s["role"] == "admin" and s["id"] != me["id"]]
    for i in others:
        assert client.delete(f"/api/staff/{i}", headers=admin).status_code == 200
    assert main.db.remove_staff(me["id"]) is False


def test_promoting_an_account_drops_its_old_password(main, client):
    pw, salt = main.hash_password("squatter")
    main.db.add_user({"name": "S", "email": GMAIL, "password_hash": pw, "salt": salt, "role": "student", "roll_number": "N/A", "created_at": 1})
    login = {"email": GMAIL, "password": "squatter"}
    old = client.post("/api/auth/login", json=login)
    assert old.status_code == 200
    assert add(client, auth(main, ADMIN, "admin")).status_code == 200
    assert client.post("/api/auth/login", json=login).status_code == 400


def test_bad_input_is_refused(main, client):
    admin = auth(main, ADMIN, "admin")
    for bad in ({"email": "nope"}, {"email": "a b@gmail.com"}, {"email": "a@gmail"}, {"role": "student"}, {"name": "  "}):
        assert add(client, admin, **bad).status_code == 400, bad
    assert add(client, admin).status_code == 200
    assert "already a guard" in add(client, admin, email="JDoe@gmail.com", role="admin").json()["detail"]
