"""App-level tests: sign-in gate, email code sign-in, delivery and wipe."""
import smtplib

from streamlit.testing.v1 import AppTest

from photo_engine import delivery as D


class FakeSMTP:
    sent = []

    def __init__(self, *a, **k): pass
    def starttls(self): pass
    def login(self, *a): pass
    def send_message(self, msg): FakeSMTP.sent.append(msg)
    def __enter__(self): return self
    def __exit__(self, *a): pass


def test_download_only_when_nothing_configured(monkeypatch):
    for k in ("SMTP_HOST", "WHATSAPP_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()  # Continue (download only)
    assert not at.exception
    assert any(t.label == "Passport / visa photo" for t in at.tabs)


def test_email_code_sign_in_then_wipe(monkeypatch):
    for k, v in dict(SMTP_HOST="h", SMTP_USER="u", SMTP_PASSWORD="p", SMTP_FROM="f@x.io").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    FakeSMTP.sent.clear()
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.text_input[0].input("person@example.com")
    at.button[0].click().run()          # Send me a code
    body = FakeSMTP.sent[-1].get_content()
    code = body.split("code is ")[1][:6]
    at.text_input[0].input("000000" if code != "000000" else "111111")
    at.button[0].click().run()
    assert "contact" not in at.session_state   # wrong code refused
    at.text_input[0].input(code)
    at.button[0].click().run()
    assert at.session_state["contact"]["address"] == "person@example.com"
    # Wipe from the sidebar
    wipe = [b for b in at.sidebar.button if b.label.startswith("Finish and wipe")][0]
    wipe.click().run()
    assert "contact" not in at.session_state
    assert not at.exception


def test_code_hash_only_and_expiry():
    code, rec = D.new_code()
    assert code not in str(rec)
    rec["expires"] = 0
    assert not D.check_code(rec, code)


def test_phone_cleaning():
    assert D.clean_phone("+44 7700 900123") == "447700900123"
    assert D.clean_phone("0044 7700 900123") == "447700900123"


def test_whatsapp_photo_upload_send_then_delete(monkeypatch):
    import requests
    for k, v in dict(WHATSAPP_TOKEN="t", WHATSAPP_PHONE_NUMBER_ID="123", WHATSAPP_PHOTO_TEMPLATE="photo_ready").items():
        monkeypatch.setenv(k, v)
    calls = []

    class R:
        def __init__(self, data): self.status_code, self._d, self.content = 200, data, b"x"
        def json(self): return self._d

    def post(url, **kw):
        calls.append(("post", url, kw))
        return R({"id": "MEDIA1"} if url.endswith("/media") else {"messages": [{"id": "m"}]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "delete", lambda url, **kw: calls.append(("delete", url, kw)))
    D.whatsapp_send_photo("447700900123", "id.jpg", b"jpegbytes")
    assert [c[0] for c in calls] == ["post", "post", "delete"]
    msg = calls[1][2]["json"]
    assert msg["template"]["components"][0]["parameters"][0]["image"]["id"] == "MEDIA1"
    assert calls[2][1].endswith("/MEDIA1")
