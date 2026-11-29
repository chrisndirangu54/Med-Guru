import json
import time
from fastapi.testclient import TestClient
import app

import pytest

@pytest.fixture(autouse=True)
def fake_sessions(monkeypatch, tmp_path):
    monkeypatch.setenv("MED_GURU_DB", str(tmp_path / "review.db"))
    monkeypatch.setenv("MED_GURU_AUTH_DB", str(tmp_path / "auth.db"))
    monkeypatch.setattr(app.auth, "session", lambda token: {"username":"Demo","role":token} if token in app.auth.ROLES else None)

class RoleClient:
    def __init__(self):
        self.raw=TestClient(app.app)
    def post(self,path,**kw):
        body=kw.get("json") or {}
        role="clinician"
        if path.startswith("/pharmacy/") or body.get("workflow")=="pharmacy":
            role="pharmacist"
        if path.startswith("/staffing/") or body.get("workflow")=="staffing":
            role="duty_manager"
        if path.endswith("/decision"):
            role=body.get("role","clinician")
        kw.setdefault("headers",{"Authorization":"Bearer "+role})
        return self.raw.post(path,**kw)
    def get(self,path,**kw):
        kw.setdefault("headers",{"Authorization":"Bearer pharmacist"})
        return self.raw.get(path,**kw)

client=RoleClient()

def test_medicine_missing():
    r = client.post("/pharmacy/validate", json={"fictional_data": True})
    assert r.status_code == 200
    assert len(r.json()["missing_fields"]) == 4

def test_staff_unknown_excluded():
    r = client.post("/staffing/replacements", json={
        "fictional_data": True, "required_qualification": "RN",
        "candidates": [{"staff_id": "DEMO-1", "qualifications": ["RN"], "available": True}]
    })
    assert r.json()["eligible"] == []
    assert len(r.json()["excluded"]) == 1

def test_evidence_filter():
    raw = '{"suggestions":[{"kind":"unclear","evidence":"not present","comment":"Clarify?"}]}'
    assert app.check_review(raw, "Fictional note") == []

CLAUDE_META = {"model": "claude-opus-5-5", "input_tokens": 10, "output_tokens": 20, "cost_usd": 0.0004}

def test_claude_review(monkeypatch):
    monkeypatch.setenv("ALLOW_CLAUDE", "true")
    monkeypatch.setattr(app, "claude_call", lambda _: ('{"suggestions":[]}', CLAUDE_META))
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True, "allow_cloud":True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["provider"] == "claude" and body["model"] == "claude-opus-5-5" and body["cost_usd"] == 0.0004
    assert body["status"] == "pending_clinician_review"

@pytest.mark.parametrize("server,consent", [("false", True), ("true", False), ("false", False)])
def test_claude_requires_server_and_request_consent(monkeypatch, server, consent):
    called = []
    monkeypatch.setattr(app, "claude_call", lambda s: called.append(s) or ('{"suggestions":[]}', CLAUDE_META))
    monkeypatch.setenv("ALLOW_CLAUDE", server)
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True, "allow_cloud":consent})
    assert r.status_code == 503 and called == []

def test_claude_unavailable(monkeypatch):
    def unavailable(_):
        raise ValueError("unavailable")
    monkeypatch.setenv("ALLOW_CLAUDE", "true")
    monkeypatch.setattr(app, "claude_call", unavailable)
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True, "allow_cloud":True})
    assert r.status_code == 503

def test_fictional_attestation_required():
    r = client.post("/clinical/review", json={"draft":"Example", "fictional_data":False})
    assert r.status_code == 422


def test_demo_review_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv("MED_GURU_DB", str(tmp_path / "test.db"))
    upload=client.post("/pharmacy/documents",files={"file":("demo.txt",b"Fictional attachment","text/plain")},data={"fictional_data":"true"})
    assert upload.status_code==200
    r = client.post("/demo/reviews", json={"workflow":"pharmacy","payload":{
        "fictional_data":True,"medicine_name":"DEMO","requester":"DEMO","rationale":"Example",
        "supporting_document_reference":"DEMO-FILE","document_id":upload.json()["document_id"]}})
    assert r.status_code == 200
    rid = r.json()["id"]
    decision = {"fictional_data":True,"reviewer":"Demo","role":"pharmacist",
                "disposition":"accept","reason":"Checked fictional fields","confirmed":True}
    assert client.post(f"/demo/reviews/{rid}/decision", json={**decision,"role":"clinician"}).status_code == 403
    assert client.post(f"/demo/reviews/{rid}/decision", json=decision).status_code == 200
    assert client.post(f"/demo/reviews/{rid}/decision", json=decision).status_code == 409
    assert client.get("/demo/reviews").json()[0]["status"] == "demo_accepted"

def test_incomplete_request_cannot_accept(monkeypatch, tmp_path):
    monkeypatch.setenv("MED_GURU_DB", str(tmp_path / "test.db"))
    r = client.post("/demo/reviews", json={"workflow":"pharmacy","payload":{"fictional_data":True}})
    rid = r.json()["id"]
    assert client.post(f"/demo/reviews/{rid}/decision", json={
        "fictional_data":True,"reviewer":"Demo","role":"pharmacist","disposition":"accept",
        "reason":"Checked","confirmed":True}).status_code == 422

def test_dashboard():
    assert "Med-Guru" in client.get("/").text


def test_soap_does_not_infer():
    r = client.post("/clinical/soap-draft", json={"fictional_data":True,
        "source":"S: Fictional headache\nUnclassified sentence\nP: Follow-up documented"})
    assert r.status_code == 200
    d = r.json()
    assert d["sections"]["subjective"] == ["Fictional headache"]
    assert d["sections"]["objective"] == []
    assert d["sections"]["assessment"] == []
    assert d["unclassified"] == ["Unclassified sentence"]

def timed_payload():
    shift = {"start":"2026-12-01T08:00:00+03:00","end":"2026-12-01T16:00:00+03:00"}
    return {"fictional_data":True,"required_qualification":"RN","shift":shift,
        "minimum_rest_hours":8,"candidates":[
            {"staff_id":"A","qualifications":["RN"],"schedule_complete":True,"availability":[shift]},
            {"staff_id":"B","qualifications":["RN"],"schedule_complete":True,"availability":[shift],
             "assigned_shifts":[{"start":"2026-12-01T00:00:00+03:00","end":"2026-12-01T05:00:00+03:00"}]},
            {"staff_id":"C","qualifications":["RN"],"schedule_complete":True,"availability":[shift],
             "assigned_shifts":[{"start":"2026-12-01T12:00:00+03:00","end":"2026-12-01T18:00:00+03:00"}]},
            {"staff_id":"D","qualifications":["RN"],"schedule_complete":False,"availability":[shift]},
            {"staff_id":"E","qualifications":["RN"],"schedule_complete":True,"availability":[shift],
             "assigned_shifts":[{"start":"2026-12-01T18:00:00+03:00","end":"2026-12-01T22:00:00+03:00"}]}
        ]}

def test_timed_staffing():
    r = client.post("/staffing/timed-replacements", json=timed_payload())
    assert r.status_code == 200
    d = r.json()
    assert [x["staff_id"] for x in d["eligible"]] == ["A"]
    assert len(d["excluded"]) == 4

def test_timed_staffing_requires_offsets():
    p = timed_payload()
    p["shift"]["start"] = "2026-12-01T08:00:00"
    assert client.post("/staffing/timed-replacements", json=p).status_code == 422

def test_timed_staffing_ineligible_decision(monkeypatch, tmp_path):
    monkeypatch.setenv("MED_GURU_DB", str(tmp_path / "test.db"))
    r = client.post("/demo/reviews", json={"workflow":"staffing","payload":timed_payload()})
    assert r.status_code == 200
    rid = r.json()["id"]
    decision = {"fictional_data":True,"reviewer":"Demo","role":"duty_manager","disposition":"accept",
        "reason":"Checked","confirmed":True,"selected_staff_id":"B"}
    assert client.post(f"/demo/reviews/{rid}/decision", json=decision).status_code == 422
    assert client.post(f"/demo/reviews/{rid}/decision", json={**decision,"selected_staff_id":"A"}).status_code == 200


def test_access_denied():
    raw=TestClient(app.app)
    assert raw.post("/clinical/soap-draft",json={"fictional_data":True,"source":"Demo"}).status_code==401
    assert raw.post("/clinical/soap-draft",headers={"Authorization":"Bearer pharmacist"},json={"fictional_data":True,"source":"Demo"}).status_code==403

def test_real_auth(monkeypatch):
    import auth
    auth.provision("demo","clinician","Long fictional password!")
    assert auth.login("demo","wrong") is None
    result=auth.login("demo","Long fictional password!")
    assert result["role"]=="clinician"
    auth.revoke(result["token"])

def test_classification_preserves_source(monkeypatch):
    monkeypatch.setenv("ALLOW_CLAUDE","true")
    monkeypatch.setattr(app,"claude_review",lambda source,prompt,schema: '{"labels":[{"id":0,"section":"subjective"},{"id":1,"section":"unclassified"}]}')
    r=client.post("/clinical/classify",json={"draft":"Fictional report\nAmbiguous line","fictional_data":True,"allow_cloud":True})
    assert r.status_code==200
    assert r.json()["provider"]=="claude"
    assert r.json()["soap_draft"]["sections"]["subjective"]==["Fictional report"]
    assert r.json()["soap_draft"]["unclassified"]==["Ambiguous line"]

def test_invalid_classification(monkeypatch):
    monkeypatch.setenv("ALLOW_CLAUDE","true")
    monkeypatch.setattr(app,"claude_review",lambda source,prompt,schema:'{"labels":[{"id":9,"section":"plan"}]}')
    assert client.post("/clinical/classify",json={"draft":"Fictional report","fictional_data":True,"allow_cloud":True}).status_code==503

def test_classification_requires_consent(monkeypatch):
    monkeypatch.setenv("ALLOW_CLAUDE","true")
    monkeypatch.setattr(app,"claude_review",lambda *a: pytest.fail("Claude called without consent"))
    assert client.post("/clinical/classify",json={"draft":"Fictional report","fictional_data":True}).status_code==503

def test_invalid_document():
    r=client.post("/pharmacy/documents",files={"file":("fake.pdf",b"not a PDF","application/pdf")},data={"fictional_data":"true"})
    assert r.status_code==422

def poll_transcription(job_id, headers=None, seconds=10):
    deadline=time.monotonic()+seconds
    while True:
        r=client.raw.get(f"/clinical/transcribe/{job_id}",headers=headers or {"Authorization":"Bearer clinician"})
        if r.status_code!=200 or r.json()["state"] not in ("queued","running") or time.monotonic()>deadline:
            return r
        time.sleep(0.02)

def test_audio_upload_mock(monkeypatch):
    monkeypatch.setattr(app,"transcribe_audio",lambda data,suffix:{"transcript":"Fictional audio","status":"pending_clinician_review"})
    r=client.post("/clinical/transcribe",files={"file":("demo.wav",b"demo","audio/wav")},data={"fictional_data":"true"})
    assert r.status_code==202
    assert r.json()["state"] in ("queued","running")
    r=poll_transcription(r.json()["job_id"])
    assert r.status_code==200 and r.json()["state"]=="done"
    assert r.json()["result"]["transcript"]=="Fictional audio"

def test_audio_transcription_failure_is_reported(monkeypatch):
    def bad(data,suffix):
        raise ValueError("Audio is empty")
    monkeypatch.setattr(app,"transcribe_audio",bad)
    r=client.post("/clinical/transcribe",files={"file":("demo.wav",b"demo","audio/wav")},data={"fictional_data":"true"})
    r=poll_transcription(r.json()["job_id"])
    assert r.json()=={"job_id":r.json()["job_id"],"state":"failed","detail":"Audio is empty"}

def test_transcription_job_is_private(monkeypatch):
    monkeypatch.setattr(app,"transcribe_audio",lambda data,suffix:{"transcript":"Fictional audio"})
    job=client.post("/clinical/transcribe",files={"file":("demo.wav",b"demo","audio/wav")},data={"fictional_data":"true"}).json()["job_id"]
    poll_transcription(job)
    monkeypatch.setattr(app.auth,"session",lambda token:{"username":"Other","role":"clinician"})
    assert client.raw.get(f"/clinical/transcribe/{job}",headers={"Authorization":"Bearer x"}).status_code==404
    assert client.raw.get("/clinical/transcribe/unknown",headers={"Authorization":"Bearer x"}).status_code==404

def test_transcription_rejects_empty_upload():
    r=client.post("/clinical/transcribe",files={"file":("demo.wav",b"","audio/wav")},data={"fictional_data":"true"})
    assert r.status_code==413

def test_multi_shift_optimizer():
    data=timed_payload()
    data={"fictional_data":True,"minimum_rest_hours":8,"max_new_hours_per_staff":8,
          "shifts":[{"shift_id":"S1","required_qualification":"RN","window":data["shift"]},
                    {"shift_id":"S2","required_qualification":"RN","window":data["shift"]}],
          "candidates":data["candidates"]}
    r=client.post("/staffing/optimize",json=data)
    assert r.status_code==200
    assert len(r.json()["assignments"])==1
    assert len(r.json()["uncovered"])==1
    assert r.json()["assignments"][0]["staff_id"]=="A"

def test_evaluation_uses_supplied_observations():
    raw=TestClient(app.app)
    headers={"Authorization":"Bearer evaluator"}
    assert raw.get("/evaluation/summary",headers=headers).json()["observations"]==0
    r=raw.post("/evaluation/observations",headers=headers,json={"fictional_data":True,"case_id":"DEMO",
        "workflow":"clinical","manual_seconds":100,"assisted_seconds":80,
        "unsupported_values":0,"missed_fields":1,"trust_rating":4})
    assert r.status_code==200
    assert raw.get("/evaluation/summary",headers=headers).json()["by_workflow"]["clinical"]["median_paired_reduction_percent"]==20

def test_register_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_SELF_REGISTRATION", raising=False)
    client = TestClient(app.app)
    assert client.get("/auth/config").json() == {"self_registration": False}
    r = client.post("/auth/register", json={"username":"new.user","role":"clinician","password":"long-enough-pass"})
    assert r.status_code == 403

def test_register_creates_account_and_never_overwrites(monkeypatch):
    monkeypatch.setenv("ALLOW_SELF_REGISTRATION", "true")
    app.LOGIN_ATTEMPTS.clear()
    client = TestClient(app.app)
    body = {"username":"new.user","role":"pharmacist","password":"long-enough-pass"}
    r = client.post("/auth/register", json=body)
    assert r.status_code == 200 and r.json()["role"] == "pharmacist" and r.json()["token"]
    r = client.post("/auth/register", json={**body, "role":"duty_manager", "password":"another-long-pass"})
    assert r.status_code == 409
    assert app.auth.login("new.user", "long-enough-pass")["role"] == "pharmacist"
    assert client.post("/auth/register", json={**body, "username":"short", "password":"tooshort"}).status_code == 422
    assert client.post("/auth/register", json={**body, "username":"bad name!"}).status_code == 422
    assert client.post("/auth/register", json={**body, "username":"x", "role":"admin"}).status_code == 422

class _FakeBlock:
    def __init__(self, text): self.type = "text"; self.text = text

class _FakeUsage:
    input_tokens = 1000; output_tokens = 500

class _FakeResponse:
    def __init__(self, text, stop_reason="end_turn", model="claude-opus-5-5"):
        self.content = [_FakeBlock(text)]; self.stop_reason = stop_reason; self.model = model; self.usage = _FakeUsage()

def _fake_anthropic(monkeypatch, response, sent):
    class FakeClient:
        def __init__(self, **kw): sent["client"] = kw
        def __enter__(self): return self
        def __exit__(self, *a): return False
        class beta:
            class messages:
                @staticmethod
                def create(**kw): sent["request"] = kw; return response
    monkeypatch.setattr(app, "Anthropic", FakeClient)

def test_claude_call_request_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    sent = {}
    _fake_anthropic(monkeypatch, _FakeResponse('{"suggestions":[]}'), sent)
    text, meta = app.claude_call("note")
    req = sent["request"]
    assert req["model"] == "claude-opus-5-5"
    assert "temperature" not in req and "thinking" not in req
    assert req["output_config"]["format"]["schema"] == app.REVIEW_SCHEMA
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert text == '{"suggestions":[]}'
    assert meta["cost_usd"] == round((1000*4 + 500*20)/1e6, 6)

def test_claude_call_refusal_and_missing_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    _fake_anthropic(monkeypatch, _FakeResponse("", stop_reason="refusal"), {})
    with pytest.raises(ValueError):
        app.claude_call("note")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(ValueError):
        app.claude_call("note")


def test_create_account_entry_is_visible():
    response=TestClient(app.app).get("/")
    assert response.status_code==200
    assert 'id="registerToggle"' in response.text
    assert 'id="registerToggle" hidden' not in response.text
    assert 'id="showRegister"' in response.text
    assert 'id="regFiction" required' in response.text
    assert 'ALLOW_SELF_REGISTRATION=true' in response.text
