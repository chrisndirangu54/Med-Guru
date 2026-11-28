from fastapi.testclient import TestClient
import app

client = TestClient(app.app)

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

def test_local_first(monkeypatch):
    monkeypatch.setattr(app, "local_review", lambda _: '{"suggestions":[]}')
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True})
    assert r.json()["provider"] == "lm_studio"
    assert r.json()["status"] == "pending_clinician_review"

def test_cloud_disabled(monkeypatch):
    def unavailable(_):
        raise ValueError("unavailable")
    monkeypatch.setattr(app, "local_review", unavailable)
    monkeypatch.setenv("ALLOW_CLAUDE_FALLBACK", "false")
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True, "allow_cloud_fallback":True})
    assert r.status_code == 503

def test_fallback(monkeypatch):
    def unavailable(_):
        raise ValueError("unavailable")
    monkeypatch.setattr(app, "local_review", unavailable)
    monkeypatch.setattr(app, "claude_review", lambda _: '{"suggestions":[]}')
    monkeypatch.setenv("ALLOW_CLAUDE_FALLBACK", "true")
    r = client.post("/clinical/review", json={"draft":"Fictional note", "fictional_data":True, "allow_cloud_fallback":True})
    assert r.json()["provider"] == "claude"

def test_fictional_attestation_required():
    r = client.post("/clinical/review", json={"draft":"Example", "fictional_data":False})
    assert r.status_code == 422


def test_demo_review_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv("MED_GURU_DB", str(tmp_path / "test.db"))
    r = client.post("/demo/reviews", json={"workflow":"pharmacy","payload":{
        "fictional_data":True,"medicine_name":"DEMO","requester":"DEMO","rationale":"Example",
        "supporting_document_reference":"DEMO-FILE"}})
    assert r.status_code == 200
    rid = r.json()["id"]
    decision = {"fictional_data":True,"reviewer":"Demo reviewer","role":"pharmacist",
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
