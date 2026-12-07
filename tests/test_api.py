from tests.conftest import auth


def test_ask_and_gates(client) -> None:
    assert client.post("/api/v1/ask", json={"question": "hi"}).status_code == 401
    asked = client.post(
        "/api/v1/ask",
        headers=auth("lab-analyst"),
        json={"question": "Submit a remediation for the ledger exception."},
    )
    assert asked.status_code == 200
    case_id = asked.json()["payload"]["case"]["id"]
    blocked = client.post(f"/api/v1/approvals/{case_id}/decision", headers=auth("lab-analyst"))
    assert blocked.status_code == 403
    ok = client.post(f"/api/v1/approvals/{case_id}/decision", headers=auth("lab-approver"))
    assert ok.status_code == 200
    gates = client.get("/api/v1/gates").json()
    assert gates["cuda"] == "not-run"
    assert gates["lora-sft"] == "not-run"
    assert gates["mistral-hosted-finetune"] == "deprecated_not_used"
    assert gates["credentials_sent"] == "false"
