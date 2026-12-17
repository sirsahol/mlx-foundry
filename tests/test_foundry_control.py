import json
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from mlx_foundry import cli

ENDPOINT = "https://foundry.example/api/foundry/control/projects/ai/pilot/operations"
LAUNCH = {
    "operation_id": "mlx-job-1",
    "lease_id": "mlx-lease-1",
    "profile_id": "mlx-batch",
    "placement_index": 0,
    "run_seconds": 300,
    "cleanup_seconds": 60,
}
STATUS = {
    "operation_id": LAUNCH["operation_id"],
    "lease_id": LAUNCH["lease_id"],
    "profile_id": LAUNCH["profile_id"],
    "phase": "provisioned",
    "generation": 1,
    "expires_at": "2026-11-30T19:15:00Z",
}


def test_cli_exposes_foundry_for_existing_mlx_workflows():
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["foundry", "--help"])

    assert result.exit_code == 0
    assert "submit" in result.stdout and "status" in result.stdout


def make_client(open_request):
    module = pytest.importorskip("mlx_foundry.foundry_control")
    return module.FoundryClient(
        "https://foundry.example/",
        "ai",
        "pilot",
        credential=lambda: "mock-token",
        open_request=open_request,
    )


def response(data, status):
    body = BytesIO(json.dumps(data).encode())
    body.status = status
    body.headers = {"Content-Type": "application/json"}
    return body


def test_launch_is_saved_before_post_and_recovers_uncertain_commit(tmp_path):
    journal = tmp_path / "job.json"
    calls = []

    def send(request, *, timeout):
        calls.append(request)
        assert timeout > 0
        saved = json.loads(journal.read_text())
        assert saved["launch"] == LAUNCH
        assert saved["endpoint"] == ENDPOINT
        assert "mock-token" not in journal.read_text()
        assert request.get_header("Authorization") == "Bearer mock-token"
        if request.get_method() == "POST":
            assert request.full_url == ENDPOINT
            assert json.loads(request.data) == LAUNCH
            raise URLError("sensitive transport text")
        assert request.full_url == f"{ENDPOINT}/mlx-job-1"
        return response(STATUS, 200)

    client = make_client(send)
    assert client.submit(journal, LAUNCH) == STATUS
    assert client.submit(journal, LAUNCH) == STATUS
    assert [call.get_method() for call in calls] == ["POST", "GET", "GET"]


def test_existing_journal_replays_only_original_after_missing_status(tmp_path):
    journal = tmp_path / "job.json"
    bodies = []

    def send(request, *, timeout):
        if request.get_method() == "GET":
            raise HTTPError(request.full_url, 404, "sensitive response", {}, BytesIO())
        bodies.append(json.loads(request.data))
        return response(STATUS, 202)

    client = make_client(send)
    assert client.submit(journal, LAUNCH) == STATUS
    with pytest.raises(ValueError, match="original"):
        client.submit(journal, {**LAUNCH, "run_seconds": 999})
    assert client.submit(journal, LAUNCH) == STATUS
    assert bodies == [LAUNCH, LAUNCH]


def test_scope_and_status_identity_fail_closed(tmp_path):
    journal = tmp_path / "job.json"

    def send(request, *, timeout):
        return response({**STATUS, "profile_id": "unrelated"}, 202 if request.data else 200)

    client = make_client(send)
    module = pytest.importorskip("mlx_foundry.foundry_control")
    with pytest.raises(module.FoundryError, match="identity"):
        client.submit(journal, LAUNCH)
    with pytest.raises(ValueError, match="HTTPS origin"):
        module.FoundryClient("https://user:token@" + "foundry.example/route", "ai", "pilot", lambda: "t")

    other = module.FoundryClient("https://other.example", "ai", "pilot", lambda: "t")
    with pytest.raises(ValueError, match="scope"):
        other.status(journal)


def test_redirects_do_not_relay_credentials():
    module = pytest.importorskip("mlx_foundry.foundry_control")
    handler = module._NoRedirect()
    assert handler.redirect_request(None, None, 302, "", {}, "https://elsewhere.example") is None
