"""Offline unit tests for Stage 4 Prefect orchestration flow and Discord notifications."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from flows.alphaflow_pipeline import alphaflow_ml_flow
from flows.notifications import send_discord_notification


def test_discord_notification_skips_when_unset() -> None:
    delivered = send_discord_notification(
        title="Test",
        message="Should skip gracefully",
        status="info",
        webhook_url="",
    )
    assert delivered is False


def test_discord_notification_posts_embed_when_configured() -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with patch("flows.notifications.requests.post", return_value=mock_resp) as mock_post:
        delivered = send_discord_notification(
            title="Pipeline OK",
            message="All tasks passed",
            status="success",
            webhook_url="https://discord.example/api/webhooks/123/abc",
        )
    assert delivered is True
    assert mock_post.called
    payload = mock_post.call_args.kwargs["json"]
    assert payload["embeds"][0]["title"] == "Pipeline OK"


def test_prefect_flow_runs_end_to_end_in_sample_mode(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    results_csv = tmp_path / "results.csv"

    result = alphaflow_ml_flow(
        mode="sample",
        offline=True,
        models_dir=str(models_dir),
        results_csv=str(results_csv),
        save_plots=False,
        write_markdown=False,
        notify=False,
    )

    assert result["status"] == "success"
    assert result["validation"]["unique_symbols"] >= 8
    assert result["evaluation"]["all_gates_passed"] is True
    assert len(result["promoted_versions"]) == 8
    assert results_csv.exists()
