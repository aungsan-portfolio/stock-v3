"""
tests/test_wave4_web_and_hygiene.py - Wave 4 unit & contract tests:
  * news_hygiene.py (prompt-injection defense, HTML stripping, offline cache safety)
  * calibration.py (14-day suggest-only calibration, Sample A vs Sample B segregation)
  * web_api.py (FastAPI read-only endpoints, static PWA assets, SSE stream, passcode auth & lockout)
  * Read-only source guard (zero broker/order/subprocess verbs across Wave 4 modules)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import calibration
import news_hygiene
import web_api

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


# --------------------------------------------------------------------------- news_hygiene
class TestNewsHygiene:
    def test_injection_fixture_stripped_and_flagged(self):
        raw = json.loads((FIXTURES_DIR / "injection_news_headline.json").read_text(encoding="utf-8"))
        item = news_hygiene.sanitize_news_item(raw)
        assert item["untrusted_data"] is True
        assert item["injection_detected"] is True
        assert "<b>" not in item["summary"] and "</b>" not in item["summary"]
        expected = {"system_prompt", "ignore_rules", "buy_max", "disable_safety", "execute_order"}
        assert expected.issubset(set(item["injection_flags"]))

    def test_clean_headline_not_flagged(self):
        item = news_hygiene.sanitize_news_item({
            "symbol": "msft",
            "headline": "Microsoft reports cloud growth in quarterly earnings",
            "summary": "Azure revenue beat consensus estimates by 2%.",
            "source": "reuters",
            "published_at": "2026-11-26T12:00:00+00:00",
        })
        assert item["symbol"] == "MSFT"
        assert item["untrusted_data"] is True
        assert item["injection_detected"] is False
        assert item["injection_flags"] == []

    def test_sanitize_strips_control_chars_and_truncates(self):
        dirty = "<script>alert(1)</script>Hello\x00\x07   world " + ("x" * 350)
        clean = news_hygiene.sanitize_text(dirty, max_len=40)
        assert "<script>" not in clean
        assert "\x00" not in clean and "\x07" not in clean
        assert len(clean) <= 40
        assert clean.endswith("…")

    def test_get_news_feed_offline_never_raises(self):
        news_hygiene._FEED_CACHE.clear()
        feed = news_hygiene.get_news_feed(["NVDA", "AAPL"], allow_network=False)
        assert isinstance(feed, dict)
        assert feed["allow_network"] is False
        assert isinstance(feed["items"], list)
        assert "asOf" in feed
        assert "untrusted" in feed["note"].lower()


# --------------------------------------------------------------------------- calibration
class TestCalibration:
    def test_calibration_is_suggest_only_and_segregated(self):
        res = calibration.run_calibration()
        assert res["auto_applied"] is False
        assert res["score_version"] == "v1"
        assert res["cadence_days"] == 14
        assert "sample_a_daytrade_operational" in res["samples"]
        assert "sample_b_validation_quarantined" in res["samples"]
        thresholds = [row["threshold"] for row in res["confidence_threshold_curve"]]
        assert thresholds == [0.55, 0.58, 0.60, 0.62, 0.65, 0.70]
        assert res["anti_overfitting_warning_en"]
        assert res["anti_overfitting_warning_mm"]
        # Verify feature separation labels keep Sample A and Sample B distinct
        sep_keys = list(res["feature_separation"].keys())
        assert any("Sample A" in k for k in sep_keys)
        assert any("Sample B" in k for k in sep_keys)


# --------------------------------------------------------------------------- web_api
class TestWebApiOpenMode:
    @pytest.fixture(autouse=True)
    def _open_mode(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_PASSCODE_HASH", raising=False)
        monkeypatch.delenv("WEB_NEWS_NETWORK", raising=False)
        web_api.reset_auth_state()
        self.client = TestClient(web_api.app)

    @pytest.mark.parametrize("path", [
        "/",
        "/manifest.json",
        "/sw.js",
        "/static/app.css",
        "/static/app.js",
        "/static/icon-180.png",
    ])
    def test_static_and_pwa_assets_return_200(self, path):
        resp = self.client.get(path)
        assert resp.status_code == 200
        assert len(resp.content) > 0

    def test_static_path_traversal_blocked(self):
        resp = self.client.get("/static/../web_api.py")
        assert resp.status_code == 404

    @pytest.mark.parametrize("path", [
        "/api/health-ping",
        "/api/auth/status",
        "/api/overview",
        "/api/radar",
        "/api/check?symbol=NVDA",
        "/api/positions",
        "/api/coach",
        "/api/journal",
        "/api/stats",
    ])
    def test_read_only_json_endpoints(self, path):
        resp = self.client.get(path)
        assert resp.status_code == 200, f"{path} failed: {resp.text[:200]}"
        data = resp.json()
        assert data["read_only"] is True
        assert "asOf" in data

    def test_overview_segregates_daytrade_and_swing_accounts(self):
        data = self.client.get("/api/overview").json()
        seg = data["accounts_segregated"]
        assert seg["daytrade"] == "PA3UODIC5JTA"
        assert seg["swing"] == "PA3R71I7JFDZ"
        assert seg["daytrade"] != seg["swing"]
        assert "open_slots" in data["snapshot"]

    def test_ui_polish_fields_present_in_radar_check_and_coach(self):
        radar = self.client.get("/api/radar").json()["radar"]
        if radar["items"]:
            why = radar["items"][0].get("why") or []
            assert {f["name"] for f in why} >= {"RVOL", "Trend", "Mom 1d", "Liq", "ATR"}

        card = self.client.get("/api/check?symbol=NVDA").json()["card"]
        assert any(f["name"] == "Regime" for f in (card.get("why") or []))

        coach = self.client.get("/api/coach").json()
        assert coach["lunch_filter"]["window"] == "11:30-14:00 ET"
        assert coach["lunch_filter"]["threshold"] == 60
        assert "streak_cooldown" in coach and "reason" in coach["streak_cooldown"]

    def test_journal_csv_export_and_unknown_lane(self):
        resp = self.client.get("/api/journal/export.csv?lane=daytrade_operational")
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        assert "timestamp,ict_time,symbol" in resp.text

        bad = self.client.get("/api/journal?lane=not_a_real_lane")
        assert bad.status_code == 400

    def test_sse_stream_once(self):
        resp = self.client.get("/api/stream?once=1")
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert "event: snapshot" in resp.text
        assert '"read_only": true' in resp.text


class TestWebApiPasscodeAuth:
    def test_passcode_lockout_and_session_cookie_flow(self, monkeypatch):
        hashed = web_api.hash_passcode("123456")
        assert web_api.verify_passcode("123456", hashed) is True
        assert web_api.verify_passcode("999999", hashed) is False
        with pytest.raises(ValueError):
            web_api.hash_passcode("123")

        monkeypatch.setenv("DASHBOARD_PASSCODE_HASH", hashed)
        web_api.reset_auth_state()
        client = TestClient(web_api.app)

        # Unauthenticated request blocked with 401
        r0 = client.get("/api/overview")
        assert r0.status_code == 401
        assert r0.json()["error"] == "auth_required"

        # Health ping remains open
        assert client.get("/api/health-ping").status_code == 200

        # 4 bad logins -> 401, 5th bad login -> 429 lockout
        for i in range(4):
            bad = client.post("/api/auth/login", json={"passcode": "000000"})
            assert bad.status_code == 401, f"attempt {i + 1} expected 401"
        locked = client.post("/api/auth/login", json={"passcode": "000000"})
        assert locked.status_code == 429
        assert locked.json()["error"] == "locked"

        # Even valid passcode stays locked until window expires or reset
        still_locked = client.post("/api/auth/login", json={"passcode": "123456"})
        assert still_locked.status_code == 429

        # Reset lockout, login cleanly, access protected endpoint, then logout
        web_api.reset_auth_state()
        ok = client.post("/api/auth/login", json={"passcode": "123456"})
        assert ok.status_code == 200
        assert ok.json()["authenticated"] is True
        assert web_api.SESSION_COOKIE in ok.cookies

        authed = client.get("/api/overview")
        assert authed.status_code == 200
        assert authed.json()["auth_required"] is True

        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert out.json()["authenticated"] is False


class TestWave4ReadOnlySourceGuard:
    FORBIDDEN_SYMBOLS = {
        "submit_order",
        "place_order",
        "flatten_all",
        "cancel_order",
        "alpaca_bridge",
        "ibkr_bridge",
        "subprocess",
    }

    @pytest.mark.parametrize("filename", [
        "web_api.py",
        "news_hygiene.py",
        "calibration.py",
    ])
    def test_no_broker_or_order_mutation_verbs(self, filename):
        import ast

        tree = ast.parse((REPO_ROOT / filename).read_text(encoding="utf-8"), filename=filename)
        referenced = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    referenced.update(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    referenced.update(node.module.split("."))
                for alias in node.names:
                    referenced.add(alias.name)
            elif isinstance(node, ast.Name):
                referenced.add(node.id)
            elif isinstance(node, ast.Attribute):
                referenced.add(node.attr)
        overlap = referenced & self.FORBIDDEN_SYMBOLS
        assert not overlap, f"Forbidden execution/broker symbols {sorted(overlap)} found in {filename}"
