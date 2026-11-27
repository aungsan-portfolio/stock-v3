"""Wave 3 tests: read-only Telegram copilot (pinned dashboard, priority alerts, commands, secret masking)."""
from pathlib import Path

import pytest

import copilot_state as cs
import telegram_copilot as tc

TOKEN = "123456789:AAFakeTokenValueForTestsOnly_1234567890"
CHAT = "424242"


class FakeHttp:
    def __init__(self, fail_edit=False):
        self.calls = []
        self.fail_edit = fail_edit
        self.next_id = 100

    def __call__(self, method, payload):
        self.calls.append((method, payload))
        if method == "editMessageText" and self.fail_edit:
            return {"ok": False, "description": "Bad Request: message to edit not found"}
        if method == "sendMessage":
            self.next_id += 1
            return {"ok": True, "result": {"message_id": self.next_id}}
        return {"ok": True, "result": True}

    @property
    def methods(self):
        return [m for m, _ in self.calls]


@pytest.fixture
def bot(tmp_path):
    http = FakeHttp()
    cfg = tc.TelegramConfig(token=TOKEN, chat_id=CHAT, enabled=True)
    b = tc.TelegramCopilot(cfg, state_path=tmp_path / "tg_state.json", http_call=http, base_dir=cs.BASE_DIR)
    b.http = http
    return b


def _upd(text, chat=CHAT):
    return {"update_id": 1, "message": {"chat": {"id": int(chat)}, "text": text}}


# ------------------------------------------------------------------ auth & secrets
def test_unauthorized_chat_is_ignored_with_zero_calls(bot):
    assert bot.handle_update(_upd("/health", chat="999")) is None
    assert bot.handle_update({"message": {"text": "/health"}}) is None   # no chat at all
    assert bot.http.calls == []


def test_is_authorized_chat_strict():
    assert tc.is_authorized_chat(424242, "424242") and tc.is_authorized_chat("424242", 424242)
    assert not tc.is_authorized_chat(424243, "424242")
    assert not tc.is_authorized_chat(None, "424242") and not tc.is_authorized_chat(424242, "")


def test_mask_secrets_redacts_all_patterns():
    raw = f"tok {TOKEN} hdr Bearer abcdef1234567890 key PKABCDEFGHIJKLMNOP1 AKZZZZZZZZZZZZZZZZ api_key=supersecretvalue"
    out = tc.mask_secrets(raw, extra=["custom-secret-value"])
    for leaked in (TOKEN, "abcdef1234567890", "PKABCDEFGHIJKLMNOP1", "AKZZZZZZZZZZZZZZZZ", "supersecretvalue"):
        assert leaked not in out
    assert "custom-secret-value" not in tc.mask_secrets("x custom-secret-value", extra=["custom-secret-value"])


def test_config_from_env(monkeypatch, tmp_path):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_BOT_ENABLED"):
        monkeypatch.delenv(k, raising=False)
    off = tc.TelegramConfig.from_env(base=tmp_path)
    assert off.enabled is False and off.live is False
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setenv("TELEGRAM_BOT_ENABLED", "true")
    assert tc.TelegramConfig.from_env(base=tmp_path).live is True


def test_http_errors_never_leak_token(tmp_path):
    def boom(method, payload):
        raise RuntimeError(f"connect failed https://api.telegram.org/bot{TOKEN}/sendMessage")

    b = tc.TelegramCopilot(tc.TelegramConfig(TOKEN, CHAT, True), state_path=tmp_path / "s.json", http_call=boom)
    res = b.update_pinned_dashboard({"asOf": "x"})
    assert res["action"] == "error" and TOKEN not in str(res)


# ------------------------------------------------------------------ pinned dashboard
def test_pinned_dashboard_send_pin_then_edit(bot):
    snap = {"preflight": {}, "accounts": {}, "event_guard": {}, "radar": {}, "latency": {}, "contracts": {}}
    assert bot.update_pinned_dashboard(snap)["action"] == "sent_and_pinned"
    assert bot.http.methods == ["sendMessage", "pinChatMessage"]
    assert bot.state["pinned_message_id"] == 101
    bot.http.calls.clear()
    assert bot.update_pinned_dashboard(snap)["action"] == "edited"
    assert bot.http.methods == ["editMessageText"] and bot.http.calls[0][1]["message_id"] == 101


def test_pinned_dashboard_falls_back_when_edit_fails(tmp_path):
    http = FakeHttp(fail_edit=True)
    b = tc.TelegramCopilot(tc.TelegramConfig(TOKEN, CHAT, True), state_path=tmp_path / "s.json", http_call=http)
    b.state["pinned_message_id"] = 55
    res = b.update_pinned_dashboard({})
    assert res["action"] == "sent_and_pinned"
    assert http.methods == ["editMessageText", "sendMessage", "pinChatMessage"]
    assert b.state["pinned_message_id"] == 101


def test_dashboard_text_is_compact_and_segregated():
    snap = cs.collect_snapshot(cs.BASE_DIR)
    text = tc.format_pinned_dashboard(snap)
    assert len(text.splitlines()) <= 26
    assert cs.DAYTRADE_ACCOUNT in text and cs.SWING_ACCOUNT in text and "READ-ONLY" in text


# ------------------------------------------------------------------ priority alerts
def test_routine_alerts_capped_and_bundled(bot):
    t = [1000.0]
    bot._clock = lambda: t[0]
    results = [bot.dispatch_alert("EVENT_BLACKOUT", "warning", f"n{i}") for i in range(13)]
    assert [r["sent"] for r in results[:12]] == [True] * 12
    assert results[12] == {"sent": False, "critical": False, "bundled": True, "pending_bundle": 1}
    bot.http.calls.clear()
    assert bot.flush_routine_bundle() == {"sent": True, "count": 1}
    assert "+1 more updates" in bot.http.calls[0][1]["text"]
    t[0] += 3601     # rolling window expires
    assert bot.dispatch_alert("EVENT_BLACKOUT", "warning", "later")["sent"] is True


@pytest.mark.parametrize("event", ["EMERGENCY_FLATTEN", "DAILY_LOSS_KILLSWITCH", "DESYNC"])
def test_critical_alert_bypasses_throttle_and_is_loud(bot, event):
    bot._clock = lambda: 1000.0
    for i in range(12):
        bot.dispatch_alert("EVENT_BLACKOUT", "warning", f"n{i}")
    assert bot.dispatch_alert("EVENT_BLACKOUT", "warning", "over")["bundled"] is True
    bot.http.calls.clear()
    res = bot.dispatch_alert(event, "critical", "boom")
    assert res == {"sent": True, "critical": True, "bundled": False}
    assert bot.http.calls[0][1]["disable_notification"] is False


def test_derive_alerts_fires_once_on_transition():
    snap = {"preflight": {"decision": "NO_GO", "hold_reason": "x", "daily_budget": {"calendar_day_pnl": -310.0, "governing_limit": 300.0}},
            "accounts": {"daytrade": {"suspended": False, "latch": "ARMED"}}, "event_guard": {"block_entries": True, "tag": "FOMC"}}
    alerts, flags = tc.derive_alerts({}, snap)
    events = [a["event"] for a in alerts]
    assert events.count("DAILY_LOSS_KILLSWITCH") == 1 and "DESYNC" in events and "EVENT_BLACKOUT" in events
    again, _ = tc.derive_alerts(flags, snap)
    assert again == []     # no repeat spam while the condition persists


# ------------------------------------------------------------------ commands (read-only)
@pytest.mark.parametrize("cmd,needle", [
    ("/help", "Read-only copilot"), ("/plan", "PLAN"), ("/radar", "RADAR"),
    ("/health", "HEALTH"), ("/report", "DAILY RECAP"), ("/check NVDA", "CHECK NVDA"),
    ("/check $nvda", "CHECK NVDA"), ("/check !!!", "Invalid ticker"), ("/nope", "Unknown command"),
])
def test_commands_return_read_only_text(bot, cmd, needle):
    out = bot.handle_update(_upd(cmd))
    assert out and needle in out
    assert bot.http.calls == []            # answering a command does not itself touch any order API


def test_no_broker_order_verbs_in_source():
    for name in ("telegram_copilot.py", "copilot_state.py"):
        src = Path(name).read_text(encoding="utf-8")
        for banned in ("submit_order", "place_order", "flatten_all", "cancel_order", "alpaca_bridge", "ibkr_bridge", "subprocess"):
            assert banned not in src, (name, banned)
