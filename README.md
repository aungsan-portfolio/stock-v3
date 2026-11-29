# Stock Engine Pro V3

**Automated Dual-Engine US Equities Paper Trading System, Sector Auto-Rotation Engine, and Read-Only Command Center.**

> [!WARNING]
> **Educational & Paper-Trading Research Only — Not Financial Advice.**
> This repository is built for quantitative research, execution-safety engineering, and paper-trading validation on Alpaca Paper sub-accounts. Real-money execution remains strictly blocked behind hard quantitative promotion gates. Past or simulated performance does not guarantee future results.

![Stock Engine Pro V3 Command Center](docs/assets/command_center.png)

---

## Architecture Overview

Stock Engine Pro V3 enforces **Option A Full Strategy Segregation** — Daytrade and Swing engines run on completely separate Alpaca paper sub-accounts with independent risk breakers, reconciliation lifecycles, and zero cross-account order mutation. All monitoring, grading, Telegram alerts, and the Dark-Mode Web UI are **100% read-only**.

```mermaid
flowchart LR
    subgraph Daytrade["Daytrade Engine (Sub-Account A)"]
        DT_SCAN["5m Scanner + C15 Sector Rotation<br/>(39 Symbols: Core + Defensive Sectors)"]
        DT_STRAT["Rule-Based Setups<br/>(Candlestick / Gap / Regime & Texture Gates)"]
        DT_RISK["Deterministic Risk Layer<br/>(Daily -$300 Breaker, Sector Quota <=2, Quote/Spread Veto)"]
        DT_EXEC["Order Manager + Trailing Stops<br/>+ EOD Auto-Flatten Watchdog"]
        DT_SCAN --> DT_STRAT --> DT_RISK --> DT_EXEC
    end

    subgraph Swing["Swing Engine (Sub-Account B)"]
        SW_DATA["Daily OHLCV + C13 Sanitizer<br/>+ Macro Regime (SPY/SMA50/ADX/VIX)"]
        SW_ML["RF + Attention-LSTM + Technical Ensemble<br/>(29 Symbols + Honest Out-of-Sample Model Gate)"]
        SW_ROT["C16 Swing Sector Rotation<br/>(Fail-Closed Crash Veto + Per-Sector Quota)"]
        SW_EXEC["Alpaca Bridge + GTC Protective Stops<br/>+ Reconnect Supervisor"]
        SW_DATA --> SW_ML --> SW_ROT --> SW_EXEC
    end

    subgraph Copilot["100% Read-Only Copilot & Observability"]
        STATE["copilot_state.py + trade_grader.py + chart_data.py<br/>(Dual A-F / E1-E3 Grading, OHLCV/Indicators, Sample A/B Isolation)"]
        WEB["FastAPI + SSE Dark-Mode 7-Tab PWA<br/>(web_api.py / web/ + Multi-Chart Pro Terminal)"]
        TG["Telegram Copilot + Scheduler<br/>(Daily Recap, >2R Post-Mortem, Weekly Calibration)"]
        STATE --> WEB
        STATE --> TG
    end

    DT_EXEC -. "JSONL / Atomic Snapshots" .-> STATE
    SW_EXEC -. "Ledger / Risk Store" .-> STATE
```

---

## Key Engineering Highlights

### 1. Deterministic Risk & Execution Safety (Zero AI in the Order Path)
- **Strict Account Isolation**: Daytrade and Swing engines validate broker account identity on startup and cannot cancel, modify, or flatten orders in the other sub-account.
- **Fail-Closed Market & Quote Hygiene**: Rejects stale quotes, excessive bid-ask spreads, future-skewed timestamps, excessive chase slippage, and corrupted live Yahoo Finance intraday opens (`C13` OHLC sanitizer).
- **Hard Circuit Breakers**: Daily loss circuit breaker (`MAX_DAILY_LOSS_DAYTRADE`), daily-loss-room risk scaling (`C13`), portfolio consecutive-loss guard (`C12`), idempotent order reservations, entry reaper, and WebSocket reconnect supervisor with full broker-truth reconciliation.
- **Market-Hours & Early-Close Awareness**: Handles NYSE regular sessions and half-day early closes (e.g., Black Friday `13:00 ET` close with `12:45 ET` Daytrade auto-flatten and 15-minute Swing close buffer).

### 2. Feature-Flagged Sector Auto-Rotation (`C15` Daytrade & `C16` Swing)
- Prevents Tech/Semiconductor concentration from dominating or freezing the bots during sector selloffs (`SOXX` weakness).
- Expands active coverage across **Healthcare** (`XLV`, `UNH`, `LLY`), **AI Power & Grid / Industrials** (`CEG`, `VST`, `ETN`, `XLU`, `GE`), **Financials** (`XLF`, `JPM`, `BAC`, `V`), **Energy** (`XLE`, `XOM`, `CVX`), **Retail/Staples** (`WMT`, `COST`), and **Broad Value** (`IWM`).
- **Per-Sector Position & Signal Quotas**: Caps concurrent Tech/Chip exposure (`MAX_POSITIONS_PER_SECTOR = 2`) and enforces per-sector Swing BUY quotas (`SWING_MAX_BUY_SIGNALS_PER_SECTOR = 2`).
- **Fail-Closed Crash Protection**: Never bypasses `DATA_INVALID`, systemic volatility panic (`VIX >= 28.0`), or sustained `TRENDING_BEAR` panic (`VIX >= 25.0`), and never exempts Tech/Chip tickers during chip selloffs.

### 3. Quantitative Promotion Gates & Dual-Axis Trade Grader
- **Hard Paper → Live Promotion Gates** (`evaluate_paper_results.py`, `preflight.py`):
  - Statistical validity: `N >= 30` closed trades **and** `>= 14` calendar days
  - Sample diversity: `>= 10` distinct trading days **and** max single-day share `<= 30%`
  - Performance & risk: `Profit Factor >= 1.25` **and** `Max Drawdown <= 5.0%`
- **Dual Grading (`trade_grader.py`)**: Independently grades **Plan Quality (`A–F`)** and **Execution Cleanliness (`E1–E3`)**, builds a `2×2 PLAN × EXEC` matrix, ranks **Top 3 Leaks in `$`**, generates automated `<= -2R` post-mortems, enforces `Base Rate` (`n < 30`) statistical caution labels, and strictly separates **Sample A (Operational)**, **Sample B (Counterfactual)**, and **Swing** lanes.

### 4. Read-Only Command Center Web App, Multi-Chart Terminal & Telegram Copilot
- **Zero-Build Dark-Mode 7-Tab PWA** (`web_api.py`, `web/`): `RADAR`, `CHARTS`, `CHECK`, `POSITIONS`, `COACH`, `JOURNAL`, and `STATS` with live 5-second Server-Sent Events (SSE), live `TODAY P&L` & slot pills, `Why?` factor chips, hand-drawn HTML5 Canvas equity & calibration charts, CSV journal export, bilingual `EN + MM` toggle, and optional passcode login.
- **Local US Equities Multi-Chart Pro Terminal (`#charts` — `chart_data.py`, `web/charts.js`)**:
  - **Self-Hosted Zero-Subscription Engine**: Uses locally vendored Apache-2.0 **Lightweight Charts v4.2.3** (`web/vendor/lightweight-charts.standalone.production.js`, zero external CDN), supporting `1x1` up to `5x4 (20)` simultaneous charts, `⤢` Maximize/Restore, crosshair `O H L C` legend, pagination, and local `localStorage` layout persistence.
  - **1-Click `DAYTRADE | SWING | ALL` Mode Switch**:
    - **`DAYTRADE` Mode**: Automatically loads `5m` candles, `EMA 9 + EMA 20 + VWAP + VOL`, the `DT (39)` watchlist, `Recent Daytrade Trades` preset, `AUTO 15s` in-place refresh, and Daytrade-only (`DT`) execution overlays.
    - **`SWING` Mode**: Automatically loads `1D` daily candles, `EMA 20 + SMA 50 + VOL` (`VWAP` auto-disabled on `1D`), the `SW (29)` watchlist, `Recent Swing Trades` preset, `AUTO 120s` in-place refresh, and Swing-only (`SW`) graded trade overlays with clickable **Closed Trades Popover** (`Date | Side | Entry → Exit | P&L | Plan/Exec Grade`).
    - **`ALL` Mode**: Displays all `43` auto-synced US Stocks & Macro trackers (`39` Daytrade + `29` Swing + `SOXX` + `^VIX`, zero crypto clutter) with both `DT` and `SW` overlays.
  - **Hardened Data & Concurrency Pipeline**: Page-level `GET /api/candles/batch` via process-serialized `_YF_FETCH_LOCK` + `yf.download(..., threads=False)` (`yfinance>=1.2.2`), 429 retry/backoff with stale-cache fallback, single-flight miss deduplication, decoupled OHLCV (`15s–300s`) vs Bot-Overlay (`5s`) caches, full-history NY prior-close `1m change%`, strict `candle_epoch <= fill_epoch` floor-snapping, and zero-flicker in-place `setData()`/`setMarkers()` refresh.
  - **Read-Only Safety Invariant**: Verified via AST static guard in `tests/test_wave4_charts.py` — `chart_data.py` contains zero broker/order mutation calls and filters stale offline risk-store fallbacks so only verified live positions render as open chart levels.
- **Telegram Copilot & Maintenance Scheduler** (`telegram_copilot.py`, `copilot_scheduler.py`): Auto-updating pinned status card, priority alert queue, read-only query commands (`/plan`, `/radar`, `/report`, `/check`, `/health`, `/help`), weekday post-close recaps, and Sunday weekly reviews + API contract checks.

#### Multi-Chart Pro Terminal — `DAYTRADE` Mode (`5m` · `EMA 9 / EMA 20 / VWAP` · `DT`-Only Overlays)
![Daytrade 5m Multi-Chart Terminal](docs/assets/charts_daytrade.png)

#### Multi-Chart Pro Terminal — `SWING` Mode (`1D` · `EMA 20 / SMA 50` · `SW`-Only Popover & Clean Markers)
![Swing 1D Multi-Chart Terminal](docs/assets/charts_swing.png)

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Paper Trading)
Copy `.env.example` to `.env` and fill in your **two separate Alpaca Paper sub-account** API keys:

```bash
cp .env.example .env
```

Key variables in `.env`:
- `DAYTRADE_APCA_API_KEY_ID`, `DAYTRADE_APCA_API_SECRET_KEY`, `DAYTRADE_APCA_API_BASE_URL=https://paper-api.alpaca.markets`
- `SWING_APCA_API_KEY_ID`, `SWING_APCA_API_SECRET_KEY`, `SWING_APCA_API_BASE_URL=https://paper-api.alpaca.markets`
- Optional read-only UI / Telegram settings: `WEB_COMMAND_CENTER_PORT=5050`, `DASHBOARD_PASSCODE_HASH`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`

### 3. Run Pre-Flight, Training, Engines, and Command Center

```bash
# Run mode-aware GO / NO-GO pre-flight audit
python -X utf8 main.py preflight --mode daytrade
python -X utf8 main.py preflight --mode swing

# Train Swing ML models (RF + Attention-LSTM) or incremental rotation tickers
python -X utf8 main.py train
python -X utf8 main.py train-swing-rotation

# Inspect Swing ML signals (read-only)
python -X utf8 main.py predict

# Run walk-forward backtest (RF + Technical, broker-like simulator)
python -X utf8 main.py backtest --train-min 252 --step 21

# Launch Daytrade & Swing paper engines (separate sub-accounts)
python -X utf8 main.py daytrade-bot --live-paper
python -X utf8 main.py paper --broker alpaca --loop --interval 1800

# Launch 100% read-only Command Center Web App (http://localhost:5050)
python -X utf8 main.py web-app
# Or on Windows PowerShell (background launcher with PID tracking):
.\launch_copilot.ps1 -Action start -WebOnly

# Generate dual-graded trade report (English or EN+MM hybrid)
python -X utf8 main.py grade-report --lang en
python -X utf8 main.py grade-report --lang hybrid
```

---

## Repository Structure

```text
├── main.py                              # Unified CLI entry point (preflight, train, predict, daytrade-bot, paper, web-app, grade-report)
├── config.py                            # Centralized strategy thresholds, risk limits, watchlists, and feature flags (C1–C16)
├── alpaca_bridge.py                     # Segregated Alpaca broker adapter, trade stream supervisor, GTC bracket management
├── predictor.py                         # Swing RF + LSTM + Technical ensemble scorer & macro regime/rotation gates
├── ai_engine.py / lstm_engine.py        # Random Forest & Attention-LSTM engines with atomic incremental checkpoint merging
├── data_manager.py                      # OHLCV ingestion, data quality audit, and C13 intraday yfinance OHLC sanitizer
├── strategies/
│   ├── orchestrator.py                  # Daytrade 5m bar cadence orchestrator & funnel telemetry
│   ├── order_manager.py                 # Idempotent bracket execution, chase/quote/spread guards, daily-loss-room cap
│   ├── intraday_risk.py                 # Daily loss breaker, SOXX gate, consecutive-loss guard, streak cooldown
│   ├── regime_classifier.py             # Deterministic macro market regime classifier + C12 high-VIX crash veto
│   ├── regime_engine.py                 # Intraday SPY/QQQ/SOXX/breadth regime & texture engine
│   ├── sector_rotation_daytrade.py      # C15 Daytrade sector-balanced scanner, quota & defensive rotation
│   ├── sector_rotation_swing.py         # C16 Swing sector rotation, bridge fail-closed exemption & BUY quota
│   └── execution_quote.py               # Top-of-book quote freshness, spread, and clock-skew validator
├── observability/
│   ├── latency_budget.py                # 6-stage cross-process execution latency telemetry
│   └── position_snapshot.py             # Account-segregated atomic live position snapshot writer
├── preflight.py                         # Automated 8-gate GO / NO-GO pre-flight audit
├── trade_grader.py                      # Dual A-F / E1-E3 trade grader, 2x2 matrix, Top-3 leaks & post-mortems
├── copilot_state.py                     # Shared read-only state collector for Web UI & Telegram Copilot
├── chart_data.py                        # Read-only OHLCV, EMA/SMA/VWAP/RSI, US watchlist & engine-scoped overlay API
├── web_api.py & web/                    # Read-only FastAPI + SSE backend & Dark-Mode 7-Tab PWA (incl. web/charts.js)
├── telegram_copilot.py                  # Read-only Telegram copilot & pinned dashboard
├── copilot_scheduler.py                 # Automated Daily Recap & Sunday Weekly Review + contract self-check
├── calibration.py / data_contracts.py   # Suggest-only confidence calibration & JSON schema contract fixtures
└── tests/                               # Automated regression & safety invariant test suites
```

---

## Running Tests

```bash
python -m pytest --no-cov -p no:cacheprovider -q tests/test_sector_rotation_daytrade.py tests/test_sector_rotation_swing.py tests/test_wave1_preflight_and_grader.py tests/test_wave2_risk_and_contracts.py tests/test_wave3_telegram_copilot.py tests/test_wave4_charts.py tests/test_wave4_web_and_hygiene.py tests/test_wave4_remaining_wiring.py
```

---

## License

This project is licensed under the [MIT License](LICENSE).
