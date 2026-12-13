# Stock Engine Pro V3

**Automated Dual-Engine US Equities Paper Trading System, Forensic Strategy Governance, Read-Only Multi-Agent Suite, and Self-Hosted 20-Chart Command Center.**

> [!WARNING]
> **Educational & Paper-Trading Research Only — Not Financial Advice.**
> This repository is built for quantitative research, execution-safety engineering, and paper-trading validation on segregated Alpaca Paper sub-accounts. **Real-money execution remains strictly blocked** behind hard quantitative promotion gates (`N >= 30`, `PF >= 1.25`, `Max DD <= 5.0%`). Past or simulated performance does not guarantee future results.

![Stock Engine Pro V3 Command Center](docs/assets/command_center.png)

---

## System At A Glance

| Dimension | Verified Implementation |
|---|---|
| **Execution Architecture** | **Option A Full Strategy Segregation** — Daytrade & Swing run on isolated Alpaca paper sub-accounts with **Zero AI in the Order Path** |
| **Market Coverage** | **43 US Equities & Macro Trackers** (`39` Daytrade + `29` Swing + `SOXX` + `^VIX`), multi-sector auto-rotation (`<= 2` positions/signals per sector) |
| **Swing Engine (V4)** | Deterministic **Trend + RS20** engine (`SPY > SMA50`, `RS_20d >= +1.0%`, `40 <= RSI_14 <= 62`, 72h stop-out cooldown, C11 breakeven stop lock); 4 OOS-failing ML models zeroed (`0.00`) & kept in passive shadow telemetry |
| **Daytrade Engine (C24)** | Rule-based 5m engine hardened from `N = 93` live-paper audit: `0.66` Candlestick floor, `0.50x` high-conviction sizing floor, `<= 0.50%` (50 bps) IEX stub-quote trailing-stop guard, `-$300` daily loss breaker |
| **Command Center UI** | **100% Read-Only 8-Tab Dark-Mode PWA** (`RADAR`, `CHARTS`, `CHECK`, `POSITIONS`, `COACH`, `AGENTS`, `JOURNAL`, `STATS`) via FastAPI + 5s SSE + self-hosted **20-chart** Lightweight Charts v4.2.3 terminal (`EN + MM` bilingual) |
| **Read-Only AI Agents** | **10 Structured Multi-Agent Patterns** (`agents/` — pre-market brief, EOD pipeline, critic review, HITL checkpoints, hierarchical gate audit, strategy debate) — strictly read-only, zero broker mutation |
| **Verification Suite** | **2,881 automated test cases across 255 test modules** (`tests/`), including AST static guards proving zero order-mutation calls in UI/chart/agent modules |
| **Live Promotion Policy** | **Real-Money Strictly BLOCKED** until fresh paper cohorts clear hard gates (`N >= 30`, `>= 14d`, `>= 10` trading days, `PF >= 1.25`, `Max DD <= 5.0%`) with two-stage live scaling (`25–50%` at `N >= 30`, full at `N >= 80–100`) |

---

## Architecture Overview

Stock Engine Pro V3 enforces **Option A Full Strategy Segregation** — Daytrade and Swing engines run on completely separate Alpaca paper sub-accounts with independent risk breakers, reconciliation lifecycles, and zero cross-account order mutation. An end-of-day Daytrade `flatten_all()` watchdog can never liquidate multi-day Swing positions. All monitoring, grading, multi-agent auditing, Telegram alerts, and the Dark-Mode Web UI are **100% read-only**.

```mermaid
flowchart LR
    subgraph Daytrade["Daytrade Engine (Sub-Account A — Paper)"]
        DT_SCAN["5m Scanner + C15 Sector Rotation<br/>(39 Symbols: Core + Defensive Sectors)"]
        DT_STRAT["Rule-Based Setups + C24 Hardening<br/>(Candlestick >= 0.66 Floor, Regime & Texture Gates)"]
        DT_RISK["Deterministic Risk Layer<br/>(Daily -$300 Breaker, 0.50x High-Conv Floor,<br/>Sector Quota <=2, <=50 bps Stub-Quote Guard)"]
        DT_EXEC["Order Manager + Trailing Stops<br/>+ EOD Auto-Flatten Watchdog"]
        DT_SCAN --> DT_STRAT --> DT_RISK --> DT_EXEC
    end

    subgraph Swing["Swing Engine V4 (Sub-Account B — Paper)"]
        SW_DATA["Daily OHLCV + C13 Sanitizer<br/>+ Strict SPY > SMA50 Macro Gate"]
        SW_V4["Swing V4 Trend / RS20 Engine<br/>(29 Symbols, Cash in Bear, 72h Stop Cooldown)<br/>ML Models (0.00 Weight) in Shadow Telemetry"]
        SW_ROT["C16 Sector Quotas + C11 BE Stop Lock<br/>(28% Gross Cap, $500 Min Notional, Shock-Choke OFF)"]
        SW_EXEC["Alpaca Bridge + GTC Protective Stops<br/>+ Reconnect Supervisor"]
        SW_DATA --> SW_V4 --> SW_ROT --> SW_EXEC
    end

    subgraph Copilot["100% Read-Only Command Center & Multi-Agent Suite"]
        STATE["copilot_state.py + trade_grader.py + chart_data.py<br/>(Dual A-F / E1-E3 Grading, OHLCV/Indicators, Sample A/B Isolation)"]
        WEB["FastAPI + SSE Dark-Mode 8-Tab PWA<br/>(web_api.py / web/ + 20-Chart Pro Terminal)"]
        AGT["10 Read-Only Multi-Agent Patterns<br/>(agents/: Brief, EOD, Critic, HITL, Gate Audit, Swarm)"]
        TG["Telegram Copilot + Scheduler<br/>(Daily Recap, >2R Post-Mortem, Weekly Calibration)"]
        STATE --> WEB
        STATE --> AGT
        STATE --> TG
    end

    DT_EXEC -. "JSONL / Atomic Snapshots" .-> STATE
    SW_EXEC -. "Ledger / Risk Store" .-> STATE
```

---

## Key Engineering Highlights

### 1. Deterministic Risk & Execution Safety (Zero AI in the Order Path)
- **Strict Sub-Account Isolation**: Daytrade and Swing engines validate broker account identity on startup (`account_guard.py`) and cannot cancel, modify, or flatten orders in the other sub-account.
- **Fail-Closed Market & Quote Hygiene**: Rejects stale quotes, excessive bid-ask spreads, future-skewed timestamps, excessive chase slippage, and corrupted live Yahoo Finance intraday opens (`C13` OHLC sanitizer).
- **Hard Circuit Breakers**: Daily loss circuit breaker (`MAX_DAILY_LOSS_DAYTRADE = $300`), daily-loss-room risk scaling (`C13`), portfolio consecutive-loss guard (`C12`), Swing `28%` gross exposure cap & `$500` minimum order notional (`strategies/swing_sizing.py`), idempotent order reservations, entry reaper, and WebSocket reconnect supervisor with full broker-truth reconciliation.
- **Market-Hours & Early-Close Awareness**: Handles NYSE regular sessions and half-day early closes (e.g., Black Friday `13:00 ET` close with `12:45 ET` Daytrade auto-flatten and 15-minute Swing close buffer).

### 2. Honest Out-of-Sample Auditing & Swing V4 Trend/RS20 Engine
- **Zeroing Out-of-Sample Failing ML Models**: Forensic auditing of Swing live-paper trades (`N = 53`, WR `33.96%`, PF `0.385`) and matured 5-bar out-of-sample ML evaluation proved all 4 ML models failed OOS (`Aug-29` AUC `0.4595`, `v20260927` AUC `0.4775`, pooled `Arm7` AUC `0.4701`, `Kronos` PF `0.513`). Rather than curve-fitting, live ML weights were zeroed (`0.00`) while preserving passive shadow telemetry for ongoing research.
- **Swing V4 Deterministic Trend/RS20 Engine** (`strategies/swing_v4_trend_engine.py`): Long entries require `SPY > SMA50` with positive `SMA50` slope, `Close > SMA50`, `Close >= SMA20 * 0.985`, `RS_20d >= +1.0%`, `40 <= RSI_14 <= 62`, and no active `HIGH` catalyst risk veto; holds cash during bear regimes. Improved 2-year walk-forward Profit Factor from `0.91` to `1.19`.
- **Execution-Safety Hardening**:
  - **72-Hour Durable Per-Symbol Stop-Out Cooldown** (`strategies/swing_stop_cooldown.py`): Persists losing stop-outs to disk and blocks immediate re-entry revenge loops without affecting profitable breakeven exits or Daytrade.
  - **Strict `SPY > SMA50` Sideways Veto**: Closes the low-VIX sideways bear-market loophole and disables bear-regime rotation bypasses.
  - **C11 Layer-1 Breakeven Stop Lock Only**: One-way upward GTC stop lock at `>= +0.85R`, while shock-choking of losing positions remains strictly OFF.

### 3. Daytrade C24 Forensic Audit & Microstructure Hardening
Auditing all `N = 93` live-paper `CANDLESTICK` closed trades surfaced three production edge cases now hardened behind paper-only feature flags:
- **Confidence Cliff (`0.60 -> 0.66` Floor)**: Setups below `0.65` confidence lost money (`N = 48`, WR `37.5%`, PF `0.50`, `-3.37R`), while `>= 0.66` setups (volume breakout `>= 1.5x` avg or multi-pattern confluence) delivered `N = 39`, WR `64.1%`, PF `2.09`, `+19.61R`. Tightened `CANDLESTICK_MIN_CONFIDENCE_FLOOR` strictly upward to `0.66`.
- **Inverse Sizing Paradox (`0.50x` High-Conviction Floor)**: Across all 93 trades, R-expectancy was positive (`+12.25R`, `PF_R = 1.32`), yet net dollars was `-$20.40` because stacked Lunch and event throttles crushed high-conviction winners down to `$2–$8` risk while weak afternoon losers risked `$20–$25`. Added a `0.50x` floor for `conf >= 0.66` setups (`0.50x–0.75x` in Midday Lunch when `Score >= 60`) while preserving `0.0` hard blackouts and risk-parity caps.
- **IEX Stub-Quote Trailing-Stop Poisoning (`<= 0.50%` Spread Guard)**: Caught a real thin-book IEX quote on `JPM` (`bid $303.75 / ask $307.10`, `1.10%` spread) generating a phantom `+3.69x ATR` midpoint spike that tried to trigger a false breakeven stop lock. Added `TRAILING_STOP_MAX_QUOTE_SPREAD_PCT = 0.005` (`50 bps`) in `alpaca_bridge.py` and `strategies/trailing_stop.py`.

### 4. Feature-Flagged Sector Auto-Rotation (`C15` Daytrade & `C16` Swing)
- Prevents Tech/Semiconductor concentration from dominating or freezing the engines during chip selloffs (`SOXX` weakness).
- Expands active coverage across **Healthcare** (`XLV`, `UNH`, `LLY`), **AI Power & Grid / Industrials** (`CEG`, `VST`, `ETN`, `XLU`, `GE`), **Financials** (`XLF`, `JPM`, `BAC`, `V`), **Energy** (`XLE`, `XOM`, `CVX`), **Retail/Staples** (`WMT`, `COST`), and **Broad Value** (`IWM`).
- **Per-Sector Position & Signal Quotas**: Caps concurrent exposure (`MAX_POSITIONS_PER_SECTOR = 2`, `SWING_MAX_BUY_SIGNALS_PER_SECTOR = 2`) with fail-closed crash protection (`DATA_INVALID`, `VIX >= 28.0` panic, or `TRENDING_BEAR` blocks).

### 5. Quantitative Promotion Gates & Dual-Axis Trade Grader
- **Hard Paper -> Live Promotion Gates** (`evaluate_paper_results.py`, `preflight.py`):
  - Statistical validity: `N >= 30` closed trades **and** `>= 14` calendar days
  - Sample diversity: `>= 10` distinct trading days **and** max single-day share `<= 30%`
  - Performance & risk: `Profit Factor >= 1.25` **and** `Max Drawdown <= 5.0%`
- **Two-Stage Live Scaling Architecture**: Passing `N >= 30` hard gates admits only **Stage 1 reduced sizing** (`25–50%` target risk); **Stage 2 full sizing** requires `N >= 80–100` sustained trades with zero gate regression.
- **Dual Grading (`trade_grader.py`)**: Independently grades **Plan Quality (`A–F`)** and **Execution Cleanliness (`E1–E3`)**, builds a `2x2 PLAN x EXEC` matrix, ranks **Top 3 Leaks in `$`**, generates automated `<= -2R` post-mortems, enforces `Base Rate` (`n < 30`) statistical caution labels, and strictly separates **Sample A (Operational)**, **Sample B (Counterfactual)**, and **Swing** lanes.

### 6. Read-Only 8-Tab Command Center PWA, 20-Chart Terminal, Multi-Agent Suite & Telegram Copilot
- **Zero-Build Dark-Mode 8-Tab PWA** (`web_api.py`, `web/`): `RADAR`, `CHARTS`, `CHECK`, `POSITIONS`, `COACH`, `AGENTS`, `JOURNAL`, and `STATS` with live 5-second Server-Sent Events (SSE), live `TODAY P&L` & slot pills, `Why?` factor chips, hand-drawn HTML5 Canvas equity & calibration charts, CSV journal export, bilingual `EN + MM` toggle, and optional passcode login.
- **Self-Hosted US Equities Multi-Chart Pro Terminal (`#charts` — `chart_data.py`, `web/charts.js`)**:
  - **Zero-Subscription Engine**: Uses locally vendored Apache-2.0 **Lightweight Charts v4.2.3** (`web/vendor/lightweight-charts.standalone.production.js`, zero external CDN), supporting `1x1` up to `5x4 (20)` simultaneous charts, Maximize/Restore, crosshair `O H L C` legend, pagination, and `localStorage` layout persistence.
  - **1-Click `DAYTRADE | SWING | ALL` Mode Switch**: Automatically configures timeframes (`5m` vs `1D`), overlays (`EMA 9/20 + VWAP` vs `EMA 20 + SMA 50`), engine-scoped watchlists (`DT 39`, `SW 29`, `ALL 43`), auto-refresh intervals (`15s` vs `120s`), and clickable **Closed Trades Popovers** (`Date | Side | Entry -> Exit | P&L | Plan/Exec Grade`).
  - **Hardened Data & Concurrency Pipeline**: Serialized `_YF_FETCH_LOCK` batch fetching, 429 retry/backoff with stale-cache fallback, single-flight miss deduplication, decoupled OHLCV vs bot-overlay caches, and zero-flicker in-place `setData()`/`setMarkers()` refresh.
  - **Read-Only Safety Invariant**: Verified via AST static guards in `tests/test_wave4_charts.py` — `chart_data.py` contains zero broker/order mutation calls and filters stale offline fallbacks.
- **10 Read-Only Multi-Agent Patterns** (`agents/`): Structured LLM-assisted research & auditing (`status`, `ask`, `brief`, `eod`, `critique`, `refine`, `loop`, `audit`, `swarm`, `checkpoints` with HITL approval/rejection) wired into the `AGENTS` UI tab and CLI — strictly read-only, never touching broker execution.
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
- Optional read-only UI / Telegram / Agent settings: `WEB_COMMAND_CENTER_PORT=5050`, `DASHBOARD_PASSCODE_HASH`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`

### 3. Run Pre-Flight, Engines, Command Center & Read-Only Agents

```bash
# Run mode-aware GO / NO-GO pre-flight audit
python -X utf8 main.py preflight --mode daytrade
python -X utf8 main.py preflight --mode swing

# Inspect Swing signals (read-only) & run walk-forward backtest
python -X utf8 main.py predict
python -X utf8 main.py backtest --train-min 252 --step 21

# Launch Daytrade & Swing paper engines (separate sub-accounts)
python -X utf8 main.py daytrade-bot --live-paper
python -X utf8 main.py paper --broker alpaca --loop --interval 1800

# Launch 100% read-only 8-Tab Command Center Web App (http://localhost:5050)
python -X utf8 main.py web-app
# Or on Windows PowerShell (background launcher with PID tracking):
.\launch_copilot.ps1 -Action start -WebOnly

# Generate dual-graded trade report (English or EN+MM hybrid)
python -X utf8 main.py grade-report --lang en
python -X utf8 main.py grade-report --lang hybrid

# Run read-only Multi-Agent CLI suite (status, pre-market brief, EOD, promotion gate audit, swarm debate)
python -X utf8 main.py agent status
python -X utf8 main.py agent brief --critique
python -X utf8 main.py agent audit
```

---

## Repository Structure

```text
├── main.py                              # Unified CLI (preflight, train, predict, daytrade-bot, paper, web-app, grade-report, agent)
├── config.py                            # Centralized strategy thresholds, risk limits, watchlists, and feature flags (C1–C24, Swing V4)
├── account_guard.py                     # Startup broker account identity guard enforcing Option A sub-account isolation
├── alpaca_bridge.py                     # Segregated Alpaca broker adapter, trade stream supervisor, GTC stops & stub-quote spread checks
├── predictor.py                         # Swing V4 Trend/RS20 orchestration, macro regime/rotation gates & shadow ML telemetry
├── ai_engine.py / lstm_engine.py        # Random Forest & Attention-LSTM engines (shadow telemetry + incremental checkpoint merging)
├── data_manager.py                      # OHLCV ingestion, data quality audit, and C13 intraday yfinance OHLC sanitizer
├── strategies/
│   ├── orchestrator.py                  # Daytrade 5m bar cadence orchestrator, Lunch opportunity scoring & funnel telemetry
│   ├── order_manager.py                 # Idempotent bracket execution, C24 confidence/sizing floors, quote/spread & daily-loss-room guards
│   ├── trailing_stop.py                 # Trailing stop & breakeven engine with <=50 bps IEX stub-quote poisoning guard
│   ├── intraday_risk.py                 # Daily loss breaker, SOXX gate, consecutive-loss guard, streak cooldown
│   ├── swing_v4_trend_engine.py         # Deterministic Swing V4 Trend/RS20 entry engine & SPY > SMA50 macro gate
│   ├── swing_stop_cooldown.py           # Durable 72-hour per-symbol Swing stop-out cooldown persisted to disk
│   ├── swing_sizing.py                  # Swing 28% gross exposure cap & $500 minimum order notional sizing engine
│   ├── regime_classifier.py             # Deterministic macro market regime classifier + C12 high-VIX crash veto
│   ├── regime_engine.py                 # Intraday SPY/QQQ/SOXX/breadth regime & texture engine
│   ├── sector_rotation_daytrade.py      # C15 Daytrade sector-balanced scanner, quota & defensive rotation
│   ├── sector_rotation_swing.py         # C16 Swing sector rotation & per-sector BUY quota
│   └── execution_quote.py               # Top-of-book quote freshness, spread, and clock-skew validator
├── agents/                              # 10 read-only Multi-Agent patterns (coordinator, brief, eod, critic, HITL, gate audit, swarm)
├── observability/
│   ├── latency_budget.py                # 6-stage cross-process execution latency telemetry
│   └── position_snapshot.py             # Account-segregated atomic live position snapshot writer
├── preflight.py                         # Automated 8-gate GO / NO-GO pre-flight audit
├── evaluate_paper_results.py            # Quantitative N >= 30 promotion-gate auditor (PF, Max DD, sample diversity)
├── trade_grader.py                      # Dual A-F / E1-E3 trade grader, 2x2 matrix, Top-3 leaks & post-mortems
├── copilot_state.py                     # Shared read-only state collector for Web UI, Agents & Telegram Copilot
├── chart_data.py                        # Read-only OHLCV, EMA/SMA/VWAP/RSI, US watchlist & engine-scoped overlay API
├── web_api.py & web/                    # Read-only FastAPI + SSE backend & Dark-Mode 8-Tab PWA (incl. web/charts.js, web/agents.js)
├── telegram_copilot.py                  # Read-only Telegram copilot & pinned dashboard
├── copilot_scheduler.py                 # Automated Daily Recap & Sunday Weekly Review + contract self-check
├── calibration.py / data_contracts.py   # Suggest-only confidence calibration & JSON schema contract fixtures
└── tests/                               # 255 automated regression & safety invariant test modules (2,881 test cases)
```

---

## Running Tests

The repository includes **2,881 automated test cases across 255 test modules** covering execution safety, account segregation, Swing V4, Daytrade C24, multi-chart concurrency, AST read-only guards, and the 10-pattern multi-agent suite:

```bash
# Run core safety, governance, Swing V4, Daytrade C24, UI, and Agent regression suites
python -m pytest --no-cov -p no:cacheprovider -q \
  tests/test_swing_v4_overhaul.py \
  tests/test_swing_stop_cooldown.py \
  tests/test_daytrade_c24_profit_amendment.py \
  tests/test_sector_rotation_daytrade.py \
  tests/test_sector_rotation_swing.py \
  tests/test_wave1_preflight_and_grader.py \
  tests/test_wave2_risk_and_contracts.py \
  tests/test_wave3_telegram_copilot.py \
  tests/test_wave4_charts.py \
  tests/test_wave4_web_and_hygiene.py \
  tests/test_agents_milestones_1_2.py \
  tests/test_agents_milestone_3_critic_hitl.py \
  tests/test_agents_milestone_4_patterns.py
```

---

## License

This project is licensed under the [MIT License](LICENSE).
