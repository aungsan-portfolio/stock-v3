# Daytradebot အတွက် "The Complete Penny Stock Course" မှ Formula များ — အသေးစိတ်သုံးသပ်ချက်

**စစ်ဆေးသည့်ရက်:** 2026-11-11
**စာအုပ်:** The Complete Penny Stock Course (Jamil Ben Allach, Foreword by Timothy Sykes, 2018) — စာမျက်နှာ 389 ရှိ၊ PDF မှ text အပြည့်အစုံ ထုတ်ယူစစ်ဆေးပြီး
**Bot:** stock_engine_pro_v3 (main.py, config.py, alpaca_bridge.py, strategies/ — zip မှ file 146 ခုဖွင့်စစ်ဆေးပြီး)

---

## အနှစ်ချုပ် (Summary)

သင့်စာအုပ်က **indicator အလေးပေးတဲ့ စာအုပ် မဟုတ်ပါ**။ VWAP, RSI, MACD တို့လို indicator တွေ လုံးဝမပါဘူး (စာအုပ်ထဲ ရှာတွေ့ရတဲ့ technical term က ATR တစ်ခုတည်းသာ)။ ဒါကြောင့် "PDF ထဲက formula တွေ" ဆိုတာ အဓိကအားဖြင့် —

1. **Risk/Reward Ratio (R³ RMS)** — 1:2 စည်းမျဉ်း
2. **NT RMS (Ninja Turtle Risk Management System)** — ATR အခြေခံ position sizing + absolute stop
3. **Pyramiding formula** — အမြတ်ရထားတဲ့ position ကို အဆင့်ဆင့် ထပ်ဖြည့်နည်း
4. **S3 / Sykes Sliding Scale (P.R.E.P.A.R.E.)** — မတ်တော်တစ်ရာ scoring စနစ်
5. **Pattern rules** — Supernova, Stair-Stepper, Crow, Dip/Bounce, R2G/G2R
6. **Discipline rules** — Cut losses quickly, half-position profit locking, do-not-chase

တွေ့ရှိချက် အဓိက ၃ ချက်:

- **Risk management formula တွေ (R³, NT RMS, drawdown adjustment) က instrument မရွေးဘူး** — သင့် bot ရဲ့ large-cap universe မှာလည်း တိုက်ရိုက်အသုံးချလို့ရတယ်။ Bot ထဲမှာ အများစု **ရှိပြီးသား** ဖြစ်နေပြီး တစ်ဝက်လောက်က ပိုတိတ်ကျအောင် ချိန်ရုံပါဘူး။
- **စာအုပ်ရဲ့ trading edge (penny stock pump & dump, promoter, OTC) က သင့် bot universe နဲ့ မကိုက်တော့ဘူး** — သင့် scanner က $5+ price, ADV 1M+, float 10M+ ဖြစ်ပြီး Alpaca က OTC stock ရောင်းဝယ်ပေးမထားပါ။ ဒါပေမယ့် **pattern logic တွေ (supernova fade, dip buy, bounce short) ကို high-momentum large-cap ပေါ် ပြောင်း၍ အသုံးချလို့ရတယ်**။
- **Bot ထဲက အရေးကြီးဆုံးအချက်** — သင်ပိတ်ထားတဲ့ strategy ၂ ခု (VWAP_BOUNCE: profit factor 0.05, MOMENTUM_SCALP: 0.28) က စာအုပ်ရဲ့ အဓိကသတိပေးချက်ကို အတည်ပြုနေတယ်: formula ချည်း မှန်လို့ မရဘူး၊ **validation လုပ်ပြီးမှ ဖွင့်ရတယ်**။ ဒါကို အောက်မှာ shadow-lane roadmap နဲ့ ချိတ်ပြထားပါတယ်။

---

## ၁။ စာအုပ်ထဲက တွေ့ရှိတဲ့ Formula တွေ အားလုံး (ခေတ္တမှတ်တမ်းတင်ထားသည့် အချက်အလက်များ)

### 1.1 R³ RMS — Simple Risk & Reward Ratio (Chapter II.4, p.134–135)

```
U = potential $profit ÷ potential $loss
Ratio = 1 : U        (U ကို အောက်ကို ပတ်လျှော့ယူသည်)
လက်ခံကြမည့် အနိမ့်ဆုံး: 1:2
```

ဥပမာ (GENE): downside $0.39 (short entry $9.69, stop $10.08), upside $2.49 (target $7.20)
→ U = 2.49/0.39 = 6.38 → **1:6** → ကုန်သွယ်ရန် လာဘ်လွယ်သည်။

### 1.2 NT RMS — Ninja Turtle Risk Management System (Chapter II.4, p.135–141)

Turtle Traders နည်းကို penny stock အတွက် ပြုပြင်ထားတဲ့ စနစ် —

| အစိတ်အပိုင်း | Formula | မှတ်ချက် |
|---|---|---|
| **N** (volatility unit) | `N = ATR(15 ရက်)` | GENE ဥပမာ: N = $1.55 |
| **U** (risk unit) | `U = E × p` | E = equity, p = 1–2% (新手 အတွက်) |
| **Absolute Stop** | `Stop = entry ± x × N` | x = stop multiplier (ဥပမာ 1) |
| **Position Size** | `P = floor( U ÷ (x × N) )` | 10/100/1000 အတိုးအသေသို့ ပတ်လျှော့ |

စာအုပ်ရဲ့ အပြည့်အစုံ ဥပမာ (p.140):
```
E = $16,387.23, p = 2%, x = 1, N = $1.55, GENE price = $6.16
U    = 16,387.23 × 0.02       = $327.74
Stop = 6.16 − (1 × 1.55)      = $4.61
P    = floor(327.74 / 1.55)   = 211.44 → 210 shares
Position value = 210 × $6.16  = $1,293.60 (equity ၏ 7.8%)
```

**Drawdown Adjustment (p.137–138):**
> Account တစ်ခုလျှော့ 10% ဆိုရင် risk unit percentage ကို 20% လျှော့ပါ — ပြန်တက်သွားတဲ့အထိ။

```
$10,000 → p=2.0% (U=$200)
$9,000  → p=1.6% (U=$144)     # −10% tier
$8,000  → p=1.2% (U=$96)      # −20% tier
$11,000 → p=2.0% ပြန်ရှင်းသည် (tier ပြန်တက်)
```

### 1.3 Pyramiding Positions (Chapter III.6, p.303–310)

```
EP = base_price + (step − 1) × m × N
```
- `m` = addition threshold multiplier (ဥပမာ 0.5)
- တစ်ဆင့်ထည့်တိုင်း N, U, stop တွေကို ပြန်တွက်ရတယ်
- **အမြင့်ဆုံး 5 risk units** (book warning: 5 unit ပြည့်ရင် equity 100% အထိ ရောက်နိုင်လို့ အန္တရာယ်ကြီး)

စာအုပ်ဥပမာ: E=$10,000, p=1%, x=1, m=0.5, N=$0.50, entry=$2.50
→ Step 1: P=200 shares, stop=$2.00 | Step 2 entry = 2.50 + 1×0.5×0.50 = **$2.75** | စသည်ဖြင့်

### 1.4 S3 — Sykes Sliding Scale / P.R.E.P.A.R.E. (Chapter II.11, p.235–243)

မတ်တော်တစ်ရာ scoring စနစ် (long သို့မဟုတ် short bias အလိုက် သီးသန့်တွက်) —

| Component | အမှတ်အများဆုံး |
|---|---|
| **P**attern / Price | 20 |
| **R**isk / Reward | 20 |
| **E**ase of Entry & Exit (volume/liquidity) | 10 |
| **P**ast performance & history of spiking | 10 |
| **A**t what time / personal schedule | 20 |
| **R**eason / Catalyst | 10 |
| **E**nvironment of the market (sector) | 10 |

Grade: ≥95 Excellent · 90–95 Very good · 80–90 Good · **75–80 Playable** · 65–75 Watch · <65 Poor
(DRYS ဥပမာ: 11+12+7+5+15+3+7 = **60 → POOR → မကုန်သွယ်ရ**)

### 1.5 ကျန် quantified rules (အခန်းအလိုက်)

| Rule | တန်ဖိုး | နေရာ |
|---|---|---|
| Bounce retrace | အကျဆုံးမှ ပြန်တက်တဲ့ bounce က **drop ၏ 50%–80%** ထိ ရောက်လေ့ရှိ | IV.4 (LFVN 75%) |
| BECW စျေးနှုန်းအပိုင်းအခြား | **$1–$15** | IV.1 |
| BECW scanner filter | premarket/intraday **4%+ gainers မှာ news/earnings ပါတဲ့** စတော့ | IV.1 |
| SOS (short overextended) | 100K+ volume၊ မနက်ခင်း **5–10% တက်**၊ catalyst မရှိ | IV.3 |
| Supernova spike | 400–1,000% ထိ (P&D တွေမှာ)၊ long က 100–1,000% | II.6 / IV.7 |
| P&D promotion တက်နှုန်း | ကောင်းတဲ့ promoter ≈ **100%+**, TPLY 130%, AMLH 4x | IV.5/IV.6 |
| Morning spike | catalyst က open မတိုင်ခင်ကြေညာရင် $0.15–$2+ | II.10 |
| R2G (Red-to-Green) | open−close အနေအထားပြောင်းတာ — red bars အများကြီးပြီးမှ R2G ဖြစ်ရင် **bounce/recovery အလားအလာ**၊ daily R2G က key support ဖြစ် | II.5 |
| G2R (Green-to-Red) | ပြောင်းပြန် — resistance အဖြစ် အသုံးချ | II.5 |
| Cut losses quickly | Sykes rule #1 — absolute stop ထိတာနဲ့ ချက်ချင်းထွက်၊ 5–10% ဆုံးရှုံးမခံ | II.10 |
| Half positions | အမြတ်ထွက်ရင် တစ်ဝက်ရောင်း၊ ကျန်တာ ဆက်ပွေ့ | II.10 |
| Do not chase | တက်သွားပြီး စတော့ကို မလိုက်ရ | II.10 |
| Ideal play လိုအပ်ချက် | **Volatility + Liquidity** (ADV ထက်များတဲ့ volume = event/momentum ရှိတယ်) | II.3 |
| PDT rule | equity <$25k ဖြစ်ရင် 5 ရက်စီမှာ day trade ၃ ခုပဲ | II.3 |
| 7-Step P&D Framework | pre-pump → ramp (volume တက်၊ ဈေး sideways) → supernova (long) → cliff dive (short) → dip buy (long) → dead-pump bounce (short) → long kiss goodnight (short) | IV.7 |
| Chart patterns | Supernova (တက်ပြီး ဗုံးကွဲတတ်) · Stair-Stepper (အဆင့်ဆင့်တက် — အဆင့်တက်ရင်းဝယ်/ကျရင်းရှော့) · Crow (ဆက်ကျ — short ချည်း၊ long မဝယ်ရ) · Snore/Messy (ရှောင်) | II.6 |

---

## ၂။ သင့် Bot ရဲ့ လက်ရှိအခြေအနေ (ကုဒ်အခြေခံ စစ်ဆေးချက်)

### 2.1 ဖွဲ့စည်းပုံ (အရေးပါတဲ့ file တွေ)

- `strategies/orchestrator.py` — strategy registry (`ORBStrategy, VWAPBounceStrategy, GapAndGoStrategy, MomentumScalpStrategy, CandlestickPatternStrategy` + regime အလိုက် `MeanReversionStrategy`)
- `strategies/indicators.py` — VWAP±2σ bands, EMA 9/20/50, RSI-14 (Wilder), ATR-14 (Wilder), MACD(12,26,9), Volume MA-20/relvol, Opening Range (15 မိနစ်)
- `strategies/position_sizer.py` — `risk_based`, `atr_adjusted_risk`, `fixed_shares`, `fixed_dollars` + geometry validation + caps အများကြီး
- `strategies/trailing_stop.py` — trailing stop (1.5×ATR), **breakeven lock (1.5×ATR အမြတ်ထွက်ရင် stop ကို entry+0.1×ATR သို့)**, stagnation exit, giveback exit, partial-exit state (`partial_taken/partial_qty/partial_exit_price`)
- `strategies/regime_engine.py` — market texture ခွဲခြားပြီး strategy တွေကို တံခါးဖွင့်/ပိတ်
- `strategies/scanner/premarket_scanner.py` + `news_sentiment.py` — ကြိုတင်စျေးကွက်စကင်န် + sentiment
- `strategies/shadow/` + `validation_lane.py` + `backtester.py` — strategy အသစ်တွေကို စာရွက်သားငွေသား မထိခိုက်စေဘဲ စမ်းသပ်နိုင်တဲ့ စနစ် (တကယ်ကောင်းတဲ့ design)
- `run_daytrade_paper.bat` — Alpaca **paper တစ်ခုတည်း** hard-gate

### 2.2 လက်ရှိဖွင့်/ပိတ် အခြေအနေ

| Strategy | အခြေအနေ | Config | သမိုင်းကြောင်း |
|---|---|---|---|
| **GAP_AND_GO** | ✅ ဖွင့် | conf≥0.55, risk 1%, entry 10:30 အထိ | — |
| **CANDLESTICK** | ✅ ဖွင့် | conf≥0.40, risk 0.5% | — |
| **MEAN_REVERSION** | ✅ ဖွင့် | conf≥0.50, risk 1%, SIDEWAYS regime ချည်း | — |
| VWAP_BOUNCE | ❌ ပိတ် | Governance Audit 2026-09-26 | **PF 0.05 (N=65)** — ဆုံးရှုံးမှု ထိန်းချုပ်ရန် |
| MOMENTUM_SCALP | ❌ ပိတ် | Governance Audit 2026-09-26 | **PF 0.28 (N=32)** |
| ORB | ❌ (shadow lane မှာ long-only စမ်းသပ်နေ) | — | — |

### 2.3 Scanner filter (config.py)

```
SCAN_MIN_PRICE = $5.0      SCAN_MAX_PRICE = $1000
SCAN_MIN_PREMARKET_VOLUME = 10,000
SCAN_MIN_AVG_DAILY_VOLUME = 1,000,000
SCAN_MIN_FLOAT_SHARES = 10,000,000
SCAN_MIN_GAP_PCT = 1.0%    SCAN_MAX_GAP_PCT = 15.0%
spread ≤ 0.8%              relvol ≥ 0.80
SCAN_MAX_CANDIDATES = 5    (score = gap 0.4 + rvol 0.3 + vol 0.3 + sentiment 0.2)
```

### 2.4 Universe နဲ့ စာအုပ်ကြား အဓိကကွာခြားချက်

| | စာအုပ် | သင့် bot |
|---|---|---|
| ဈေးနှုန်း | $1–15 (penny stock) | $5–1000 (mega-cap အလေးပေး) |
| Universe | OTC + listed, promoter pumps | SPY/QQQ/AAPL/MSFT/NVDA... large caps |
| Edge အရင်းအမြစ် | စျေးကွက် ထိရောက်မှုနည်းတဲ့ အခြေအနေ | momentum/gap/news |
| OTC | ပါဝင် | **Alpaca က OTC ရောင်းဝယ်မပေး** — လုံးဝမဖြစ်နိုင် |

---

## ၃။ Formula ↔ Bot Mapping (ဘယ်ဟာ ဘယ်နေရာမှာ ရှိ/မရှိ)

| # | စာအုပ် formula | Bot မှာ အခြေအနေ | နေရာ (file:line ခန့်) | သုံးသပ်ချက် |
|---|---|---|---|---|
| 1 | R³ ratio ≥ 1:2 | 🟡 တစ်စိတ်တစ်ပိုင်း | `config.py` MIN_RR_RATIO=1.5, DEFAULT_TARGET_RR_RATIO=2.0 | Bot က 1.5 လက်ခံတယ် — စာအုပ် standard က **2.0**။ Momentum lane တွေမှာ 2.0 တင်ရင် expectancy တိုးနိုင် |
| 2 | U = E × p | ✅ ရှိ | `position_sizer.py` risk_based (STRATEGY_SETTINGS မှာ max_risk_pct=1%) | တူတယ်။ p=1% က စာအုပ် novice အကြံပြု 1–2% နဲ့ ကိုက်တယ် |
| 3 | Stop = entry ± x×N | ✅ ရှိ | DAYTRADE_ATR_STOP_MULTIPLE=1.25, TRAILING_STOP_ATR_MULTIPLE=1.5, MR_STOP_ATR_MULT=1.25 | x တန်ဖိုးတွေ ရှိပြီးသား။ စာအုပ် x=1 ဥပမာပေမယ့် ဒါက calibration အလုပ် |
| 4 | P = floor(U/(x×N)) | 🟡 အဆင့်မြင့် နည်းလမ်းရှိပေမယ့် မသုံးနေ | `position_sizer.py` method=`atr_adjusted_risk` (ATR_SIZING_MULTIPLIER=1.5) ရှိပေမယ့် SIZING_METHOD="risk_based" သုံးနေ | NT RMS တိတ်ကျဖြစ်အောင် config တစ်ကြောင်းနဲ့ ပြောင်းလို့ရတယ် |
| 5 | N = ATR(15) daily | 🟡 ကွာသည် | `indicators.py` ATR-14 (5m bars) | စာအုပ်က daily ATR-15။ Intraday bot အတွက် 5m ATR က ပိုသင့်တော်ပေမယ့် daily ATR (M2 အတွက်) ထည့်စရာ တန်သည် |
| 6 | Drawdown adjustment (−10% → p×0.8) | ❌ **မရှိ** | — | **ထည့်သွင်းစရာ #1** — `position_sizer.py` မှာ equity tier tracking နဲ့ ၂၀ ကဒ်လောက်ပဲ လိုတယ် |
| 7 | Pyramiding EP formula | ❌ **မရှိ** | `order_manager.py` မှာ add-to-position support မတွေ့ (partial fill handling ပဲ ရှိ) | နောက်ကျမှ လုပ်သင့်တဲ့ အဆင့် — order flow အသစ် လိုမယ် |
| 8 | S3 PREPARE scoring | 🟡 သဘောတူ နည်းလမ်းရှိ | `premarket_scanner.py` score weights | Pattern(20pts) + Past-spiking-history(10pts) component တွေ မပါ — **ထည့်စရာ #2** |
| 9 | Cut losses quickly | ✅ ပိုတင်းကျပ် | `trailing_stop.py` hard stop + stagnation + giveback exits | Bot က စာအုပ်ထက် တင်းကျပ်တယ် (ကောင်းတယ်) |
| 10 | Half-position locking | 🟡 state ရှိ၊ execution စစ်ရန် | `trailing_stop.py` partial_taken/partial_qty/partial_exit_price + MR breakeven lock | "Target ထိရင် တစ်ဝက်ရောင်း" rule ကို strategy အလိုက် ဖွင့်ပေးရန် |
| 11 | Buy Dips (IV.2) | 🟡 အနီးစပ်ဆုံး = MEAN_REVERSION | `mean_reversion.py` | MR က **deep oversold** (VWAP အောက် 1.2×ATR, RSI≤35) ဝယ်တာ — စာအုပ် dip buy က **uptrend ထဲမှာ support ပေါ် pullback** ဝယ်တာ။ သဘောမတူ — အသစ်ထည့်လို့ရ (အောက်မှာ Strategy B) |
| 12 | Short Overextended (IV.3) | ❌ (momentum short က PF 0.28 နဲ့ ပိတ်ထား) | — | Supernova detector နဲ့ အသစ်ဆောက် — shadow lane မှာ စမ်းရမယ် (Strategy A) |
| 13 | Short Bounces 50–80% (IV.4) | ❌ | — | Strategy C အဖြစ် ထည့်လို့ရတယ် |
| 14 | R2G / G2R | ❌ တိုက်ရိုက်မရှိ | `gap_strategy.py` မှာ price>open ရှိပေမယ့် prev-close cross မစစ် | **ထည့်စရာ #3** — `previous_close()` utility ရှိပြီးသားမို့ လွယ်တယ် |
| 15 | Catalyst/news (BECW) | ✅ | `scanner/news_sentiment.py` + sentiment weight 0.2 | တကယ့် BECW filter အနီးစပ်ဆုံး ဖြစ်နေပြီ |
| 16 | Patterns (supernova/stair/crow/messy) | ❌ classifier မရှိ | regime_engine က texture ခွဲပေမယ့် stock-level pattern မခွဲ | Scanner scoring ထဲ သွင်းလို့ရတယ် (Strategy F) |
| 17 | P&D 7-step (IV.7) | N/A | — | Universe ကြောင့် မသက်ဆိုင် — လုံးဝ မလုပ်ရ |
| 18 | Position boxing / L2 / spread trading | N/A | — | Alpaca single account + L2 data မရှိလို့ မဖြစ်နိုင် |
| 19 | PDT rule | N/A | paper account ($100k default) | Live မြှင့်မှ သက်ဆိုင်မယ် — ယနေ့ မစိုးရိမ်ရ |

---

## ၄။ အသုံးချလို့ရမယ့် Strategy အသစ်များ (Bot architecture အတိုင်း ဒီဇိုင်းပြီး)

> ⚠️ အရင်ဆုံး သတိ: ဒီ strategy တွေ အားလုံးကို **shadow lane (`strategies/shadow/`, `validation_lane.py`) မှာ စတင်စမ်းသပ်ပြီး** profit factor ≥ 1.3, trade အရေအတွက် ≥ 30 ရမှ တကယ့် lane မှာ ဖွင့်သင့်တယ်။ သင့် bot ကိုယ်တိုင်က ဒီစနစ်နဲ့ VWAP_BOUNCE/MOMENTUM_SCALP တွေကို ပိတ်ခဲ့ရတဲ့ သမိုင်းရှိတယ်။

### Strategy A — "Supernova Fade Short" (စာအုပ် IV.3 Short Overextended မှ ပြောင်း)

**သဘော:** တက်လွန်းနေတဲ့ စတော့ (catalyst မရှိဘဲ parabolic တက်နေတာ) ကို reversal လက္ခဏာမြင်ရင် ရှော့တင် — တက်ကုန်းပေါ်ကနေ ကျဆင်းမယ့်ကို အခြေခံ။ မှတ်: ဒါက စာအုပ်ရဲ့ အခမ်းအနားဆုံး edge ဖြစ်ပြီး GENE ဥပမာ (1:6) က ဒီ strategy ပဲ။

```
Universe      : scanner top gainers (intraday +8% နှင့်အထက် သို့ gap ≥ 5%)
Detection     : price ≥ VWAP + 2.5×ATR
                AND RSI ≥ 75
                AND နေ့ဆုံးတက်နှုန်း ≥ 2×ATR/price
                AND (reversal ချက်ချင်း: ပထမ red candle ပေါ်လာ သို့ relvol ၃ကဒ်ဆက်တက် ကျဆင်းလာ)
Entry         : SELL
Stop          : recent swing high + 0.25×ATR   (GENE ဥပမာအတိုင်း "unbroken high")
Target        : VWAP (နေ့လည် mean-reversion anchor) — များသောအားဖြင့် 2R+
Size          : U ÷ (x × N),  x = 1.5 (NT RMS နည်း)
Regime gate   : TRENDING/VOLATILE texture တွေမှာချည်း၊ SIDEWAYS မှာ ပိတ်
Veto          : news_sentiment က ပြင်းထန်တဲ့ positive catalyst (earnings/contract winner) ဖြစ်နေရင် မလုပ်ရ —
                စာအုပ်က "earnings/contract winner တွေကို ရှော့မချရ" လို့ သတိပေးထားတယ် (II.7)
```

**Bot hook:** `strategies/supernova_fade.py` (BaseStrategy ပုံစံအတိုင်း) + orchestrator registry + **shadow မှာ ဦးစွာ**။
**အကြောင်းပြချက်:** momentum scalp ရဲ့ short လမ်းကြောင်း PF 0.28 နဲ့ ပိတ်ခံရတဲ့အတွက် အတူတူလမ်းပြန်မလိုက်ပါနဲ့ — ကွာခြားချက်က ဒီ strategy က *overextension + reversal confirmation* ချည်း (momentum ဆက်လမ်းမဟုတ်)။

### Strategy B — "Catalyst Dip Buy" (စာအုပ် IV.2 Buy Dips မှ ပြောင်း)

**သဘော:** မနက်ခင်း spike တက်ပြီးပြီဆိုတဲ့ စတော့ support (VWAP / open / prev-close) ပေါ်ကို ပြန်ကျရင် — support မကျိုးသရွေ့ — ဝယ်။ စာအုပ်က "support line that is not crossed is usually a good signal for entering a BD position" လို့ အတိအကျပြောထားတယ်။

```
Universe      : gap-up + news_sentiment အပြုသဘော (Gap-and-Go candidates)
Setup         : ① morning spike ရှိခဲ့ (open ≥ prev_close; high ≥ open + 1×ATR)
                ② pullback က support zone ထိ ရောက် (VWAP သို့ open/prev-close)
                ③ support မကျိုး (close ≥ support − 0.1×ATR)
Confirmation  : R2G — bounce bar က prev-close ကို ပြန်ကျော် + bounce bar volume > pullback bars
Entry         : BUY
Stop          : support − 0.25×ATR
Target        : prior high (ဥပမာ spike high) — စာအုပ်အတိုင်း "retrace the dip and sometimes breakout"
Size          : risk_based 1%
Regime gate   : TRENDING_UP
Bot hook      : gap_strategy.py ကို ချဲ့ သို့ အသစ် dip_buy.py — previous_close() ကို ပြန်သုံး
```

**MEAN_REVERSION နဲ့ မတူတဲ့အချက်:** MR က sideways မှာ အောက်နက်နက်ကို ဝယ်တာ (target = VWAP)၊ ဒါက trending မှာ pullback ဝယ်တာ (target = နောက်ထပ် high) — နှစ်ခုက တစ်ခုကိုတစ်ခု အစားထိုးမဟုတ်ဘဲ ဖြည့်စွက်ကြတယ်။

### Strategy C — "Dead Pump Bounce Short" (စာအုပ် IV.4 Short Bounces မှ ပြောင်း)

**သဘော:** အကြီးအကျယ်ကျပြီး ပြန်တက်တဲ့ bounce က **drop ၏ 50–80%** ရောက်လာရင် (စာအုပ်ရဲ့ retrace rule) resistance မှာ ရပ်တန့်လို့ ရှော့တင်။

```
Setup         : ① နေ့အတွင်း အကျကြီး (open မှ −2×ATR နှင့်အထက် ကျဆင်းမှု)
                ② bounce က drop ၏ 50–80% retrace ရောက်နေ
                ③ resistance (VWAP / ယခင် support / prev_close) မှာ rejection candle
                   (ဥပမာ SHOOTING_STAR — candlestick_strategy မှာ detector ရှိပြီးသား)
Entry         : SELL at resistance
Stop          : bounce high + 0.25×ATR
Target        : bounce စတင်ခဲ့တဲ့နေရာ / နေ့နိမ့်ချက်
Bot hook      : strategies/bounce_short.py — candlestick patterns နဲ့ ပေါင်းစပ်
```

### Strategy D — Gap-and-Go upgrade: R2G + Do-Not-Chase (စာအုပ် II.5 + II.10)

လက်ရှိ Gap-and-Go မှာ လိုနေတဲ့ စာအုပ် element ၂ ခု ထည့်:

```python
# ① R2G confirmation (gap_strategy.py evaluate() ထဲ):
#    price က ယနေ့ prev_close ကို ကျော်ထားရမယ် (green zone)
r2g_ok = price > prev          # prev = previous_close(symbol) — utility ရှိပြီးသား

# ② Do-not-chase cap (overextension):
#    open မှ 1.5×ATR အထက် မဝယ်ရ — စာအုပ် "don't chase" rule ၏ quantitative ပုံစံ
if (price - open_price) > chase_cap_atr_mult * atr:
    return None                # config: GAP_MAX_CHASE_ATR_MULT = 1.5
```

### Strategy E — NT RMS တိတ်ကျ mode + Drawdown Adjuster (စာအုပ် II.4 အပြည့်အစုံ)

```python
# ① Sizing ကို NT RMS တိတ်ကျဖြစ်အောင် (config ပြောင်းရုံ):
SIZING_METHOD = "atr_adjusted_risk"
ATR_SIZING_MULTIPLIER = 1.5        # = x
# position_sizer.py မှာ formula ရှိပြီးသား: raw = risk_budget / (atr × multiplier)

# ② Drawdown adjuster (အသစ် — position_sizer.py သို့ မျဉ်း ၂၀ ခန့်):
def adjusted_risk_pct(base_pct: float, current_equity: float, peak_equity: float) -> float:
    """စာအုပ် NT RMS rule: equity −10% တိုင်း risk% × 0.8"""
    drawdown_tiers = int((peak_equity - current_equity) / peak_equity / 0.10)
    return base_pct * (0.8 ** max(drawdown_tiers, 0))
# performance_tracker ရဲ့ equity history ကနေ peak/current ယူပြီး calculate_shares() ထဲ ချိတ်ရန်
```

### Strategy F — Scanner ကို S3 (P.R.E.P.A.R.E.) scoring အပြည့်အစုံဖြစ်အောင်

လက်ရှိ score (gap 0.4 + rvol 0.3 + vol 0.3 + sentiment 0.2) မှာ စာအုပ်ရဲ့ အမှတ်အကြီးဆုံး component နှစ်ခု လိုနေတယ် —

```
+ Pattern quality (20 pts)   : 20-bar linear trend R² ≥ 0.6 = "clean/stair-stepper"
                               R² < 0.3 = "messy" → စာအုပ်အတိုင်း လုံးဝ veto
+ Spiking history (10 pts)   : နောက်ဆုံး 60 ရက်အတွင်း ≥2×ATR နေ့ကြီးများခြင်း
                               (စာအုပ် "Past performance and history of spiking")
+ Price position             : 52-week high အနီးနားရောက်နေမှု
Gate: စုစုပေါင်း score ≥ 75 ("Playable") မှ candidates တွေ strategy တွေဆီ ရောက်ရ
```

ဒါက စာအုပ်ရဲ့ "messy pattern တွေကို ဘယ်တန်ဖိုးမှမပေးနဲ့" ဆိုတဲ့ စည်းမျဉ်းကို ကုဒ်အဖြစ် ပြောင်းလိုက်တာပဲ။

### Strategy G — Pyramiding (နောက်ဆုံးအဆင့်မှ)

```
EP = base_price + (step − 1) × m × N      # m = 0.5, N = ထိုအချိန်က ATR
စည်းမျဉ်း: အမြင့်ဆုံး 3–5 risk units၊ တစ်ခုတိုးတိုင်း stop အားလုံးကို အသစ်ပြန်တွက်
သတိ: order_manager မှာ add-to-position support မရှိသေးလို့ အရင်ဆုံး ထည့်ပေးရမယ်
       bot ရဲ့ MAX_POSITION_PCT_OF_EQUITY=20% cap က စာအုပ်ရဲ့ "equity 100% မဖြစ်ရ" သတိပေးချက်ကို
       ကြိုတင်ကာကွယ်ပြီးသား ဖြစ်နေတယ် (စာအုပ်က 5-unit ပြည့်လောက်ရင် 100% ရောက်နိုင်လို့ ဟန့်ခဲ့တယ်)
```

---

## ၅။ မလုပ်သင့် / မလုပ်နိုင်တာတွေ (တန်ဖိုးရှိတဲ့ ရှောင်ကြဉ်မှုစာရင်း)

1. **P&D strategies (IV.5, IV.6, IV.7)** — သင့် universe မှာ promoter pump ဆိုတာ မရှိသလောက်၊ Alpaca က OTC ပေးမထား။ ဒီအခန်းတွေက ဖတ်ရအောင်ဆိုတော့ စိတ်ကူးယဉ်ပေမယ့် bot မှာ နေရာမရှိ။
2. **Position boxing (III.5)** — broker နှစ်ခုကြား technique။ Alpaca account တစ်ခုတည်းနဲ့ မဖြစ်နိုင်။
3. **Level 2 walls (III.2)** — Alpaca data မှာ L2 depth မပါ (ဤ bot နေ့စဉ် အသုံးပြုသည့် feed အရ)။
4. **Trading the spread (III.7)** — bot ရဲ့ 0.8% max-spread gate နဲ့ တိုက်ရိုက်ဆန့်ကျင်တဲ့ အခြေအနေ။
5. **"Formula မှန်ရင် အမြတ်ရမယ်" ဟူသော မျှော်လင့်ချက်** — မဟုတ်ပါ။ စာအုပ်ကိုယ်တိုင်က "90% of traders lose money" လို့ ရေးထားတယ်။ Formula တွေက **risk ကို ထိန်းချုပ်ပေးတယ်**၊ edge ကို မပေးဘူး။ Edge က strategy × universe × execution × validation ပေါင်းလိုက်မှ ထွက်လာတာ။ သင့် bot ရဲ့ ကိုယ်ပိုင် audit မှတ်တမ်း (PF 0.05 / 0.28 နဲ့ strategy ပိတ်ခဲ့တာ) က ဒီအချက်ရဲ့ အကောင်းဆုံး သက်သေပဲ။

---

## ၆။ အကြံပြု Roadmap (အဆင့်လိုက်၊ စိတ်ချရမှုအလိုက်)

| Phase | လုပ်ရမယ့်အရာ | အခက်အခဲ | အန္တရာယ် |
|---|---|---|---|
| **1** (config ပြောင်းရုံ) | • Momentum lane တွေအတွက် MIN_RR_RATIO 1.5 → 2.0 (စာအုပ် R³ standard)<br>• `SIZING_METHOD="atr_adjusted_risk"` နဲ့ NT RMS sizing စမ်း<br>• Half-position exit rule တကယ် fire လုပ်မလုပ် log စစ် | နည်း | နည်း |
| **2** (ကုဒ်အနည်းငယ်) | • Drawdown-adjusted risk unit (Strategy E-②)<br>• Gap-and-Go မှာ R2G + do-not-chase (Strategy D) | အလယ်အလတ် | နည်း — shadow မှာ အရင်စမ်းနိုင် |
| **3** (strategy အသစ် — **shadow lane ချည်း**) | • Supernova Fade Short (A)<br>• Catalyst Dip Buy (B)<br>• Dead Pump Bounce Short (C)<br>• ၂–၄ ပတ် shadow run | အများဆုံး | စာရွက်သားငွေသား မထိ |
| **4** (promote) | • Backtester + validation_lane မှာ PF ≥ 1.3, N ≥ 30 ရတဲ့ strategy တွေကို တကယ့် lane ဖွင့်<br>• Scanner S3 scoring upgrade (F) | — | Governance audit စနစ်အတိုင်းဆက်သွား |
| **5** (နောက်ဆုံး) | • Pyramiding (G) — order flow အသစ်လို | ကြီး | ကြီး |

**Expectancy သင်ခန်းစာ (validation လုပ်တဲ့အခါ အမြဲမှတ်):**
```
Expectancy = (WinRate × AvgWin) − (LossRate × AvgLoss)
ဥပမာ: WR=40%, RR=2.0 (စာအုပ် standard) → E = 0.4×2R − 0.6×1R = +0.2R  per trade
      WR=40%, RR=1.5 (လက်ရှိ bot min) → E = 0.4×1.5R − 0.6×1R = 0.0R  ≈ ရှုံးဖြိုက်ဖြိုက်ဝင်
```
→ ဒါကရော **MIN_RR_RATIO ကို ၂.၀ တင်ဖို့ အကြောင်းပြချက် သင်္ချာအရ တိတိကျကျ** ပဲ။ (တကယ့် win rate က strategy အလိုက် ကွာမယ် — ဒါက illustrative ဥပမာပါ။)

---

## ၇။ ဤစစ်ဆေးမှုရဲ့ ကန့်သတ်ချက်များ (မျက်စိဖွင့် အစီရင်ခံချက်)

- **Static analysis သာ** — PDF ၃၈၉ စာမျက်နှာ အားလုံးကနေ text ထုတ်ယူပြီး formula/pattern/strategy အခန်းအားလုံး ဖတ်၊ strategies zip မှ အဓိက file ၈ ခု အပြည့်ဖတ်၊ config/orchestrator/trailing_stop/order_manager တို့ကို targeted grep လုပ်ထားတယ်။
- **Bot ကို run စစ်မထား** — Alpaca credentials + market hours လိုလို့။ Backtest လည်း မလုပ်ရသေးပါ။ ဒါကော ကုဒ်မရေးသေးတဲ့အတွက် လုံးဝ လိုအပ်တဲ့ အဆင့်မဟုတ်ပေမယ့် — အထက်ပါ strategy အသစ်တွေကို ကိုယ်တိုင်ထည့်ချင်ရင် **အရင် baseline backtest ယူပြီးမှ** လုပ်ဖို့ အကြံပြုတယ်။
- ကုဒ်ပြင်ချက် ဘာမှ ရေးမထည့်ထားပါ — ဒါက သုံးသပ်ချက် report သက်သက်ပါ။ ကုဒ်အသေးအမွှားပြင်ချင်ရင် တောင်းဆိုပါ၊ baseline ယူပြီး အဆင့်ဆင့်လုပ်ပေးမယ်။
