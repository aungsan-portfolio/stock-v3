# "10 Best Penny Stock Concepts & Strategies" (D.S. Assem, 2020) — Daytradebot အတွက် သုံးသပ်ချက်

စာမျက်နှာ ၉၈ မျက်နှာ အပြည့် ဖတ်ပြီး၊ သင့် `stock_engine_pro_v3` ရဲ့ **ယနေ့ (2026-11-11) ကုဒ်အခြေအနေ** နဲ့ တိုက်စစ်ထားတဲ့ သုံးသပ်ချက်။
ဤစာတမ်းက **သုံးသပ်ချက်သာ** — ကုဒ် တစ်လုံးမှ မပြင်ရသေးပါ။ ပြင်သင့်တာ/မပြင်သင့်တာကို ဦးစားပေး အစီအစဉ်နဲ့ တင်ပြထားသည်။

---

## အနှစ်ချုပ် (Summary)

- **ဒီစာအုပ်က OTC sub-penny ($0.0001) ကို ကိုယ်တိုင်လက်ဖြင့် (manual) ရောင်းဝယ်တဲ့ 2020 ခုနှစ် e-book** ဖြစ်တယ်။ Promoter pump, market-maker L2 ဖတ်တာ, ရက်သတ္တပတ်/လ ချီ ကိုင်ထားတာ တွေကို အခြေခံထားတယ်။
- သင့် bot က **Alpaca paper + mega-cap ($5–1000) + intraday** ဖြစ်တဲ့အတွက် စာအုပ်ရဲ့ **~၇၀% က လုံးဝ မသက်ဆိုင်/မဖြစ်နိုင်** (OTC မရ၊ sub-penny မရ၊ L2/MM ဒေတာ မရ)။
- ဒါပေမယ့် **လက်တွေ့ တန်ဖိုးရှိတဲ့ ၄ ချက်** ထွက်လာတယ် — အထူးသဖြင့် **(၁) အမြတ် တစ်ဝက် ဖြတ်ပြီး ကျန်တာ အပြေးလွှတ်တဲ့ စည်းမျဉ်း**၊ **(၂) သတင်း မထွက်ခင် volume ကြိုတင်တက်ခြင်း (pre-load) ကို ငြင်းတဲ့ veto**၊ **(၃) ပြန်ဝင်ခြင်း ကန့်သတ်ချက် (အများစု သင့် bot မှာ ရှိပြီးသား — "win ပြီး chase" ကာကွယ်ချက် တစ်ခုသာ လိုသည်)**၊ **(၄) multi-tranche (အဆင့်လိုက်) exit ladder**။
- **အရေးကြီးဆုံး ကုဒ် တွေ့ရှိချက်**: သင့် `trailing_stop.py:457-459` မှာ `partial_taken / partial_qty / partial_exit_price` ဆိုတဲ့ field ၃ ခု **ရှိပြီးသား ဖြစ်ပေမယ့် repo တစ်ခုလုံးမှာ ဘယ်နေရာကမှ မဖတ်/မရေး** — တနည်းအားဖြင့် စာအုပ်ရဲ့ အဓိက exit rule က **အလုပ်မလုပ်ဘဲ ကုဒ်ထဲ ရှိနေတဲ့ အပိုင်းအစ** ဖြစ်တယ်။ ဒါကို ဖြည့်ဖို့က config တစ်ကြောင်း မဟုတ်ဘဲ **အော်ဒါ lifecycle ပြင်ရမယ့် အလုပ်** ဖြစ်တယ် (အောက် §၅ မှာ အသေးစိတ်)။
- **စာအုပ်မှာ ကိန်းဂဏန်း သက်သေ လုံးဝ မပါ**။ Backtest, win-rate, PF, sample size — တစ်ခုမှ မရှိ။ ရှိတာက အတိတ်ဖြစ်ရပ် ပြောပြချက် ("some ran 4,000%") နဲ့ "၆/၁၀ မှန်ရင် အမြတ်ရတယ်" (p.81) ဆိုတဲ့ heuristic သာ။ ဒါကြောင့် **စာအုပ်ပြောတိုင်း ယုံပြီး တိုက်ရိုက်ထည့်လို့ မရ**၊ shadow lane မှာ စမ်းရမယ်။

---

## ၁။ ဒီစာအုပ်က ဘာလဲ — Universe တိုက်စာ

| | စာအုပ် (2020) | သင့် bot (ယနေ့) |
|---|---|---|
| Tier | Tier 1–4 (NYSE/Nasdaq <$5 → OTC → <$0.01 → $0.0001–0.0009 "triple zero") p.9–11 | — |
| ဈေးနှုန်း | အဓိက **$0.0001–$0.003** (p.48–49) | `SCAN_MIN_PRICE=5.0`, `SCAN_MAX_PRICE=1000` |
| ဈေးကွက် | OTCQB/OTCQX/OTCPink/Grey + promo pump | Alpaca — **OTC လုံးဝ မရ**၊ mega/large cap |
| Edge အရင်းအမြစ် | စျေးကွက် ထိရောက်မှုနည်းမှု + promoter ရဲ့ ရည်ရွယ်ချက် | gap/momentum/mean-reversion + news sentiment |
| ကိုင်ထားချိန် | ရက်/သတ္တဟ/လ (p.29 "few weeks or months") | intraday (entry cutoff 10:30, EOD close) |
| ဒေတာ | L2 quote, market maker အမည်, A/S, RS သမိုင်း | L2 မရ၊ A/S/RS မရ၊ MM မရ |
| အန္တရာယ် | dilution, RS, delisting, pump&dump | liquidity, gap-fade, halt, regime shift |

**နိဂုံး**: စာအုပ်က "penny stock ကို ဘယ်လို ရှာမလဲ" ဆိုတာထက် **"promoter ရဲ့ ထောင်ချောက်ကို ဘယ်လို ဖတ်မလဲ"** ကို သင်ပေးတဲ့ စာအုပ်။ သင့် bot မှာ promoter မရှိလို့ အဲဒီ အခန်း အများစုက မလိုအပ်။ **ဒါပေမယ့် "promoter ရဲ့ အမူအကျင့်" နဲ့ "ရောင်းချမှု စည်းကမ်း" က လွှဲပြောင်းလို့ ရတယ်။**

---

## ၂။ စာအုပ်ထဲက Quantifiable စည်းမျဉ်း အားလုံး (စာမျက်နှာ အညွှန်းနှင့်)

### ၂.၁ Screening စည်းမျဉ်း (p.31, 34–38)

| အချက် | တန်ဖိုး |
|---|---|
| Markets | OTCQB + OTCQX + OTCPink + Grey |
| Security | Common Stock သာ |
| Country | USA + Canada |
| Price | **$0.0001 – $0.0002** |
| 10d/90d avg volume | 25% / 25% (dial အပြည့်ဘယ်) |
| Authorized Shares | **≤ 3,000,000,000** (ကျော်ရင် ဖျက်) (p.34) |
| Reverse split | **၃ နှစ်အတွင်း ရှိရင် ဖျက်** (p.35) |
| Chart | ၃–၆ လ ငြိမ်၊ $0.0001–$0.0002 အတွင်း သာ လှုပ်ရှား (p.37) |
| အဆင့်သတ်မှတ် | Great / Good / Decent / Ok Buy (p.38) |

### ၂.၂ အရည်အသွေး စည်းမျဉ်း ၅ ချက် (p.40–50)

1. ကိုယ်တိုင် DD လုပ် (ကုမ္ပဏီ site, filing, share structure, chart) — p.41–44
2. **Diluted stock ရှောင်** — authorized shares ဖောင်းနေတာ မဝယ်ရ — p.44–47
3. ဈေးနှုန်း band: **$0.0001–$0.003** ကို အကောင်းဆုံး — p.48–49
4. **Catalyst** (သတင်း/funding/partnership/management change) မရှိရင် မဝယ်ရ — p.49–50
5. **Volume မရှိရင် လုံးဝ မဝယ်ရ** ("no volume → do nothing") — p.50

### ၂.၃ Fundamental (p.56–57)

- P/S ratio **≤ 2** ကောင်း (နည်းလေ ကောင်းလေ)
- Current ratio **> 1.0** (ပိုမြင့်လေ ကောင်းလေ)
- "Debt ratio" = assets / liabilities **≥ 2.0**

### ၂.၄ Technical (p.60–67)

- Pattern ၃ မျိုးသာ အသုံးဝင်: **bottoming out / topping out / candlestick**
- Share structure (အထက်ပါအတိုင်း)
- Volume direction (buyer က ASK ကို ထိုးနေတာ vs seller က BID ကို ထိုးနေတာ)
- **Support/Resistance** = BID/ASK ပေါ် MM အစုအဝေး (ဝယ်သူ အများဆုံး ဈေး = support, ရောင်းသူ အများဆုံး ဈေး = resistance) — p.63–65
- RS သမိုင်း — ၃ နှစ်အတွင်း မရှိရ

### ၂.၅ Alert/Pump ဖတ်နည်း (p.71–75, 77–81)

| အချက် | တန်ဖိုး / စည်းမျဉ်း |
|---|---|
| ဆုံးဖြတ်ချိန် | မိနစ် အနည်းငယ်သာ |
| Entry | ASK ထက် **၁–၂ tick မြင့်တဲ့ ဈေး** (fill ရဖို့) — p.72 |
| Pre-load စစ် | သတင်း မတိုင်ခင် **$0.0007–$0.0012** မှာ ဝယ်ထားရင် → **မဝယ်ရ** (၁၀၀% အမြတ် ရပြီးသား က ချက်ချင်း ရောင်းမယ်) — p.73–74 |
| Dilution MM | **CDEL / VFIN / VNDM** က ASK ပေါ် ရှိနေရင် → ရှောင် — p.74, 80–81 |
| Catalyst စစ် | သတင်း ကို အခြားရင်းမြစ်နဲ့ တိုက်စစ်ရ |
| Pump အဆင့် | slow loading (ရက်/သတ္တဟ) → pump (email/social) → dump (BID ကို ထုချေ) |

### ၂.၆ Buy/Sell အချိန် (p.83–86, 92–96)

| စည်းမျဉ်း | အသေးစိတ် |
|---|---|
| **The 100% Rule** | **+100% ရောက်ရင် ရှယ်ယာ ၅၀% ရောင်း** → မူလရင်းနှီးငွေ ပြန်ရ → ကျန် ၅၀% ကို "emotion မထားဘဲ" လွှတ်ထား — p.85 |
| Take gains | ရောင်းပြီးနောက် ဆက်တက်သွားရင် **ပြန်မဝယ်ရ** — p.85–86 |
| Leave it all in | **မလုပ်ရ** (author ကိုယ်တိုင် ဆန့်ကျင်) — p.86 |
| Multi-tranche | ရှယ်ယာ ကို **အဆင့် ၃ ဆင့်** ခွဲရောင်း (ဥပမာ 3M@.0034, 3M@.0039, 4M@.0045) — p.94 |
| Stop-limit | ဈေး မှားသွားရင် ကာကွယ်ဖို့ (ဒါပေမယ့် အောက်ပါ အမှားကို ကြည့်) |
| Author ရဲ့ ကိုယ်ပိုင်နည်း | alert ထားပြီး → အဲဒီထက် မြင့်တဲ့ stop-limit → alert လာရင် ပြန်စစ်/ပြင် — p.95 |

---

## ၃။ စာအုပ်ရဲ့ အားနည်းချက် ၃ ချက် (မကိုးကားရ)

1. **p.94 — Stop-limit ကို မှားရှင်းထားတယ်။** ရောင်းရန် stop-limit (stop $0.0034 / limit $0.0040) ကို ဈေးကျနေတဲ့ အခြေအနေမှာ ထားရင် trigger ဖြစ်ပြီးနောက် $0.0040 အောက် ရောက်နေလို့ **fill မဖြစ်ဘဲ** ကျော်သွားနိုင်တယ်။ Author က "stop order will execute at $0.0034" လို့ ဆိုတာ **stop-market** အတွက်သာ မှန်တယ်။
2. **p.57 — "Debt ratio ≥ 2.0" ဆိုတာ assets ÷ liabilities** ဖြစ်တယ်။ အဲဒါက debt ratio မဟုတ်၊ **equity multiplier ရဲ့ အပြန်အလှန်** (liabilities/assets) ဖြစ်တယ်။ စာအုပ်ထဲ formula အမည် နဲ့ တွက်နည်း မကိုက်။
3. **p.30 — "မြှား ၁ ချက် တက် = ၁၀၀% အမြတ်"** က **$0.0001 base** မှာသာ မှန်တယ် (tick ၄ လုံး ရှိလို့)။ Base ပြောင်းရင် မမှန်။ Author က ဒါကို ယေဘုယျ သဘောအဖြစ် တင်ပြတယ်။

> **အရေးကြီး**: ဒီအမှားတွေက စာအုပ်ကို တန်ဖိုးမဲ့ မဖြစ်စေဘူး — ဒါပေမယ့် **"စာအုပ်ပြောတာ မှန်တယ် ဆိုတဲ့ ယူဆချက်နဲ့ ကုဒ်ထဲ မထည့်ရ"** ဆိုတာကို သက်သေပြတယ်။

---

## ၄။ သင့် Bot ရဲ့ လက်ရှိ အခြေအနေ (ယနေ့ ကုဒ်မှ တိုက်ရိုက်ဖတ်ချက်)

### ၄.၁ Exit ပိုင်း

| အချက် | တန်ဖိုး | နေရာ |
|---|---|---|
| Fixed TP (global) | `TAKE_PROFIT_PCT = 0.015` (+1.5%) | `config.py:675` |
| Regime TP (ATR) | TRENDING 2.0 / SIDEWAYS **0.9** / VOLATILE 2.5 / TRANSITIONING 1.5 | `config.py:634–662` |
| Stop (daytrade) | `DAYTRADE_ATR_STOP_MULTIPLE = 1.25` | `config.py:1327` |
| Trailing | `TRAILING_STOP_ATR_MULTIPLE = 1.5` | `config.py:1247` |
| Breakeven lock | ရှိ (`+1.0 ATR` မှာ entry သို့ lock) | `config.py:1207–1209` |
| RR လက်ခံ | `MIN_RR_RATIO = 1.5`, target default 2.0, ceiling 5.0 | `config.py:1172, 1265, 1019` |
| **Partial (တစ်ဝက်ရောင်း)** | **မရှိ — field ၃ ခု သေနေတယ်** | `trailing_stop.py:457–459` |
| Bracket | entry+stop+TP **တစ်ခုတည်း** (OCO တစ်စုံ) | `alpaca_bridge.py:5184, 5197` |
| Swing lane မှာ ရှိပြီး | `calculate_swing_exit_lots(initial_shares, target_weight=0.50)` — 50/50 ခွဲတဲ့ function အလုပ်လုပ်နေ | `strategies/swing_sizing.py:138–183` |

⚑ **သတိထားရမည့် ကွာဟမှု ၂ ခု** (သီးခြား စစ်ရန်၊ ကျွန်ုပ် အတည်မပြုနိုင်သေး) —
- `SIDEWAYS` ရဲ့ `tp_atr_mult = 0.9` နဲ့ stop `1.25 ATR` ကို တွဲကြည့်ရင် **0.72R** သာ ရမယ် — `MIN_RR_RATIO=1.5` နဲ့ ဆန့်ကျင်နေတယ်။ (MR က VWAP ကို target အဖြစ် ကိုယ်တိုင် ပေးတာမို့ `tp_atr_mult` က အဲဒီ lane မှာ မသက်ဆိုင်နိုင် — runtime မှာ အတည်ပြုရမယ်။)
- `MAX_RISK_PER_TRADE_PCT = 0.3` (`config.py:1215`) ကို `alpaca_bridge.py:8733` မှာ **fraction** အဖြစ် (equity × 0.3) သုံးတယ် → $100k မှာ $30,000 risk budget ဖြစ်ပြီး၊ `MAX_RISK_PER_TRADE_DOLLARS = 50` (`config.py:1018`) က ဖြတ်ချလိုက်တယ်။ ရလဒ်က **R = $50 အတိအကျ** — equity နဲ့ အချိုးကျ မဟုတ်။ §၅ ရဲ့ ဥပမာ တွက်ချက်မှုကို ဒါက အကျိုးသက်ရောက်တယ်။

### ၄.၂ Scanner/Lane (လက်ရှိ)

```
SCAN_MIN_PRICE=5.0  SCAN_MAX_PRICE=1000  SCAN_MIN_AVG_DAILY_VOLUME=1,000,000
SCAN_MIN_FLOAT_SHARES=10,000,000   SCAN_MIN_GAP_PCT=1.0  SCAN_MAX_GAP_PCT=15.0
MAX_OPEN_POSITIONS=7   MAX_DAILY_TRADES=100   MAX_DAILY_LOSS=$300
MAX_DAILY_COOLDOWN_CYCLES=3   MAX_POSITION_SIZE_DOLLARS=$4,000
ဖွင့်ထား: GAP_AND_GO (conf 0.55, risk 1.0%, cutoff 10:30), CANDLESTICK (0.40, 0.5%), MEAN_REVERSION (0.50, 1.0%, SIDEWAYS သာ)
ပိတ်ထား: VWAP_BOUNCE (PF 0.05, N=65), MOMENTUM_SCALP (PF 0.28, N=32) — Governance Audit 2026-09-26
```

---

## ၅။ လွှဲပြောင်း အသုံးချလို့ ရတဲ့ ၄ ချက် (ကုဒ်နှင့် တွဲပြီး)

### T1 — The 100% Rule → **Scale-out + Runner** (တန်ဖိုး အမြင့်ဆုံး၊ ဒါပေမယ့် အခက်ဆုံး)

**စာအုပ်**: +100% မှာ ၅၀% ရောင်း၊ ကျန် ၅၀% ကို trail လွှတ် (p.85, 94)။

**သင့် bot အတွက် ဘာသာပြန်**: ရှယ်ယာ ၅၀% ကို **+1.0R** (stop အကွာအဝေး တစ်ဆ) မှာ ရောင်း → stop ကို breakeven+0.1 ATR သို့ တင်ပြီး → ကျန် ၅၀% ကို `TRAILING_STOP_ATR_MULTIPLE=1.5` နဲ့ အပြေးလွှတ်။

**အမှန်အတိုင်း ပြောရရင် — ဒါက config တစ်ကြောင်း မဟုတ်ဘူး**:
- `partial_taken/partial_qty/partial_exit_price` က `trailing_stop.py:457–459` မှာ **ကြေညာထားရုံသာ**။ repo တစ်ခုလုံး grep ရလဒ်: ဘယ်နေရာကမှ မရေး/မဖတ် → **သေနေတဲ့ field**။
- `alpaca_bridge.py:5197 _place_open_bracket()` က entry+stop+TP ကို **OCO တစ်စုံ** အဖြစ် တင်တယ်။ တစ်ဝက် ရောင်းချင်ရင် **stop leg ကို cancel → ရှယ်ယာ အသစ် အရေအတွက်နဲ့ ပြန် replace** လုပ်ရမယ်။ အဲဒါက `order_manager.py` ရဲ့ idempotency/reconciliation လမ်းကြောင်းကို ထိမယ် — **ဒီ bot မှာ အန္တရာယ် အမြင့်ဆုံး ပြင်ဆင်မှု အမျိုးအစား**။
- ကံကောင်းတာက **ခွဲတဲ့ logic က swing lane မှာ ရှိပြီးသား** — `calculate_swing_exit_lots()` (`swing_sizing.py:138–183`) က integer rounding နဲ့ runner ≥ 1 share ကို ကာကွယ်ထားတယ်။ ဒီ function ကို daytrade ဘက်ကို ယူလာလို့ ရတယ်။

**အစားထိုး ဈေးပေါတဲ့ စမ်းသပ်နည်း (အကြံပြု ပထမဆင့်)**: order plumbing မထိဘဲ **"အမြတ် ပိုလွှတ်" ရဲ့ တစ်ဝက်ကို** စမ်းလို့ရတယ် — TRENDING texture ရဲ့ `tp_atr_mult` ကို 2.0 → 2.5/3.0 သို့ တင်ပြီး strategy backtester/shadow မှာ PF ကို တိုက်စာ။ ရလဒ် မကောင်းရင် **config တစ်ကြောင်း ပြန်လှည့်ရုံ**။

**သင်္ချာ သတိ**: `MIN_RR_RATIO=1.5` နဲ့ TP 2R မှာ တစ်ဝက်ကို 1R မှာ ဖြတ်ရင် အမြတ် တစ်ခုရဲ့ ပျမ်းမျှ R က **1.5R → ~1.0R** ကို ကျမယ်။ အဲဒါကို **win-rate တက်မှ** ပြန်ကာမိမယ်။ ဒါကြောင့် ဒီစည်းမျဉ်းကို "ကောင်းတယ်" လို့ ယူဆပြီး မထည့်ရ — **shadow မှာ N≥30, PF≥1.3 ရမှ** ထည့်ရမယ်။ (စာအုပ်မှာ ဒီအတွက် ကိန်းဂဏန်း မရှိ။)

### T2 — "ရောင်းပြီး ဆက်တက်ရင် ပြန်မဝယ်ရ" → **Anti-chase re-entry guard**

**စာအုပ်** (p.85–86): ကိုယ့် exit ဈေးကို ကျော်တက်သွားရင် **ပြန်မဝယ်ရ** (emotion ကြောင့်)။

**သင့် bot မှာ ရှိပြီးသား** (ဤစာတမ်း ပထမမူကြမ်းမှာ ကျွန်ုပ် "မရှိ" လို့ မှားယွင်းစွာ ရေးခဲ့တယ် — ကုဒ် ပြန်စစ်ပြီးနောက် ပြင်လိုက်သည်):
- `REENTRY_COOLDOWN_MINUTES = 45` — **ဆုံးရှုံးပြီးနောက်** ၄၅ မိနစ် ပြန်မဝင်ရ (`intraday_risk.py:398–406`)
- `MAX_SYMBOL_CONSECUTIVE_LOSSES = 2` — symbol တစ်ခု ၂ ခါ ဆက်တိုက် ရှုံးရင် ပိတ် (`intraday_risk.py:390–394`)
- `MAX_DAILY_COOLDOWN_CYCLES = 3` (`config.py:1182`)

**ဒါပေမယ့် စာအုပ်ရဲ့ စည်းမျဉ်း အတိအကျ မဟုတ်သေး** — အထက်ပါ ၂ ခုက **ရှုံးမှ** အလုပ်လုပ်တယ်။ စာအုပ်က **အမြတ်ရပြီး ဈေး ဆက်တက်သွားရင် ပြန်မဝယ်ရ** လို့ ဆိုတယ် (p.85–86)။ လက်ရှိ bot မှာ အဲဒီ အခြေအနေ (win ပြီးနောက် chase) ကို ကာကွယ်တာ မရှိပါ။

**အကြံပြု စည်းမျဉ်း** (အလွယ်၊ အန္တရာယ်နည်း၊ ကုဒ် ~၁၅ လိုင်း):
```
REENTRY_BLOCK_IF_ABOVE_LAST_EXIT_PCT = 0.02   # ယနေ့ same symbol: exit ဈေးထက် 2% ကျော်တက်ရင် ပြန်မဝယ်
# သက်ရောက်မှု: ယနေ့ ဝင်ပြီး ရောင်းချိန် အမြတ်ရခဲ့တဲ့ symbol ကိုသာ
```
နေရာ: `intraday_risk.py` ရဲ့ re-entry စစ်တဲ့ block ထဲ (လက်ရှိ loss-based cooldown ရှိပြီးသား နေရာတွင် ထပ်တိုး)။ ပြန်ဝင်ရင် ဈေး ပိုမြင့်တဲ့ နေရာမှ ဝင်ရတာကို ဖြတ်တယ် — swing/live fund ရဲ့ အတွေ့အကြုံ အများဆုံး leak ဖြစ်တယ်။

### T3 — "Pre-load စစ်ဆေးချက်" → **သတင်း မတိုင်ခင် volume ကြိုတင်တက်ခြင်း veto**

**စာအုပ်** (p.73–74): alert မတိုင်ခင် ၄၀–၇၀% နိမ့်တဲ့ ဈေးမှာ ဝယ်ထားရင် → မဝယ်ရ။

**ဘာသာပြန်**: သင့် bot က news sentiment ကို သုံးတယ် (`scanner/news_sentiment.py`, weight 0.2)။ ဒါပေမယ့် **"သတင်း မထွက်ခင် ၃၀ မိနစ်အတွင်း volume က ပုံမှန် ဘယ်လောက် မြင့်နေသလဲ"** ကို မစစ်ဘူး။ အဲဒါက တကယ့် front-running ရဲ့ လက်ဗွေ ဖြစ်တယ်။

**အကြံပြု စည်းမျဉ်း**:
```
PRE_NEWS_WINDOW_MIN = 30
PRE_NEWS_VOL_SPIKE_X = 2.0        # window volume / 20-day same-window avg
→ spike > 2.0x ဖြစ်ရင် confidence -0.15 (သို့) veto
```
ဒါက mega-cap မှာလည်း အလုပ်ဖြစ်တယ် (institutional front-run, index rebalance leak, options flow ကြောင့်)။ **ကုဒ် ~၃၀ လိုင်း၊ order flow မထိ** — အလွယ်ဆုံး အတန်ဖိုးရှိဆုံး ထပ်တိုးချက်။

### T4 — Multi-tranche ladder → **TP ကို အဆင့် ၂–၃ ဆင့် ခွဲ**

**စာအုပ်** (p.94): တစ်ဈေးတည်း မရောင်းဘဲ အဆင့်ခွဲ (3M/3M/4M) ရောင်း။

**သင့် bot**: လက်ရှိ TP တစ်ခုတည်း။ T1 ရဲ့ order plumbing နဲ့ **တူညီတဲ့ အလုပ်** ဖြစ်တယ် (bracket ခွဲရမယ်)။ ဒါကြောင့် T1 ပြီးမှသာ လုပ်သင့်တယ် — နှစ်ခုကို ခွဲမလုပ်ပါနဲ့။

---

## ၆။ လုံးဝ မလွှဲပြောင်းရ / မလုပ်ရမည့် စာရင်း

| စာအုပ်ထဲက | ဘာကြောင့် မလုပ်ရ |
|---|---|
| OTC/sub-penny ($0.0001) ကို ရှာတာ | Alpaca က OTC မပေး။ သင့် universe က $5+ ဖြစ်ပြီးသား |
| Pump & dump ကို ပါဝင်တာ | ဥပဒေရေးရာ + သင့် bot မှာ promoter feed မရှိ |
| **Averaging down** (p.13) | ဆုံးရှုံးနေတဲ့ position ကို ထပ်ဝယ်တာ။ သင့် bot မှာ **လုံးဝ မရှိ** (repo grep ရလဒ် သုည) — ဒါကို **ဆက်လက် မထည့်ရ** |
| "Leave it all in" (p.86) | author ကိုယ်တိုင် ဆန့်ကျင် |
| ရက်/သတ္တဟ/လ ကိုင်ထားတာ | daytrade lane မဟုတ်၊ swing lane ရဲ့ ကိစ္စ |
| L2/market-maker ဖတ်တာ | Alpaca မှာ L2/MM ဒေတာ မရ |
| A/S, reverse-split သမိုင်း စစ်တာ | Alpaca/သင့် data provider မှာ မရ (float သာ ရ) |
| Alert/promo လိုက်တာ | သင့် bot မှာ alert source မရှိ + chase က ရှုံးတဲ့ အမူအကျင့် |
| Candlestick pattern အသစ် ထပ်ထည့်တာ | `candlestick_strategy.py` ရှိပြီးသား — ထပ်ထည့်ရင် ထပ်နေမယ် |

---

## ၇။ ဦးစားပေး Roadmap (အန္တရာယ် နည်းမှ များသို့)

| # | အလုပ် | ပြင်ရမည့် နေရာ | အတိုင်းအတာ | အတည်ပြုနည်း |
|---|---|---|---|---|
| **P1** | TP ကို ဈေးကွက် texture အလိုက် A/B (2.0 vs 2.5 vs 3.0 ATR) | `config.py:634–662` (config သာ) | ~၅ မိနစ် | strategy backtester/shadow, N≥30, PF≥1.3, drawdown မဆိုးလာ |
| **P2** | Anti-chase re-entry guard (T2 — win ပြီးနောက် ဈေးကျော်တက်ရင် ပြန်မဝယ်) | `intraday_risk.py` (ရှိပြီးသား re-entry block ထဲ) | ~၁၅ လိုင်း | shadow မှာ ၂ ပတ်၊ "win ပြီး chase" trade အရေအတွက် သုည ဖြစ်ရ၊ အခြား lane ရဲ့ N မကျရ |
| **P3** | Pre-news volume veto (T3) | `scanner/premarket_scanner.py` + `news_sentiment.py` | ~၃၀ လိုင်း | veto ခံ trade တွေရဲ့ PF က ခံမခံတာထက် နိမ့်ရမယ် (မဟုတ်ရင် veto မှား) |
| **P4** | Scale-out 50% @+1R + runner (T1) | `trailing_stop.py` + `order_manager.py` + `alpaca_bridge._place_open_bracket` | ကြီး (order lifecycle) | **shadow lane သာ** — bracket cancel/replace ကို replay test နဲ့ အရင် စမ်းရ |
| **P5** | Exit ladder 2–3 ဆင့် (T4) | P4 ပြီးမှ | ကြီး | P4 ရလဒ် ကောင်းမှ |
| **P6** | "Sleeper" ကို mega-cap ဘာသာပြန်: **range compression + relvol နိမ့်** screen (MEAN_REVERSION shadow variant) | `strategies/shadow/mean_reversion_shadow.py` | အလယ်အလတ် | shadow, N≥30 |

**အစီအစဉ် သတိပေးချက်**: P1 က အလွယ်ဆုံးမို့ အရင်လုပ်ပါ။ P4/P5 က **အော်ဒါ ထိန်းချုပ်မှု ကို ပြင်တာ** ဖြစ်လို့ `order_manager.py` (144KB) ရဲ့ reconciliation ကို မထိခိုက်စေဖို့ replay test မရှိဘဲ live lane မှာ မထည့်ရ။ သင့် bot ကိုယ်တိုင် VWAP_BOUNCE/MOMENTUM_SCALP ကို ပိတ်ခဲ့ရတဲ့ သမိုင်း ရှိတယ် — **shadow မှာ သက်သေမပြဘဲ ထည့်တာ မလုပ်ရ**။

---

## ၈။ တန်ဖိုးရှိတဲ့ စိတ်ကူး ၁ ခု (ကုဒ် မလိုသေးပေမယ့် စဉ်းစားသင့်)

စာအုပ်ရဲ့ **"sleeper stock"** အယူအဆ (၃–၆ လ ငြိမ်နေပြီး ဘယ်သူမှ မကြည့်တဲ့ ကောင်) ကို သင့် universe မှာ **တိုက်ရိုက် ပြောင်းပြန်** အသုံးချလို့ ရတယ်:

> ဈေးကွက် ငြိမ်နေတဲ့ (ATR percentile နိမ့်၊ relvol < 0.8၊ ၅ ရက် range ကျဉ်း) အမည် တစ်ခုက **gap/breakout ဖြစ်တဲ့နေ့** မှာ အရှိန်က ပိုပြင်းတယ်။

ဒါက သင့် `SCAN_MIN_GAP_PCT=1.0` ကို "gap ရှိတယ်" ဆိုတာထက် **"compression ပြီးမှ gap"** ဆိုတဲ့ အဆင့် တင်လိုက်တာ ဖြစ်တယ်။ MEAN_REVERSION shadow lane မှာ စမ်းသင့်တဲ့ ကောင်တယ် (P6)။

---

## ၉။ ကန့်သတ်ချက်များ (မျက်စိဖွင့် အစီရင်ခံချက်)

- **ကုဒ် တစ်လုံး မပြင်ရသေးပါ။** ဤစာတမ်းက သုံးသပ်ချက်သာ။
- **Backtest/forward test တစ်ခုမှ မ run ရသေးပါ။** P1–P6 ရဲ့ မည်သည့် ကိန်းဂဏန်း (PF, N, drawdown) မှ ကျွန်ုပ် တွက်ပြထားတာ မဟုတ်ပါ — အားလုံး **စစ်ရမည့် အဆိုပြုချက်** သာ။
- ကုဒ် အခြေအနေ ဖော်ပြချက်များက **static ဖတ်ခြင်း** ဖြစ်တယ် (`config.py`, `trailing_stop.py`, `swing_sizing.py`, `alpaca_bridge.py`, `gap_strategy.py`, `mean_reversion.py`)။ Bot ကို run ပြီး အပြုအမူ မတိုင်းတာရသေးပါ။
- §၄.၁ ရဲ့ `tp_atr_mult` နဲ့ `MAX_RISK_PER_TRADE_PCT` ကွာဟမှု ၂ ခုက **runtime မှာ အတည်ပြုရမည်** — ကုဒ်ဖတ်ရုံနဲ့ အပြီးသတ် မပြောနိုင်ပါ။
- စာအုပ်ရဲ့ စည်းမျဉ်းများကို စာမျက်နှာ အတိအကျ ကိုးကားထားတယ်။ စာအုပ်မှာ **ကိန်းဂဏန်း သက်သေ (win rate, PF, backtest) လုံးဝ မပါ** ဆိုတာ ကိုယ်တိုင် စစ်ပြီး။
- ဒီစာအုပ်က 2020 ခုနှစ်၊ OTC ဈေးကွက် အခြေအနေ။ 2026 မှာ OTC အခြေအနေ ပြောင်းသွားနိုင်တယ် — ဒါပေမယ့် သင့် bot က OTC မကိုင်တာမို့ သက်ရောက်မှု မရှိ။
