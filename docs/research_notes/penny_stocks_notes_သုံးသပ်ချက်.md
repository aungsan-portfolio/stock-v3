# Penny-Stocks.pdf (မှတ်စုများ) — Daytradebot အတွက် သုံးသပ်ချက်

**စစ်ဆေးသည့်ရက်:** 2026-11-11
**Source:** 228636749-Penny-Stocks.pdf — စာမျက်နှာ ၁၆၊ text အပြည့်ထုတ်ယူဖတ်ရှုပြီး
**ရည်ရွယ်ချက်:** အရင် report ([daytradebot_formula_သုံးသပ်ချက်.md](daytradebot_formula_သုံးသပ်ချက်.md)) နဲ့ တွဲပြီး — ဒီမှတ်စုထဲက ဘာတွေကို bot မှာ အသုံးချလို့ရမလဲ

---

## ၁။ ဒီ PDF က ဘာလဲ — မရောင်းဘဲ အရင်ဆုံး သိရမည့်အချက်

ဒါက **စာအုပ်မဟုတ်ဘူး** — တစ်ယောက်ယောက်ရဲ့ ကိုယ်ရေးသုတေသနမှတ်စုများ (raw notes dump) ပါ။ ပါတာတွေက —

- Tim Sykes, Superman (Paul Scolardi), Tim Grittani, Modern Rock, Nathan Michaud တို့ရဲ့ နည်းလမ်းများအကြောင်း ကောက်နုတ်ချက်များ
- Pump & dump ဖွဲ့စည်းပုံ (၃ အဆင့်) နဲ့ promoter အကြောင်း အသေးစိတ်
- OTC/Pink Sheets စနစ်ပိုင်းဆိုင်ရာ အခြေခံသဘောတရားများ
- ဝက်ဆိုက်လင့်ခ်တွေ၊ ကြော်ငြာတွေ ရောထားတာ

**Source အရည်အသွေး သတိပေးချက် (အရင်စာအုပ်ထက် နိမ့်တယ်):**

| ပြဿနာ | အထောက်အထား |
|---|---|
| စာလုံးမှားတွေ၊ အစီအစဉ်မဲ့ ရေးသားမှု | တစ်တွေလုံး ("tim skyes", "scc filings", "punped") |
| ပျက်သွားတဲ့ service တွေ | SureTrader (2018 ဝန်းကျင်မှာ ပိတ်သွားပြီး)၊ pennypumpfinder စသည် |
| Affiliate/ကြော်ငြာလင့်ခ်တွေ ရောနေတယ် | profit.ly offers, stockpromoters.com စသည် |
| **Warren Buffett quote အတု** | "made his wealth from risky penny stocks..." — သရောင်းမှုသက်သက် (စာရေးသူနာမည် "Kent Baleevit" = *can't believe it*)။ **လုံးဝမယုံရ၊ မကိုးကားရ** |
| ဒါပေမယ့် တန်ဖိုးရှိတဲ့ အပိုင်း | Sykes ရဲ့ interview စကားလုံး **အတိအကျ** တွေ (risk-reward, position sizing) နဲ့ quantifiable စည်းမျဉ်းအချို့ — ဒီတွေကတော့ တကယ့် trader အသံတွေဖြစ်လို့ ကိုးကားစရ် တန်တယ် |

နောက်တစ်ခု — Nathan Michaud ရဲ့ SEC settlement အကြောင်း မှတ်ထားတာလည်း ပါတယ် (Asia Global pump & dump 2006–07 အတွက်၊ 2009 မှာ တရားဝင်စွဲ၊ နောက်ပိုင်း settle)။ "Guru" ဆိုတာတွေလည်း သမိုင်းကြောင်း အားလုံး ရှင်းတာ မဟုတ်ဘူးဆိုတဲ့ သက်သေပဲ။

---

## ၂။ ထဲမှာပါတဲ့ Quantifiable စည်းမျဉ်းများ အားလုံး

| # | စည်းမျဉ်း | တန်ဖိုး / မူလစကား (နေရာ) | Bot အတွက် အခြေအနေ |
|---|---|---|---|
| 1 | **R:R ပန်းတိုင် 3:1–5:1** | "I aim for 3:1 or 4:1, but not 1:1 or 2:1" — $3 စတော့မှာ $1 upside ဆို stop ကို 20 cent ထားတယ် → 5:1 (p.2) | 🟡 Bot MIN_RR=1.5 — ဒီမှတ်စုက **အရင် report ရဲ့ "RR ၂.၀ တင်ဖို့" အကြံကို ပိုတောင် အားပေးတယ်** (3:1+ ထိ စမ်းစရာ) |
| 2 | **Stop ကို ကျပ်ပြီး R:R ထိန်းတာ** | "$1 စတော့မှာ 50-cent upside (2:1) ဆို mental stop ကို 10 cent ထားတယ် — risk-reward ပိုကောင်းလို့" (p.2) | 🟡 Bot က structural stop + ATR floor သုံးတယ် (ပိုတိတ်ကျ)။ Sykes နည်းက "stop ကို ကျစေပြီး R:R ဆွဲတင်တာ" — bot မှာ noise ထဲ stop ရောက်သွားနိုင်လို့ ATR floor က မှန်တယ်။ သင်ခန်းစာ: RR မပြည့်ရင် trade ကိုပဲ ပယ်ဖို့ (bot လုပ်နေတဲ့အတိုင်း) |
| 3 | **Position size ≤ နေ့စား volume ၏ 10%** | "My rule now is not to trade more than 10% of the stock's daily volume" (p.2) | 🟢 Bot universe (ADV ≥ 1M shares) မှာ $4k position က 100x ကျော်သေးတယ် — **non-binding**။ Universe ကျယ်လာရင် ထည့်သင့်တဲ့ defensive guard |
| 4 | **Liquidity အနိမ့်ဆုံး** | ဈေး > $0.50၊ volume > 100,000 shares/ရက် (p.1) | ✅ Bot ပိုတင်းကျပ်တယ် ($5+, ADV 1M+) — အတည်ပြုချက်သက်သက် |
| 5 | **Buy setup: earnings breakout / 52-week high breakout + volume ≥ 250k** | "I love buying penny stocks when they have good earnings, or when they are breaking out to 52-week highs on volume that is at least a quarter million shares a day" (p.2) | ❌ **Bot မှာ 52w-high breakout detector မရှိ** — ဒါက ဒီမှတ်စုရဲ့ အသုံးဝင်ဆုံး feature အသစ် (အောက်မှာ အသေးစိတ်) |
| 6 | **၁၅ မိနစ်အတွင်း sharp spike = မတည်တံ့နိုင်** | "Sharp spike made in 15 minutes [this is unsustainable]" — "parabolic relative to the prior price action, 9/10 times is not sustainable" (Michaud, p.9) | ❌ Bot မှာ spike-speed trigger မရှိ — **အရင် report က Strategy A (Supernova Fade Short) အတွက် အတိအကျ trigger တစ်ခု ဖြစ်လာတယ်** |
| 7 | **Panic အောက်ဆုံးအချက်: Bollinger အောက်ဘယ် + Slow Stochastic < 10 တစ်ပြိုင်တည်း** | "Panic is made when bottom band of bollingers and slow stochastics below 10 at the same time" (p.11) | 🟡 Bot MEAN_REVERSION မှာ BB-hug layer ရှိပြီးသား၊ **stochastic layer မရှိ** — MR shadow variant အဖြစ် ထည့်စမ်းလို့ရတယ် |
| 8 | **100% တက်သွားပြီး စတော့ မဝယ်ရ** | "don't buy the stock when it immediately rammed up 100%" (p.11) | ✅ Bot မှာ overextension veto (1.25×ATR above EMA9) ရှိပြီး — အတည်ပြုချက် |
| 9 | **Spike ကြီးထဲမှာ ရှော့ — full size မစ၊ pullback/collapse ထဲ cover** | "shorting into big spikes, don't start full size... cover into pullback or full blown collapse" (p.5) | 🟡 သဘောတရားအရ Strategy A နဲ့ ကိုက်တယ် — "don't start full size" က scaling-in ဖြစ်လို့ နောက်ကျမှ (pyramiding အဆင့်) |
| 10 | **Pullback ထဲမှာ အမြတ်တစ်စိတ်တစ်ပိုင်း ရောင်း** | "pay yourself into pullbacks" (p.6) | ✅ Bot မှာ partial-exit state + breakeven lock ရှိပြီး |
| 11 | **ညအိပ်ခြင်း = လောင်းကစား** | "Holding overnite can be a gamble" (p.5) | ✅ Bot က EOD close ချုပ်တဲ့ daytrade-only — အတည်ပြုချက် |
| 12 | **Earnings calendar သိထားဖို့ + sympathy companies** | "know when stocks are due to report", "know sympathy companies that reported strong earnings" (Superman rules, p.1) | 🟡 Bot မှာ earnings-calendar feature မရှိ — sentiment scanner ရှိပေမယ့် ရက်ပိုင်းအကြို အလားအလာ မစစ်ဘူး။ sector_rotation_monitor က sympathy ဘက် တစ်စိတ်တစ်ပိုင်း cover တယ် |
| 13 | **Fundamental အမြန်စစ်နည်း** | P/B, P/S, growth rate, လစဉ်တက်နေတဲ့ ကုမ္ပဏီ (O'Neil style), long-term debt မရှိ၊ ဘဏ်မှာ ≥ $250k (p.11) | 🟡 Day-trade bot အတွက် အရေးမကြီးပေမယ့် scanner quality-score ထဲ သွင်းလို့ရတယ် (fundamentals data source အသစ် လိုမယ်) |
| 14 | **Pump ၃ အဆင့် ဖွဲ့စည်းပုံ** | Setup (volume မရှိသေး) → Pump (၂–၃ ဆတက်၊ volume ပေါက်) → End (shakeout၊ flat၊ အန္တရာယ်အများဆုံး) (p.7–8) | 🟡 သဘောအရ အရင် report ရဲ့ Supernova/Cliff-dive pattern နဲ့ ထပ်တယ် — ဒါပေမယ့် promoter universe မရှိလို့ bot မှာ တိုက်ရိုက်မသုံးနိုင် |
| 15 | **Illiquid ဈေးကွက်မှာ limit order သာ သုံးရ** | Pink Sheets spread 10–25% ထိ (p.15) | ✅ Bot universe spread cap 0.8% + limit-order execution — အတည်ပြုချက် |
| 16 | **Mental stops (hard stop မဟုတ်)** | spread ကြီးလို့ hard stop က ဆုံးရှုံးမှုဖြစ်စေတယ် (p.1–2) | ❌ **Bot မှာ မကိုးကားရ** — အောက်မှာ ရှင်းပြထားတယ် |
| 17 | Market cap ≤ $15M၊ fresh promotion စည်းမျဉ်းတွေ၊ compensated vs uncompensated promoter | (p.10–11) | N/A — promoter/OTC universe မရှိ |
| 18 | IPO မထုတ်ခင် ဝယ် (Superman) | (p.1) | N/A — retail bot မှာ မဖြစ်နိုင် |
| 19 | Grittani: L2 ချည်း၊ technical မသုံး၊ broker ၃ ခုနဲ့ PDT ရှောင် | (p.2) | N/A — Alpaca မှာ L2 မရှိ၊ PDT workaround ကို ရှောင်သင့် |
| 20 | Pump alert မှတ်တမ်း — alert မှာ market ဘယ်လိုတုံ့ပြန်လဲ ကြည့်၊ premarket volume က အချက်ပြတယ် | "premarket volume tells story", "massive early volume" (p.5) | ✅ Bot premarket scanner မှာ ရှိပြီး (SCAN_MIN_PREMARKET_VOLUME) |

---

## ၃။ အရင် Report နဲ့ တိုက်စာ — အသစ်ရတာတွေ

**ထပ်နေတာတွေ (အတည်ပြုချက်သက်သက်):** R:R မြင့်မြင့်လိုက်တာ (စာအုပ် 1:2 ↔ မှတ်စု 3:1–5:1 — Sykes တည်ငြိမ်တယ်)၊ overextension မလိုက်ရ၊ ညအိပ်ခြင်း/EOD flat၊ partial profit၊ premarket volume အရေးကြီးမှု။

**Bot မှာ မရှိသေးတဲ့ feature အသစ် (၄) ခု — ဒီမှတ်စုကနေတကယ့်တကယ် ရတာ:**

### A. 52-Week-High Breakout Detector (အသုံးဝင်ဆုံး)

Sykes ရဲ့ buy criteria အတိအကျ: **earnings breakout သို့ 52-week high အသစ်ထက် volume နဲ့ ကျော်တာ**။ ဒါက O'Neil-style momentum logic ဖြစ်ပြီး large-cap universe မှာလည်း သက်သေအားဖြင့် အလုပ်လုပ်တဲ့ သဘော (institutional breakout)။ Bot မှာ daily bars ယူနိုင်ပြီးသားမို့ အလွယ်တကူထည့်လို့ရတယ် —

```
Scanner feature:  each candidate အတွက် —
  dist_52w_high = (52w_high − price) / price
  Score bonus:   dist ≤ 1–2% နဲ့ ယနေ့ volume ≥ ADV → "52w-high breakout" flag
  ပေါင်းစပ်:    news_sentiment positive + earnings ဆိုရင် BECW-grade candidate
                 (အရင် report ရဲ့ Strategy F scanner scoring ထဲ သဘောအားဖြင့် ပါဝင်ပြီးသား
                  Pattern/Price 20 မှတ် slot အတွက် အချက်အလက်အကောင်းဆုံး)
```

### B. ၁၅-မိနစ် Spike-Speed Fade Trigger (Strategy A ကို အတိအကျဖြစ်စေတယ်)

Michaud ရဲ့ လေ့လာမှု: **၁၅ မိနစ်အတွင်း ဖြစ်ပေါ်တဲ့ sharp spike က ၉/၁၀ မတည်တံ့ဘူး**။ အရင် report က Strategy A (Supernova Fade Short) မှာ "reversal candle စောင့်" လို့ ဖြေရှင်းခဲ့ရတယ် — ဒီမှတ်စုက trigger ကို ပိုတိတိကျကျ ပေးလိုက်တယ် —

```
Spike-speed trigger:  rolling 15-minute window အတွင်း
  (high_15m − window_open) ≥ k × ATR(14)     # k ≈ 1.5–2.0 (shadow မှာ sweep)
  သို့ 15-min return ≥ threshold (ဥပမာ +3% mega-cap အတွက်)
→ fade-short candidate အဖြစ် အမှတ်ပြ → reversal confirmation စောင့် → entry
```

### C. Stochastic Panic Layer (MEAN_REVERSION shadow variant)

မှတ်စုထဲက တစ်ခုတည်းသော **အတိအကျ oscillator စည်းမျဉ်း**: Bollinger အောက်ဘယ် band + slow stochastic < 10 တစ်ပြိုင်တည်း = panic အောက်ဆုံးအချက်။ Bot MR မှာ RSI ≤ 35 layer ပါတယ် — stochastic variant ကို shadow မှာ A/B စမ်းပြီး ဘယ် layer က win-rate ပိုမြင့်လဲ ကြည့်ရမယ်:

```
Variant MR-v2:  Layer 2 ကို "slow_stoch(14,3) %K < 10" နဲ့ အစားထိုး
               (BA က "bollinger + stochastics criteria search" နဲ့ sell-off signal ရှာနိုင်တယ်လို့လည်း ဆိုထားတယ်)
```

### D. Earnings-Calendar Awareness (scanner feature)

"Know when stocks are due to report" — mega-cap day bot အတွက် တကယ့်အသုံးဝင်တဲ့ ဗားရှင်းက: earnings date ၃-၅ ရက်အတွင်း ဝင်လာတဲ့ candidates တွေကို (၁) BECW-style entry အလားအလာအဖြစ် score တင်တာ (သို့) (၂) earnings gap risk ကြောင့် ရက်ပိုင်း pre-earnings မှာ size လျှော့တာ။ Alpaca မှာ earnings calendar တိုက်ရိုက်မပေးလို့ data source အသစ် (ဥပမာ Nasdaq/FMP API) လိုမယ် — အလယ်အလတ် priority။

### ထပ်ပြီး — RR Sweep Matrix (အကြံပြုချက် အားသက်သေနဲ့ တင်းလာတယ်)

မှတ်စုက Sykes ကိုယ်တိုင် "1:1 သို့ 2:1 မလုပ်ဘူး၊ 3:1–4:1 目标" လို့ပြောတယ်။ အရင် report က MIN_RR 1.5→2.0 တင်ဖို့ အကြံပြုခဲ့တယ်။ ဒီမှတ်စုက ၂.၀ ကိုပဲ ရောက်ရောက် မဟုတ်ဘဲ **sweep လုပ်ဖို့** အကြောင်းပြချက် ပိုပေးတယ် — bot မှာ backtester ရှိပြီးသားဆိုတော့:

```
Shadow/backtest matrix:  MIN_RR_RATIO ∈ {1.5, 2.0, 2.5, 3.0} × strategy ∈ {GAP_AND_GO, CANDLESTICK, MR}
ရလဒ်ကို PF + N + expectancy သုံးချင်းးနဲ့ ရွေး — ဘယ် RR က ဘယ် strategy နဲ့ သင့်လျော်လဲ
```

---

## ၄။ ဒီမှတ်စုထဲက ရှောင်ရမယ့်အချက်များ (မကိုးကားရ)

1. **Mental stops** — လူကနေ screen ရှေ့မှာ ထိုင်စောင့်မှ ရတဲ့ နည်း။ Automated bot တစ်ခုမှာ "mental stop" ဆိုတာ stop မရှိတာနဲ့ တူတယ်။ ပြီးတော့ ဒီ advice က spread 10% ရှိတဲ့ OTC အတွက် — သင့် bot universe မှာ spread cap 0.8% ရှိပြီး **hard stop + spread-aware geometry က မှန်တဲ့ ဒီဇိုင်းပဲ**။
2. **PDT workaround (broker ၃ ခုခွဲ / SureTrader 6:1 leverage)** — paper bot မှာ လုံးဝ မလိုအပ်၊ live မှာလည်း ရှောင်သင့်တဲ့ အန္တရာယ်။ SureTrader တောင် ပိတ်သွားပြီ။
3. **Promoter-tracking / compensated-vs-uncompensated / market cap ≤ $15M rules** — universe ကြောင့် မသက်ဆိုင် (Alpaca = OTC မရ)။
4. **"Buy IPOs before release"** — retail allocation မရှိတဲ့ bot မှာ မဖြစ်နိုင်၊ ဖြစ်ရင်လည်း ရှောင်သင့်တဲ့ အလေ့အကျင့်။
5. **Fake Buffett quote** — အထောက်အထားအဖြစ် လုံးဝ မသုံးရ။ ဒီမှတ်စုရဲ့ အခြား အချက်အလက်တွေကိုလည်း အဲဒီအတိုင်း အသိအမှတ်ပြုပြီး မယုံရ — တန်ဖိုးရှိတဲ့ စည်းမျဉ်းတွေကိုပဲ ခွဲထုတ်ပြီး shadow/backtest နဲ့ စစ်ရမယ်။
6. **ဒီ market cap စည်းမျဉ်းတွေ အားလုံးနီးပါး OTC-promotion အတွက်** — mega-cap bot မှာ apply လုပ်ရင် ဆိုးရွားတဲ့ ရလဒ်ထွက်မယ် (ဥပမာ "market cap ≤ $15M ပဲ ဝယ်ရ" ဆိုတာ သင့် universe အားလုံးကို ပယ်သွားမယ်)။

---

## ၅။ နိဂုံး — ဒီ PDF ရဲ့ တန်ဖိုး

ဒီမှတ်စုမှာ **formula အသစ်ကြီးတွေ မရှိ** — ရှိတာက အရင် report ရဲ့ အကြံပြုချက်တွေကို တကယ့် trader သုံးဦးလောက်ရဲ့ အသံတွေနဲ့ အတည်ပြုပေးတာ (RR မြင့်မြင့်၊ fade-the-spike၊ EOD flat၊ partial profits)။ တကယ့်အသုံးဝင်တဲ့ အသစ်တွေက —

1. **52w-high breakout detector** — scanner feature အဖြစ် အလွယ်တကူထည့်လို့ရတယ် (ကုဒ်အနည်းငယ်နဲ့ daily bars ကနေ)
2. **၁၅-မိနစ် spike trigger** — Strategy A (Supernova Fade Short) ရဲ့ entry ကို ပိုတိကျအောင်လုပ်ပေးတယ်
3. **Stochastic panic layer** — MR shadow variant A/B test
4. **RR sweep 1.5→3.0** — backtest matrix အဖြစ် အားသက်သေနဲ့ ဆုံးဖြတ်ရမယ့်အချိန် ရောက်နေပြီ

**အရင် report ရဲ့ roadmap နဲ့ ပေါင်းလိုက်တော့ အစီအစဉ် မပြောင်းလိုက်ရဘူး** — Phase 1 (config: RR + NT sizing) → Phase 2 (drawdown adjuster + R2G) → Phase 3 (shadow strategies) အတိုင်းပဲ။ ဒီမှတ်စုကထည့်တာက: Phase 2 မှာ 52w-high feature ထည့်၊ Phase 3 မှာ Strategy A ရဲ့ trigger ကို 15-min spike rule နဲ့ အတိအကျဖြစ်အောင်လုပ်၊ MR-v2 stochastic variant ထည့်စမ်း။

⚠️ နောက်ဆုံးအကြောင်းပြချက် တစ်ခု: ဒီ document က ကိုယ်ရေးမှတ်စု rough ဖြစ်လို့ ထဲက တန်ဖိုးတွေကို "ယုံကြည်စရာ" အဖြစ်မသုံးဘဲ **"စမ်းသပ်စရာ hypothesis" အဖြစ်ပဲ သုံးသင့်တယ်** — သင့် bot ကိုယ်တိုင်ရဲ့ shadow-lane + governance-audit စနစ် (VWAP_BOUNCE PF 0.05 ကို ပိတ်ခဲ့တဲ့ စနစ်) က တစ်ခုတည်းသော ယုံကြည်စရာ တရားရုံးပဲ။
