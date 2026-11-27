"""One-off Option C step-1 artifact: dump FIFO round-trips from paper broker (read-only)."""
import csv
import json
import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

load_dotenv(".env")
key = os.getenv("SWING_APCA_API_KEY_ID")
sec = os.getenv("SWING_APCA_API_SECRET_KEY")
client = TradingClient(key, sec, paper=True)

all_orders = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=500))
filled_orders = [o for o in all_orders if str(o.status) == "OrderStatus.FILLED"]
filled_orders.sort(key=lambda x: (x.filled_at or x.created_at, x.created_at))

positions_fifo = {}
round_trips = []
for o in filled_orders:
    sym = o.symbol
    qty = float(o.filled_qty or o.qty)
    px = float(o.filled_avg_price)
    ts = o.filled_at or o.created_at
    side = str(o.side).replace("OrderSide.", "").upper()
    cid = str(o.client_order_id or "")
    if side == "BUY":
        positions_fifo.setdefault(sym, []).append({
            "order_id": str(o.id), "client_order_id": cid, "qty": qty,
            "price": px, "timestamp": ts,
        })
    elif side == "SELL":
        rem = qty
        while rem > 0 and positions_fifo.get(sym):
            lot = positions_fifo[sym][0]
            mq = min(lot["qty"], rem)
            pnl = mq * px - mq * lot["price"]
            pnl_pct = (px - lot["price"]) / lot["price"] * 100.0
            dur = (ts - lot["timestamp"]).total_seconds() / 86400.0
            ecid = lot["client_order_id"]
            if ecid.startswith("dt_"):
                strat = "DAYTRADE"
            elif ecid.startswith("swg_"):
                strat = "SWING_MODERN"
            elif ecid.startswith("se3-"):
                strat = "SWING_PROTOTYPE"
            else:
                strat = "SWING_OTHER"
            round_trips.append({
                "symbol": sym, "strategy": strat, "entry_cid": ecid, "exit_cid": cid,
                "qty": mq, "entry_id": lot["order_id"],
                "entry_time": lot["timestamp"].isoformat(), "entry_price": lot["price"],
                "exit_id": str(o.id), "exit_time": ts.isoformat(), "exit_price": px,
                "exit_type": str(o.order_type).replace("OrderType.", ""),
                "realized_pnl": pnl, "pnl_pct": pnl_pct, "duration_days": dur,
            })
            lot["qty"] -= mq
            rem -= mq
            if lot["qty"] <= 1e-6:
                positions_fifo[sym].pop(0)

with open("reports/swg_round_trips_20261115.jsonl", "w", encoding="utf-8") as f:
    for t in round_trips:
        f.write(json.dumps(t) + "\n")

swg = [t for t in round_trips if t["strategy"] == "SWING_MODERN"]
with open("reports/swg_closed_20261115.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(swg[0].keys()))
    w.writeheader()
    w.writerows(swg)

wins = [t for t in swg if t["realized_pnl"] > 0]
losses = [t for t in swg if t["realized_pnl"] < 0]
gp = sum(t["realized_pnl"] for t in wins)
gl = abs(sum(t["realized_pnl"] for t in losses))
aw = gp / len(wins) if wins else 0
al = gl / len(losses) if losses else 0
print(f"swg N={len(swg)} wins={len(wins)} losses={len(losses)} WR={len(wins)/len(swg)*100:.1f}%")
print(f"GP={gp:.2f} GL={gl:.2f} NET={gp-gl:.2f} PF={gp/gl if gl else 0:.2f}")
print(f"avg_win={aw:.2f} avg_loss={al:.2f} loss/win={al/aw if aw else 0:.2f}x")
print(f"total_round_trips={len(round_trips)}")
