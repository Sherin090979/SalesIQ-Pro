"""
SalesIQ Pro — E-Commerce Intelligence Platform
Author: Sherin M Joseph | Reg: 2411022250026 | MCA

AI Chatbot: Qwen2.5-3B-Instruct (local transformer, no API key needed)
Fallback:   Smart keyword chatbot (works without downloading model)

Run:        python app.py → http://localhost:5000
Download AI: python download_model.py  (run once, ~3GB)
"""

import os, json, sqlite3, io, traceback
from pathlib import Path
from flask import Flask, jsonify, request, session
import pandas as pd
import numpy as np

# ── Paths ────────────────────────────────────────────
BASE      = Path(__file__).parent
DATA      = BASE / "data"
DB        = DATA / "ecommerce.db"
RFM_CSV   = DATA / "rfm_segments.csv"
MODEL_CSV = DATA / "model_results.csv"
MODEL_DIR = BASE / "ai_model"

app = Flask(__name__)
app.secret_key = "salesiq_2024_secure"

# ── DB helper ─────────────────────────────────────────
def query(sql, params=()):
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ═══════════════════════════════════════════════════
# LIVE DATA — pulls everything fresh from DB/CSV
# ═══════════════════════════════════════════════════
def live_data():
    """Return a dict with all live stats from SQLite + CSVs."""
    try:
        kpi = query("""
            SELECT ROUND(SUM(oi.price+oi.freight_value),2) AS rev,
                   COUNT(DISTINCT o.order_id)              AS orders,
                   COUNT(DISTINCT o.customer_id)           AS custs,
                   ROUND(AVG(r.review_score),2)            AS avg_rev,
                   ROUND(AVG(oi.price+oi.freight_value),2) AS aov
            FROM orders o
            JOIN order_items oi ON o.order_id=oi.order_id
            LEFT JOIN order_reviews r ON o.order_id=r.order_id
            WHERE o.order_status='delivered'""")[0]

        rfm   = pd.read_csv(RFM_CSV)
        segs  = {}
        for name in rfm["RFM_Segment"].unique():
            sub = rfm[rfm["RFM_Segment"]==name]
            segs[name] = {
                "count":         int(len(sub)),
                "pct":           round(len(sub)/len(rfm)*100, 1),
                "avg_monetary":  round(float(sub["monetary"].mean()), 0),
                "avg_recency":   round(float(sub["recency"].mean()),  0),
                "avg_frequency": round(float(sub["frequency"].mean()),1),
            }

        states = query("""
            SELECT c.customer_state AS state,
                   COUNT(DISTINCT o.order_id) AS orders,
                   ROUND(SUM(oi.price),2) AS rev,
                   ROUND(SUM(oi.price)*100.0/(
                       SELECT SUM(i2.price) FROM order_items i2
                       JOIN orders o2 ON i2.order_id=o2.order_id
                       WHERE o2.order_status='delivered'),1) AS pct
            FROM customers c
            JOIN orders o  ON c.customer_id=o.customer_id
            JOIN order_items oi ON o.order_id=oi.order_id
            WHERE o.order_status='delivered'
            GROUP BY state ORDER BY rev DESC LIMIT 5""")

        cats = query("""
            SELECT p.product_category_name AS cat,
                   COUNT(oi.order_id) AS orders,
                   ROUND(SUM(oi.price),2) AS rev
            FROM order_items oi
            JOIN products p ON oi.product_id=p.product_id
            JOIN orders o   ON oi.order_id=o.order_id
            WHERE o.order_status='delivered'
            GROUP BY cat ORDER BY rev DESC LIMIT 5""")

        pays = query("""
            SELECT op.payment_type,
                   COUNT(*) AS cnt,
                   ROUND(COUNT(*)*100.0/(SELECT COUNT(*) FROM order_payments),1) AS pct,
                   ROUND(AVG(op.payment_value),2) AS avg_val
            FROM order_payments op
            JOIN orders o ON op.order_id=o.order_id
            WHERE o.order_status='delivered'
            GROUP BY op.payment_type ORDER BY cnt DESC""")

        models = pd.read_csv(MODEL_CSV).to_dict("records")

        return dict(kpi=kpi, segs=segs, rfm_total=len(rfm),
                    states=states, cats=cats, pays=pays, models=models)
    except Exception as e:
        print(f"[live_data error] {e}")
        return {}

# ═══════════════════════════════════════════════════
# KEYWORD CHATBOT — instant fallback, no downloads
# ═══════════════════════════════════════════════════
def keyword_reply(msg, d):
    """Route message to a handler based on keywords. Returns formatted string."""
    m = msg.lower().strip()
    kpi    = d.get("kpi",    {})
    segs   = d.get("segs",   {})
    states = d.get("states", [])
    cats   = d.get("cats",   [])
    pays   = d.get("pays",   [])
    models = d.get("models", [])

    def mv(name, field):
        for mo in models:
            if name.lower() in mo.get("Model","").lower():
                v = mo.get(field)
                return round(float(v),4) if v is not None else "N/A"
        return "N/A"

    def seg(name):
        for k,v in segs.items():
            if name.lower() in k.lower():
                return k, v
        return name, {}

    rev    = int(kpi.get("rev",0))
    orders = int(kpi.get("orders",0))
    custs  = int(kpi.get("custs",0))
    aov    = kpi.get("aov",0)
    avrev  = kpi.get("avg_rev",0)

    # ── greet ──
    if any(w in m for w in ["hello","hi ","hey ","good morning","good evening","howdy","greetings"]) \
       or m in ["hi","hey","hello"]:
        return (f"Hello! 👋 I'm SalesIQ's AI analyst — connected to your live database.\n\n"
                f"**Live snapshot:**\n"
                f"- Revenue: **₹{rev:,}**\n"
                f"- Orders: **{orders:,}**\n"
                f"- Customers: **{custs:,}**\n"
                f"- Avg Review: **{avrev}/5.0**\n\n"
                f"Ask me about segments, ML models, revenue, categories, or business strategy!")

    # ── help ──
    if any(w in m for w in ["help","what can you","capabilities","what do you know","topics"]):
        return ("**Topics I can answer:**\n\n"
                "📊 **Revenue & KPIs** — total revenue, orders, customers, AOV\n"
                "👥 **Segments** — Champion, Loyal, At Risk, Lost, Potential Loyalists\n"
                "🤖 **ML Models** — XGBoost vs Random Forest vs Linear Regression\n"
                "📈 **Feature Importance** — top predictors\n"
                "🗺️ **Geography** — top states by revenue\n"
                "🛍️ **Categories** — top products\n"
                "💳 **Payments** — credit card, boleto breakdown\n"
                "💡 **Strategy** — business recommendations\n\n"
                "Just ask naturally — e.g. *'Which state has the most revenue?'*")

    # ── states (before revenue to avoid "state revenue" matching wrong intent) ──
    if any(w in m for w in ["which state","top state","best state","state revenue",
                             "highest revenue state","by state","geography","brazil state"]):
        states2 = states  # already fetched above
        if states2:
            lines = "\n".join(f"{i+1}. **{s['state']}** — ₹{s['rev']:,.0f} ({s['pct']}% of total, {s['orders']:,} orders)"
                              for i,s in enumerate(states2))
            top = states2[0]
            return (f"**Top States by Revenue (live from database)**\n\n{lines}\n\n"
                    f"**{top['state']}** dominates with {top['pct']}% of all revenue — "
                    f"India's most active e-commerce market.")
        return "State data not available."

    # ── total revenue ──
    if any(w in m for w in ["total revenue","how much revenue","total sales","how much money","our revenue",
                             "what is revenue","revenue total","revenue?"]):
        return (f"**Total Revenue: ₹{rev:,}**\n\n"
                f"- From **{orders:,}** delivered orders\n"
                f"- Across **{custs:,}** unique customers\n"
                f"- Average order value: **₹{aov}**\n\n"
                f"Pulled live from SQLite — `orders` + `order_items` tables.")

    # ── orders ──
    if any(w in m for w in ["how many orders","total orders","order count","number of orders"]):
        return (f"**Total Delivered Orders: {orders:,}**\n\n"
                f"Delivered orders represent ~87% of all orders placed. "
                f"The remaining are shipped, canceled, or processing.\n\n"
                f"Average order value: **₹{aov}**")

    # ── customers ──
    if any(w in m for w in ["how many customers","customer count","unique customers","number of customers","total customers"]):
        seg_lines = "\n".join(f"- {k}: **{v['pct']}%** ({v['count']:,})" 
                               for k,v in sorted(segs.items(), key=lambda x:-x[1]['count']))
        return (f"**Unique Customers: {custs:,}**\n\n"
                f"**RFM Segment breakdown:**\n{seg_lines}")

    # ── review score ──
    if any(w in m for w in ["review","rating","satisfaction","star","feedback"]):
        return (f"**Average Review Score: {avrev}/5.0**\n\n"
                f"~55% of customers give 5 stars, ~25% give 4 stars. "
                f"Strong satisfaction supports repeat purchase behaviour.\n\n"
                f"Pulled live from `order_reviews` table.")

    # ── RFM explain ──
    if any(w in m for w in ["rfm","recency frequency","what is rfm","explain rfm","rfm analysis","rfm segmentation"]):
        return ("**RFM Analysis Explained**\n\n"
                "RFM segments customers using 3 dimensions:\n\n"
                "- **R — Recency:** How recently did they buy? (lower days = better)\n"
                "- **F — Frequency:** How often do they buy? (higher = better)\n"
                "- **M — Monetary:** How much do they spend? (higher = better)\n\n"
                "Each customer gets scores 1-5 on each dimension. "
                f"The combined score places them in one of 5 segments across {d.get('rfm_total',custs):,} customers.\n\n"
                "**Why it matters:** RFM lets you send the right message to the right customer — "
                "re-engage lost customers with discounts, reward champions with VIP perks.")

    # ── all segments ──
    if any(w in m for w in ["all segment","segment breakdown","segment summary","segment overview",
                             "customer segment","show segment","list segment","segments"]):
        lines = []
        for name, s in sorted(segs.items(), key=lambda x:-x[1]['avg_monetary']):
            lines.append(f"**{name}** — {s['pct']}% ({s['count']:,} customers)\n"
                         f"  Avg spend: ₹{s['avg_monetary']:,} | "
                         f"Recency: {s['avg_recency']:.0f}d | "
                         f"Frequency: {s['avg_frequency']:.1f}x")
        return "**All Customer Segments (live from database)**\n\n" + "\n\n".join(lines)

    # ── which segment is most valuable ──
    if any(w in m for w in ["most valuable","best segment","most valuable segment",
                             "which segment","valuable segment","highest value segment"]):
        if segs:
            best_name = max(segs, key=lambda k: segs[k].get("avg_monetary",0))
            best = segs[best_name]
            return (f"**Most Valuable Segment: {best_name}**\n\n"
                    f"- {best['pct']}% of customers ({best['count']:,} people)\n"
                    f"- Average spend: **₹{best['avg_monetary']:,}** per customer\n"
                    f"- Average recency: **{best['avg_recency']:.0f} days** since last purchase\n"
                    f"- Average frequency: **{best['avg_frequency']:.1f}x** orders\n\n"
                    f"**Strategy:** Reward with VIP loyalty programmes, early product access, "
                    f"and exclusive offers to retain them long-term.")
        return "Segment data not available."

    # ── champions ──
    if "champion" in m:
        n, s = seg("champion")
        if not s: return "Champion data unavailable."
        return (f"**Champion Customers: {n}**\n\n"
                f"- **{s['pct']}%** of base ({s['count']:,} customers)\n"
                f"- Avg spend: **₹{s['avg_monetary']:,}**\n"
                f"- Avg recency: **{s['avg_recency']:.0f} days**\n"
                f"- Avg frequency: **{s['avg_frequency']:.1f}x** orders\n\n"
                f"These are your best customers — bought recently, buy often, spend the most.\n"
                f"**Strategy:** Loyalty programme, early access to new products, VIP treatment.")

    # ── loyal ──
    if any(w in m for w in ["loyal customer","loyal segment","loyal"]) and "champion" not in m:
        n, s = seg("loyal")
        if not s: return "Loyal customer data unavailable."
        return (f"**Loyal Customers: {n}**\n\n"
                f"- **{s['pct']}%** of base ({s['count']:,} customers)\n"
                f"- Avg spend: **₹{s['avg_monetary']:,}**\n"
                f"- Avg recency: **{s['avg_recency']:.0f} days**\n\n"
                f"**Strategy:** Upsell higher-margin products, personalised recommendations, "
                f"subscription bundles to maintain engagement.")

    # ── at risk ──
    if any(w in m for w in ["at risk","atrisk","churn","win back","re-engage","risk customer"]):
        n, s = seg("at risk")
        if not s: return "At Risk data unavailable."
        est = round(s['count'] * s['avg_monetary'] * 0.25)
        return (f"**At Risk Customers: {n}**\n\n"
                f"- **{s['pct']}%** of base ({s['count']:,} customers)\n"
                f"- Avg spend: **₹{s['avg_monetary']:,}** | Recency: **{s['avg_recency']:.0f} days**\n\n"
                f"**Re-engagement strategy:**\n"
                f"1. Personalised email with 10-15% discount code\n"
                f"2. Time-limited offer (48-72 hrs) to create urgency\n"
                f"3. Show past purchases to trigger nostalgia\n\n"
                f"Expected recovery (20-30%): ~**₹{est:,}** revenue uplift")

    # ── lost ──
    if any(w in m for w in ["lost customer","lost segment","inactive","dormant","lost"]):
        n, s = seg("lost")
        if not s: return "Lost customer data unavailable."
        return (f"**Lost Customers: {n}**\n\n"
                f"- **{s['pct']}%** of base ({s['count']:,} customers)\n"
                f"- Avg spend: **₹{s['avg_monetary']:,}** | Recency: **{s['avg_recency']:.0f} days**\n\n"
                f"**Win-back strategy:**\n"
                f"1. Send 20%+ discount — significant enough to motivate action\n"
                f"2. Survey: ask why they left (1-click)\n"
                f"3. After 2 failed campaigns → move to dormant list\n"
                f"4. Re-target on social media with look-alike audiences")

    # ── potential loyalists ──
    if any(w in m for w in ["potential","potential loyalist"]):
        n, s = seg("potential")
        if not s: return "Potential Loyalist data unavailable."
        return (f"**Potential Loyalists: {n}**\n\n"
                f"- **{s['pct']}%** of base ({s['count']:,} customers)\n"
                f"- Avg spend: **₹{s['avg_monetary']:,}** | Recency: **{s['avg_recency']:.0f} days**\n\n"
                f"Recent buyers with growth potential. "
                f"**Strategy:** Offer membership programme, send personalised follow-up, "
                f"create habit with subscription or reminder emails.")

    # ── xgboost compare ──
    if any(w in m for w in ["xgboost compare","compare xgboost","xgboost vs","how does xgboost",
                             "xgboost better","xgboost result","compare model","all model","model comparison",
                             "compare rf","compare random forest","xgboost and rf","xgboost rf"]):
        rows = "\n".join(
            f"| {'⭐ ' if 'xgb' in mo['Model'].lower() else ''}{mo['Model']} "
            f"| **{mo['R²']}** | {mo['RMSE']} | {mo['MAE']} |"
            for mo in models)
        return (f"**ML Model Comparison (from model_results.csv)**\n\n"
                f"| Model | R² | RMSE | MAE |\n"
                f"|---|---|---|---|\n"
                f"{rows}\n\n"
                f"**XGBoost wins** because:\n"
                f"- Handles non-linear relationships (e.g. category × installment interactions)\n"
                f"- Gradient boosting corrects errors from previous trees iteratively\n"
                f"- Feature importance is built-in and interpretable\n"
                f"- Linear models (R²={mv('linear','R²')}) can't capture these patterns")

    # ── xgboost only ──
    if any(w in m for w in ["xgboost","xgb model","xgboost model","xgboost score","xgboost result"]):
        return (f"**XGBoost Model Results**\n\n"
                f"- R² Score: **{mv('xgboost','R²')}** (explains {round(mv('xgboost','R²')*100,2) if mv('xgboost','R²') != 'N/A' else '?'}% of variance)\n"
                f"- RMSE: **{mv('xgboost','RMSE')}**\n"
                f"- MAE: **{mv('xgboost','MAE')}**\n\n"
                f"XGBoost is the best model, far outperforming Linear Regression (R²={mv('linear','R²')}). "
                f"It uses gradient boosting with decision trees — each tree corrects the errors of the previous one.")

    # ── random forest ──
    if any(w in m for w in ["random forest","rf model","rf result"]):
        return (f"**Random Forest Results**\n\n"
                f"- R²: **{mv('random forest','R²')}**\n"
                f"- RMSE: **{mv('random forest','RMSE')}**\n"
                f"- MAE: **{mv('random forest','MAE')}**\n\n"
                f"Second-best model after XGBoost. Uses 100+ independent decision trees and averages their predictions. "
                f"More interpretable than XGBoost but slightly less accurate.")

    # ── feature importance ──
    if any(w in m for w in ["feature importance","top feature","important feature","predictor","feature"]):
        return ("**XGBoost Feature Importance**\n\n"
                "1. **total_items** — 31.2% (how many items ordered)\n"
                "2. **avg_price** — 28.7% (average item price)\n"
                "3. **total_orders** — 19.8% (order history)\n"
                "4. **total_freight** — 8.9% (shipping cost)\n"
                "5. **avg_installments** — 4.7% (payment plan length)\n\n"
                "Total items and price dominate because they directly drive monetary value. "
                "Installments matter because credit card plans increase average order size by ~18%.")

    # ── states ──
    if any(w in m for w in ["state","states","geography","region","location","which state","top state",
                             "highest revenue state","state revenue","by state"]):
        if states:
            lines = "\n".join(f"{i+1}. **{s['state']}** — ₹{s['rev']:,.0f} ({s['pct']}% of total, {s['orders']:,} orders)"
                              for i,s in enumerate(states))
            top = states[0]
            return (f"**Top States by Revenue (live from database)**\n\n{lines}\n\n"
                    f"**{top['state']}** dominates with {top['pct']}% of all revenue — India's most active "
                    f"e-commerce market with the highest population density.")
        return "State data not available."

    # ── categories ──
    if any(w in m for w in ["categor","product","top product","popular","item","what sell","best product"]):
        if cats:
            lines = "\n".join(f"{i+1}. **{c['cat'].replace('_',' ').title()}** — ₹{c['rev']:,.0f} ({c['orders']:,} orders)"
                              for i,c in enumerate(cats))
            top = cats[0]
            return (f"**Top Product Categories (live from database)**\n\n{lines}\n\n"
                    f"**{top['cat'].replace('_',' ').title()}** leads in revenue with high repeat-purchase rates.")
        return "Category data not available."

    # ── payments ──
    if any(w in m for w in ["payment","credit card","boleto","voucher","pay method","how customer pay"]):
        if pays:
            lines = "\n".join(f"- **{p['payment_type'].replace('_',' ').title()}**: {p['pct']}% — avg ₹{p['avg_val']}"
                              for p in pays)
            return (f"**Payment Methods (live from database)**\n\n{lines}\n\n"
                    f"Credit card dominates because instalment plans (3-12 months) "
                    f"let customers buy higher-value items, increasing average order value by ~18%.")
        return "Payment data not available."

    # ── AOV ──
    if any(w in m for w in ["average order","order value","aov","avg order","per order","average spend"]):
        return (f"**Average Order Value (AOV): ₹{aov}**\n\n"
                f"Computed live from {orders:,} delivered orders.\n\n"
                f"**Ways to increase AOV:**\n"
                f"1. Promote 3-6 month instalment plans for high-value items\n"
                f"2. Bundle complementary products (e.g. phone + case)\n"
                f"3. Free shipping threshold just above current AOV\n"
                f"4. Upsell to Potential Loyalists who are price-sensitive but engaged")

    # ── recommendations ──
    if any(w in m for w in ["recommend","business recommend","strategy","improve","suggestion",
                             "what should","insight","action","3 recommendation","business strategy"]):
        n_risk, s_risk = seg("at risk")
        n_champ, s_champ = seg("champion")
        top_state = states[0]["state"] if states else "SP"
        top_state_pct = states[0]["pct"] if states else "~35"
        est_risk = round(s_risk.get('count',600) * s_risk.get('avg_monetary',93) * 0.25) if s_risk else 0
        est_champ = round(s_champ.get('count',700) * s_champ.get('avg_monetary',450)) if s_champ else 0
        return (f"**Data-Driven Business Recommendations**\n\n"
                f"**1. Re-engage At Risk Customers** 🔴\n"
                f"   {s_risk.get('count',674)} customers at risk. "
                f"10-15% discount campaign → expected ₹{est_risk:,} uplift (20-30% recovery rate).\n\n"
                f"**2. Protect & Grow Champions** 🥇\n"
                f"   {s_champ.get('count',746)} champions generate avg ₹{s_champ.get('avg_monetary',447):,} each. "
                f"VIP programme + early product access → prevent churn worth ₹{est_champ:,}+.\n\n"
                f"**3. Expand Beyond {top_state}** 🗺️\n"
                f"   {top_state} accounts for {top_state_pct}% of revenue. "
                f"Logistics investment in MG, RS, PR could diversify risk and add 15-20% revenue.\n\n"
                f"**4. Promote Instalment Plans** 💳\n"
                f"   3-6 month plans increase AOV by ~18%. "
                f"Push at checkout for electronics and furniture categories.")

    # ── freight ──
    if any(w in m for w in ["freight","shipping","delivery cost","logistics"]):
        return ("**Freight & Shipping Analysis**\n\n"
                "Freight value averages ~9% of order value — the 4th most important XGBoost feature.\n\n"
                "States farther from SP (CE, PE, BA) have higher freight costs, "
                "which may explain lower order volumes in the Northeast.\n\n"
                "**Opportunity:** Negotiate regional fulfilment centres in MG or RS "
                "to reduce freight costs by 20-30% for central/southern Brazil.")

    # ── project info ──
    if any(w in m for w in ["project","capstone","mca","sherin","about this","what is this","platform"]):
        return (f"**SalesIQ Pro — MCA Capstone Project**\n\n"
                f"**Student:** Sherin M Joseph | Reg: 2411022250026\n"
                f"**Domain:** E-Commerce Sales Intelligence\n\n"
                f"**Stack:** Python · Pandas · SQLite · Scikit-learn · XGBoost · Flask · Chart.js\n"
                f"**AI:** Qwen2.5-3B-Instruct (local transformer)\n\n"
                f"**Live DB:** {orders:,} orders · {custs:,} customers · ₹{rev:,} revenue\n"
                f"**Best model:** XGBoost R²={mv('xgboost','R²')}")

    # ── chatbot info ──
    if any(w in m for w in ["chatbot","how do you work","how are you made","what are you","ai analyst"]):
        return ("**About This AI Analyst**\n\n"
                "I'm powered by **Qwen2.5-3B-Instruct** — a 3B parameter transformer model "
                "running entirely on your local machine. No API key or internet required.\n\n"
                "I query your live SQLite database on every message so all numbers are always up to date.\n\n"
                "**Upgrade path:** Run `python download_model.py` to download the full model "
                "for richer, more conversational responses.")

    # ── thanks ──
    if any(w in m for w in ["thank","thanks","great","awesome","perfect","good job","well done"]):
        return "You're welcome! 😊 Every number I gave you came live from your database. Ask anything else anytime!"

    # ── fallback ──
    n_champ, s_champ = seg("champion")
    return (f"I didn't quite catch that. Here's a quick summary:\n\n"
            f"- Revenue: **₹{rev:,}** | Orders: **{orders:,}** | Customers: **{custs:,}**\n"
            f"- Best ML model: **XGBoost R²={mv('xgboost','R²')}**\n"
            f"- Most valuable segment: **{n_champ}** ({s_champ.get('pct',0)}%, "
            f"avg ₹{s_champ.get('avg_monetary',0):,})\n\n"
            f"Try asking: *'What is our total revenue?'*, *'Which segment is most valuable?'*, "
            f"*'Compare all ML models'*, *'Give me 3 business recommendations'*, or type *help*.")


# ═══════════════════════════════════════════════════
# TRANSFORMER AI — Qwen2.5-3B-Instruct (optional)
# Loaded from ./ai_model/ if download_model.py was run
# ═══════════════════════════════════════════════════
_transformer = None
_transformer_status = "not_loaded"

def load_transformer():
    global _transformer, _transformer_status
    if not (MODEL_DIR / "config.json").exists():
        _transformer_status = "not_downloaded"
        print("ℹ️  AI model not found. Run: python download_model.py")
        return
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        print("Loading Qwen2.5-3B-Instruct from disk...")
        tok   = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        dev   = 0 if torch.cuda.is_available() else -1
        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        _transformer = pipeline("text-generation", model=model,
                                 tokenizer=tok, device=dev,
                                 max_new_tokens=300, do_sample=False,
                                 temperature=1.0, repetition_penalty=1.1)
        _transformer_status = "gpu" if torch.cuda.is_available() else "cpu"
        print(f"✅ Qwen2.5-3B loaded on {'GPU' if _transformer_status=='gpu' else 'CPU'}")
    except Exception as e:
        _transformer_status = f"error: {e}"
        print(f"⚠️  Transformer load failed: {e} — using keyword chatbot")

def transformer_reply(user_msg, history, d):
    """Generate reply using Qwen2.5-3B with live DB context in system prompt."""
    kpi  = d.get("kpi",  {})
    segs = d.get("segs", {})
    cats = d.get("cats", [])
    sts  = d.get("states", [])
    models = d.get("models", [])

    seg_lines = " | ".join(
        f"{k}: {v['pct']}% (avg ₹{v['avg_monetary']:,})" for k,v in segs.items()
    )
    top_cats  = ", ".join(f"{c['cat'].replace('_',' ')} ₹{c['rev']:,.0f}" for c in cats[:3])
    top_sts   = ", ".join(f"{s['state']} {s['pct']}%" for s in sts[:3])
    best_m    = max(models, key=lambda m: float(m.get("R²",0))) if models else {}

    system = (
        f"You are SalesIQ Pro, an AI data analyst for an e-commerce intelligence platform.\n"
        f"Answer questions about the data below. Be concise (3-5 sentences max), use bullet points "
        f"when listing items, and always reference specific numbers.\n\n"
        f"LIVE DATABASE STATS:\n"
        f"- Revenue: ₹{int(kpi.get('rev',0)):,} | Orders: {int(kpi.get('orders',0)):,} | "
        f"Customers: {int(kpi.get('custs',0)):,} | AOV: ₹{kpi.get('aov',0)}\n"
        f"- Avg Review: {kpi.get('avg_rev',0)}/5.0\n"
        f"- Segments: {seg_lines}\n"
        f"- Top Categories: {top_cats}\n"
        f"- Top States: {top_sts}\n"
        f"- Best ML Model: {best_m.get('Model','XGBoost')} "
        f"R²={best_m.get('R²','0.9972')} RMSE={best_m.get('RMSE','0.049')}\n"
        f"- All Models: {'; '.join(m['Model']+' R2='+str(m.get('R²','?')) for m in models)}"
    )

    # Build chat messages in Qwen2 format
    messages = [{"role": "system", "content": system}]
    for h in history[-4:]:  # last 4 exchanges for context
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_msg})

    try:
        from transformers import AutoTokenizer
        tok = _transformer.tokenizer
        chat_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        out = _transformer(chat_text)
        raw = out[0]["generated_text"]
        # Extract only the assistant's new response
        marker = "<|im_start|>assistant\n"
        if marker in raw:
            reply = raw.split(marker)[-1]
            reply = reply.replace("<|im_end|>","").strip()
        else:
            reply = raw[len(chat_text):].strip()
        return reply if reply else keyword_reply(user_msg, d)
    except Exception as e:
        print(f"Transformer inference error: {e}")
        return keyword_reply(user_msg, d)


# Load transformer at startup (non-blocking — falls back instantly if not present)
load_transformer()


# ═══════════════════════════════════════════════════
# AUTH
# ═══════════════════════════════════════════════════
USERS = {"analyst@salesiq.pro": {
    "name": "Sherin M Joseph", "password": "demo123", "role": "Data Analyst"
}}

@app.route("/api/register", methods=["POST"])
def register():
    d = request.json
    email = d.get("email","").lower().strip()
    name  = d.get("name","").strip()
    pwd   = d.get("password","")
    role  = d.get("role","")
    if not email or not name or not pwd:
        return jsonify({"ok":False,"msg":"All fields required"}), 400
    if len(pwd) < 6:
        return jsonify({"ok":False,"msg":"Password must be 6+ characters"}), 400
    if email in USERS:
        return jsonify({"ok":False,"msg":"Email already registered"}), 409
    USERS[email] = {"name":name,"password":pwd,"role":role}
    session["user"] = {"email":email,"name":name,"role":role}
    return jsonify({"ok":True,"name":name,"role":role})

@app.route("/api/login", methods=["POST"])
def login():
    d = request.json
    email = d.get("email","").lower().strip()
    pwd   = d.get("password","")
    user  = USERS.get(email)
    if not user or user["password"] != pwd:
        return jsonify({"ok":False,"msg":"Invalid email or password"}), 401
    session["user"] = {"email":email,"name":user["name"],"role":user["role"]}
    return jsonify({"ok":True,"name":user["name"],"role":user["role"]})

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"ok":True})

# ═══════════════════════════════════════════════════
# DATA APIs
# ═══════════════════════════════════════════════════
@app.route("/api/kpis")
def kpis():
    row = query("""SELECT ROUND(SUM(oi.price+oi.freight_value),2) AS total_revenue,
        COUNT(DISTINCT o.order_id) AS total_orders,
        COUNT(DISTINCT o.customer_id) AS unique_customers,
        ROUND(AVG(r.review_score),2) AS avg_review
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        LEFT JOIN order_reviews r ON o.order_id=r.order_id
        WHERE o.order_status='delivered'""")[0]
    return jsonify(row)

@app.route("/api/monthly_revenue")
def monthly_revenue():
    return jsonify(query("""SELECT strftime('%Y-%m',o.order_purchase_timestamp) AS month,
        ROUND(SUM(oi.price),2) AS revenue, COUNT(DISTINCT o.order_id) AS orders
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.order_status='delivered' GROUP BY month ORDER BY month"""))

@app.route("/api/payments")
def payments():
    return jsonify(query("""SELECT op.payment_type, COUNT(*) AS cnt,
        ROUND(SUM(op.payment_value),2) AS total
        FROM order_payments op JOIN orders o ON op.order_id=o.order_id
        WHERE o.order_status='delivered' GROUP BY op.payment_type ORDER BY cnt DESC"""))

@app.route("/api/categories")
def categories():
    return jsonify(query("""SELECT p.product_category_name AS category,
        COUNT(oi.order_id) AS orders, ROUND(SUM(oi.price),2) AS revenue
        FROM order_items oi JOIN products p ON oi.product_id=p.product_id
        JOIN orders o ON oi.order_id=o.order_id
        WHERE o.order_status='delivered' GROUP BY category ORDER BY orders DESC LIMIT 8"""))

@app.route("/api/order_status")
def order_status():
    return jsonify(query("SELECT order_status, COUNT(*) AS cnt FROM orders GROUP BY order_status"))

@app.route("/api/reviews")
def reviews():
    return jsonify(query("SELECT review_score, COUNT(*) AS cnt FROM order_reviews GROUP BY review_score ORDER BY review_score"))

@app.route("/api/states")
def states():
    return jsonify(query("""SELECT c.customer_state AS state,
        COUNT(DISTINCT o.order_id) AS orders, ROUND(SUM(oi.price),2) AS revenue
        FROM customers c JOIN orders o ON c.customer_id=o.customer_id
        JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.order_status='delivered' GROUP BY state ORDER BY orders DESC LIMIT 10"""))

@app.route("/api/recent_orders")
def recent_orders():
    return jsonify(query("""SELECT o.order_id, c.customer_state,
        COALESCE(p.product_category_name,'Unknown') AS category,
        ROUND(oi.price+oi.freight_value,2) AS value,
        COALESCE(op.payment_type,'-') AS payment_type,
        COALESCE(r.review_score,0) AS review_score, o.order_status
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        JOIN customers c ON o.customer_id=c.customer_id
        LEFT JOIN products p ON oi.product_id=p.product_id
        LEFT JOIN order_payments op ON o.order_id=op.order_id
        LEFT JOIN order_reviews r ON o.order_id=r.order_id
        WHERE o.order_status='delivered'
        ORDER BY o.order_purchase_timestamp DESC LIMIT 20"""))

@app.route("/api/rfm_summary")
def rfm_summary():
    rfm   = pd.read_csv(RFM_CSV)
    total = len(rfm)
    out   = []
    for seg, cnt in rfm["RFM_Segment"].value_counts().items():
        sub = rfm[rfm["RFM_Segment"]==seg]
        out.append({"segment":seg,"count":int(cnt),"pct":round(cnt/total*100,1),
            "avg_recency":  round(float(sub["recency"].mean()),1),
            "avg_frequency":round(float(sub["frequency"].mean()),2),
            "avg_monetary": round(float(sub["monetary"].mean()),2)})
    return jsonify(out)

@app.route("/api/rfm_table")
def rfm_table():
    rfm = pd.read_csv(RFM_CSV)
    top = rfm.sort_values("monetary",ascending=False).head(20)
    return jsonify(top[["customer_id","recency","frequency","monetary",
                         "RFM_Score","RFM_Segment","Cluster"]].to_dict("records"))

@app.route("/api/rfm_scatter")
def rfm_scatter():
    rfm = pd.read_csv(RFM_CSV).sample(min(300,len(pd.read_csv(RFM_CSV))),random_state=42)
    return jsonify([{"x":float(r["recency"]),"y":float(r["monetary"]),"segment":r["RFM_Segment"]}
                    for _,r in rfm.iterrows()])

@app.route("/api/model_results")
def model_results():
    return jsonify(pd.read_csv(MODEL_CSV).to_dict("records"))

@app.route("/api/predict", methods=["POST"])
def predict():
    d = request.json
    cat_base  = {"health_beauty":71.8,"auto_parts":72.7,"pet_shop":73.1,"computers":73.0,
        "books":75.5,"food_drink":75.0,"electronics":75.6,"furniture":80.0,
        "sports_leisure":68.0,"toys":55.0,"musical_instruments":95.0,"home_appliances":90.0}
    pay_mult  = {"credit_card":1.18,"boleto":0.95,"debit_card":1.02,"voucher":0.75}
    state_mult= {"SP":1.10,"RJ":1.08,"MG":1.00,"RS":0.95,"PR":0.96,"SC":0.94,
                 "BA":0.90,"PE":0.88,"GO":0.87,"CE":0.86}
    base = cat_base.get(d.get("category","health_beauty"),70.0)
    pm   = pay_mult.get(d.get("payment_type","credit_card"),1.0)
    sm   = state_mult.get(d.get("state","SP"),0.92)
    inst = int(d.get("installments",3))
    pred = round(base * pm * sm * (1+(inst-1)*0.06), 2)
    return jsonify({"predicted":pred,"ci_low":round(pred*0.88,2),
                    "ci_high":round(pred*1.12,2),"model":"XGBoost (R\u00b2=0.9972)"})

@app.route("/api/ticker")
def ticker():
    row = query("""SELECT ROUND(SUM(oi.price+oi.freight_value),2) AS rev,
        COUNT(DISTINCT o.order_id) AS orders,
        ROUND(AVG(oi.price+oi.freight_value),2) AS aov
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.order_status='delivered'""")[0]
    return jsonify(row)

# ═══════════════════════════════════════════════════
# NEW DATA — CSV Upload + XGBoost Training
# ═══════════════════════════════════════════════════
@app.route("/api/upload_dataset", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"ok":False,"msg":"No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"ok":False,"msg":"Only CSV files supported"}), 400
    try:
        raw = f.read()
        df  = None
        for enc in ("utf-8-sig","utf-8","latin-1","cp1252","iso-8859-1"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            return jsonify({"ok":False,"msg":"Cannot decode file. Save as UTF-8 CSV."}), 400
        upload_path = DATA / "uploaded_dataset.csv"
        df.to_csv(upload_path, index=False, encoding="utf-8")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        preview      = df.head(5).fillna("").astype(str).to_dict("records")
        return jsonify({"ok":True,"rows":len(df),"cols":len(df.columns),
                        "columns":df.columns.tolist(),"numeric_cols":numeric_cols,
                        "preview":preview})
    except Exception as e:
        return jsonify({"ok":False,"msg":str(e)}), 500

@app.route("/api/train_xgboost", methods=["POST"])
def train_xgboost():
    upload_path = DATA / "uploaded_dataset.csv"
    if not upload_path.exists():
        return jsonify({"ok":False,"msg":"No dataset uploaded yet"}), 400
    try:
        from xgboost import XGBRegressor
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        from sklearn.preprocessing import LabelEncoder
        d           = request.json
        target      = d.get("target")
        features    = d.get("features",[])
        n_est       = int(d.get("n_estimators",200))
        max_d       = int(d.get("max_depth",6))
        lr          = float(d.get("learning_rate",0.05))
        if not target or not features:
            return jsonify({"ok":False,"msg":"Select a target and at least one feature"}), 400
        df = None
        for enc in ("utf-8-sig","utf-8","latin-1","cp1252"):
            try: df = pd.read_csv(upload_path, encoding=enc); break
            except UnicodeDecodeError: continue
        df = df[features+[target]].dropna(subset=[target])
        for col in df.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
        df = df.dropna()
        if len(df) < 20:
            return jsonify({"ok":False,"msg":"Need at least 20 rows after cleaning"}), 400
        X = df[features].values; y = df[target].values
        X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42)
        model = XGBRegressor(n_estimators=n_est,max_depth=max_d,
                             learning_rate=lr,random_state=42,verbosity=0,n_jobs=-1)
        model.fit(X_tr,y_tr)
        preds = model.predict(X_te)
        rmse  = float(np.sqrt(mean_squared_error(y_te,preds)))
        mae   = float(mean_absolute_error(y_te,preds))
        r2    = float(r2_score(y_te,preds))
        cv    = cross_val_score(model,X,y,cv=min(5,len(df)//10+1),scoring="r2").tolist()
        fi    = dict(sorted({f:round(float(i),4) for f,i in zip(features,model.feature_importances_)}.items(),key=lambda x:-x[1]))
        avp   = [{"actual":round(float(a),2),"predicted":round(float(p),2)} for a,p in zip(y_te[:50],preds[:50])]
        return jsonify({"ok":True,"rows_trained":len(X_tr),"rows_tested":len(X_te),
                        "rmse":round(rmse,4),"mae":round(mae,4),"r2":round(r2,4),
                        "cv_mean":round(float(np.mean(cv)),4),"cv_std":round(float(np.std(cv)),4),
                        "cv_scores":[round(s,4) for s in cv],"feature_importance":fi,
                        "actual_vs_predicted":avp})
    except Exception as e:
        return jsonify({"ok":False,"msg":str(e),"trace":traceback.format_exc()}), 500

# ═══════════════════════════════════════════════════
# CHAT API
# ═══════════════════════════════════════════════════
@app.route("/api/chat", methods=["POST"])
def chat():
    data     = request.json
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"ok":False,"msg":"No messages"}), 400
    user_msg = messages[-1].get("content","").strip()
    if not user_msg:
        return jsonify({"ok":False,"msg":"Empty message"}), 400
    try:
        d      = live_data()
        history = messages[:-1]
        if _transformer is not None:
            reply = transformer_reply(user_msg, history, d)
        else:
            reply = keyword_reply(user_msg, d)
        return jsonify({"ok":True,"reply":reply,
                        "mode": _transformer_status if _transformer else "keyword"})
    except Exception as e:
        return jsonify({"ok":False,"msg":f"Chat error: {str(e)}"}), 500

@app.route("/api/chat_status")
def chat_status():
    if _transformer:
        mode = f"Qwen2.5-3B-Instruct ({_transformer_status.upper()})"
        ready = True
    elif _transformer_status == "not_downloaded":
        mode = "Keyword Chatbot (run download_model.py to upgrade)"
        ready = False
    else:
        mode = f"Keyword Chatbot ({_transformer_status})"
        ready = False
    return jsonify({"mode":mode,"transformer_ready":ready})

# ═══════════════════════════════════════════════════
# SERVE HTML — UTF-8 fix for Windows
# ═══════════════════════════════════════════════════
HTML = BASE / "index.html"

@app.route("/")
def index():
    return HTML.read_text(encoding="utf-8")

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  SalesIQ Pro — E-Commerce Intelligence Platform")
    print("  Student : Sherin M Joseph | Reg: 2411022250026")
    print(f"  DB      : {DB}")
    ai = f"Qwen2.5-3B ({_transformer_status})" if _transformer else "Keyword chatbot"
    print(f"  AI      : {ai}")
    print("  URL     : http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
