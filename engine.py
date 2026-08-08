"""
Core resolution engine for the Zepto Support Ticket Manager.
Kept separate from app.py so the decision logic can be tested without Streamlit.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- Tunable thresholds -----------------------------------------------
CONFIDENCE_THRESHOLD = 0.52   # min agreement among precedents to auto-resolve
                               # (kept just above 0.50 so an exact 50/50 historical
                               # split among precedents is always queued for a human)
NEAR_DUP_SIM = 0.85           # similarity above this = "essentially the same ticket"
NOVEL_SIM = 0.30              # similarity below this = "no real precedent, must go to human"
MIN_POOL_SIZE = 5             # if too few near-duplicates, fall back to top-N by similarity

# Only these action types are ever simulated/auto-resolved. escalation and
# apology_no_action explicitly require a human per the problem statement
# ("auto-resolve ... refund/redelivery/coupon").
AUTO_ELIGIBLE_ACTIONS = {"full_refund", "partial_refund", "refund_reissue", "redelivery", "coupon"}


def load_data(data_dir="."):
    resolved = pd.read_csv(f"{data_dir}/resolved_tickets.csv")
    new = pd.read_csv(f"{data_dir}/new_tickets.csv")
    orders = pd.read_csv(f"{data_dir}/orders_context.csv")
    return resolved, new, orders


def build_similarity_index(resolved: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words="english")
    resolved_vecs = vectorizer.fit_transform(resolved["description"])
    return vectorizer, resolved_vecs


def simulate_action(action: str, order_value: float):
    """Turn a historical action label into a concrete simulated outcome,
    capped so a refund/coupon can never exceed the order's value."""
    if action in ("full_refund", "refund_reissue"):
        amt = round(order_value)
        return "refund", min(amt, order_value)
    if action == "partial_refund":
        amt = round(order_value * 0.5)
        return "refund", min(amt, order_value)
    if action == "coupon":
        amt = round(min(75, order_value * 0.15))
        return "coupon", min(amt, order_value)
    if action == "redelivery":
        return "redelivery", None
    return None, None  # escalation / apology_no_action -> no simulated amount


def analyze_ticket(ticket_row, resolved: pd.DataFrame, sims_row, order_row):
    """
    Returns a dict describing the decision for one new ticket:
    decision ('auto'/'human'), action, confidence, simulated outcome,
    top-3 precedents for display, and human-readable reasons.
    """
    order_idx_desc = sims_row.argsort()[::-1]
    top3_idx = order_idx_desc[:3]
    top3 = resolved.iloc[top3_idx].copy()
    top3["similarity"] = sims_row[top3_idx]

    max_sim = sims_row[order_idx_desc[0]]
    reasons = []

    if max_sim < NOVEL_SIM:
        return {
            "decision": "human",
            "action": None,
            "confidence": round(float(max_sim), 2),
            "sim_type": None,
            "amount": None,
            "top3": top3,
            "reasons": ["No similar past ticket found — this looks novel."],
        }

    # Precedent pool: prefer near-duplicate tickets; fall back to top-N by similarity
    pool_idx = [i for i in order_idx_desc if sims_row[i] >= NEAR_DUP_SIM]
    if len(pool_idx) < MIN_POOL_SIZE:
        pool_idx = list(order_idx_desc[:MIN_POOL_SIZE])
    pool_actions = resolved.iloc[pool_idx]["resolution_action"]

    majority_action = pool_actions.mode().iloc[0]
    majority_count = int((pool_actions == majority_action).sum())
    confidence = majority_count / len(pool_actions)

    auto_ok = True

    if majority_action not in AUTO_ELIGIBLE_ACTIONS:
        auto_ok = False
        reasons.append(f"'{majority_action}' requires a human decision, not just refund/redelivery/coupon.")

    if confidence < CONFIDENCE_THRESHOLD:
        auto_ok = False
        reasons.append(f"Precedents disagree — only {confidence:.0%} used the same action.")

    sim_type, amount = simulate_action(majority_action, order_row["value_inr"])

    if sim_type == "redelivery" and order_row["delivery_status"] == "cancelled":
        auto_ok = False
        reasons.append("Order was cancelled — cannot trigger a redelivery.")

    if sim_type in ("refund", "coupon") and amount is not None and amount > order_row["value_inr"]:
        amount = order_row["value_inr"]
        reasons.append("Refund amount capped at order value.")

    if not reasons:
        reasons.append(f"{confidence:.0%} of {len(pool_actions)} similar precedents agree on this action.")

    return {
        "decision": "auto" if auto_ok else "human",
        "action": majority_action,
        "confidence": round(float(confidence), 2),
        "sim_type": sim_type,
        "amount": amount,
        "top3": top3,
        "reasons": reasons,
    }


def draft_reply(ticket_desc, order_id, result):
    ids = ", ".join(result["top3"]["ticket_id"].tolist())
    if result["decision"] == "auto":
        if result["sim_type"] == "redelivery":
            return (f"Hi! Sorry about the trouble with your order ({order_id}). "
                     f"We're sending a replacement right away — this matches how we resolved "
                     f"similar reports before (ref: {ids}).")
        if result["sim_type"] == "refund":
            return (f"Hi! We've refunded ₹{result['amount']:.0f} to your original payment method "
                     f"for order {order_id}. This is consistent with how we resolved similar cases "
                     f"before (ref: {ids}).")
        if result["sim_type"] == "coupon":
            return (f"Hi! As an apology for the issue with order {order_id}, we've added a ₹{result['amount']:.0f} "
                     f"coupon to your account — the same way we handled similar cases before (ref: {ids}).")
    return (f"Hi! Thanks for letting us know about order {order_id}. We've found some similar past cases "
            f"(ref: {ids}) but a member of our support team will review this personally to make sure "
            f"we get it right, and will follow up shortly.")


def run_all(data_dir="."):
    """Convenience function: analyze every new ticket. Used by app.py and for testing."""
    resolved, new, orders = load_data(data_dir)
    vectorizer, resolved_vecs = build_similarity_index(resolved)
    new_vecs = vectorizer.transform(new["description"])
    sims = cosine_similarity(new_vecs, resolved_vecs)

    results = []
    for i, ticket_row in new.iterrows():
        order_row = orders[orders["order_id"] == ticket_row["order_id"]]
        if order_row.empty:
            continue
        order_row = order_row.iloc[0]
        result = analyze_ticket(ticket_row, resolved, sims[i], order_row)
        result["ticket_id"] = ticket_row["ticket_id"]
        result["description"] = ticket_row["description"]
        result["order_id"] = ticket_row["order_id"]
        result["reply"] = draft_reply(ticket_row["description"], ticket_row["order_id"], result)
        results.append(result)
    return results
