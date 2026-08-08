import streamlit as st
import pandas as pd
import engine

st.set_page_config(page_title="Zepto Support Ticket Manager", layout="wide")

st.title("🎫 Zepto Support Ticket Manager")
st.caption("Matches new tickets to resolved history, auto-resolves when confident, "
           "and queues the rest for a human — with precedents attached either way.")

# ---------------- Sidebar controls ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Confidence threshold to auto-resolve",
        min_value=0.50, max_value=0.90, value=engine.CONFIDENCE_THRESHOLD, step=0.01,
        help="Minimum fraction of similar past tickets that must agree on the same "
             "action before the system will act on its own.",
    )
    engine.CONFIDENCE_THRESHOLD = threshold
    st.markdown("---")
    st.markdown(
        "**How confidence is computed:** every new ticket is compared to all "
        "resolved tickets (TF-IDF + cosine similarity). Its full set of near-duplicate "
        "precedents is pulled, and confidence = the share of those precedents that "
        "took the *same* action. Only refund / redelivery / coupon actions are ever "
        "auto-resolved — escalations and apologies always go to a human."
    )

if "overrides" not in st.session_state:
    st.session_state.overrides = {}   # ticket_id -> "auto" | "human" (manual override)

# ---------------- Run engine ----------------
@st.cache_data
def load_and_analyze(threshold):
    return engine.run_all(".")

results = load_and_analyze(threshold)

# apply any human overrides from this session
for r in results:
    if r["ticket_id"] in st.session_state.overrides:
        r["decision"] = st.session_state.overrides[r["ticket_id"]]

auto_tickets = [r for r in results if r["decision"] == "auto"]
human_tickets = [r for r in results if r["decision"] == "human"]

# ---------------- Summary ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Total tickets", len(results))
c2.metric("✅ Auto-resolved", len(auto_tickets))
c3.metric("🧑‍💻 Needs human", len(human_tickets))

st.markdown("---")


def render_ticket_card(r, lane):
    with st.container(border=True):
        top = f"**{r['ticket_id']}** · {r['description']}"
        if r["action"]:
            top += f"  → `{r['action']}`"
        st.markdown(top)
        st.caption(f"Order: {r['order_id']} · Confidence: {r['confidence']:.0%}")

        if r["amount"] is not None:
            st.markdown(f"💰 Simulated amount: **₹{r['amount']:.0f}**")

        with st.expander("Top-3 similar past tickets"):
            show = r["top3"][["ticket_id", "resolution_action", "resolution_note", "similarity"]].copy()
            show["similarity"] = (show["similarity"] * 100).round(0).astype(int).astype(str) + "%"
            st.dataframe(show, hide_index=True, use_container_width=True)

        st.markdown("**Why this decision:**")
        for reason in r["reasons"]:
            st.write(f"- {reason}")

        st.markdown("**Drafted reply:**")
        st.info(r["reply"])

        col_a, col_b = st.columns(2)
        if lane == "human":
            if col_a.button("✅ Approve & auto-resolve", key=f"approve_{r['ticket_id']}"):
                st.session_state.overrides[r["ticket_id"]] = "auto"
                st.rerun()
        else:
            if col_a.button("↩️ Send to human instead", key=f"revert_{r['ticket_id']}"):
                st.session_state.overrides[r["ticket_id"]] = "human"
                st.rerun()


col_auto, col_human = st.columns(2)

with col_auto:
    st.subheader(f"✅ Auto-Resolved ({len(auto_tickets)})")
    for r in auto_tickets:
        render_ticket_card(r, "auto")

with col_human:
    st.subheader(f"🧑‍💻 Needs Human ({len(human_tickets)})")
    for r in human_tickets:
        render_ticket_card(r, "human")

# ---------------- Decision log / export ----------------
st.markdown("---")
st.subheader("📋 Decision log")

log_df = pd.DataFrame([{
    "ticket_id": r["ticket_id"],
    "order_id": r["order_id"],
    "description": r["description"],
    "decision": r["decision"],
    "action": r["action"],
    "confidence": r["confidence"],
    "amount": r["amount"],
    "reasons": "; ".join(r["reasons"]),
    "overridden": r["ticket_id"] in st.session_state.overrides,
} for r in results])

st.dataframe(log_df, hide_index=True, use_container_width=True)
st.download_button(
    "⬇️ Download decision log (CSV)",
    log_df.to_csv(index=False).encode("utf-8"),
    file_name="ticket_decisions.csv",
    mime="text/csv",
)
