# Zepto Support Ticket Manager

Built for the DigiPlus IT Agentic AI Hackathon (Thakur College of Engineering & Technology).

Matches every new support ticket against resolved-ticket history, auto-resolves it
the same way when the history is confident and consistent, and queues it for a
human — with the precedent tickets and reasoning attached — when it isn't.

## How it works

1. **Similarity search** — TF-IDF + cosine similarity over `resolved_tickets.csv`
   descriptions finds the tickets most like the new one.
2. **Confidence** — rather than looking only at the top-3 matches (which can tie
   arbitrarily on near-identical text), the engine pulls the *full* pool of
   near-duplicate precedents and computes what fraction of them share the same
   resolution action. That fraction is the confidence score.
3. **Decision** — a ticket is auto-resolved only if:
   - confidence ≥ threshold (default 0.52, adjustable in the sidebar),
   - the action is a refund, redelivery, or coupon (escalations and apologies
     always go to a human), and
   - order context doesn't block it (e.g. no redelivery on a cancelled order,
     refunds/coupons never exceed the order value).
4. **Reply drafting** — a templated reply is generated either way, citing the
   ticket IDs of the precedents used.
5. Every decision, its confidence, and its reasoning are logged and downloadable
   as CSV from the app.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` — Streamlit UI (two-lane board)
- `engine.py` — similarity search + decision logic (framework-independent, testable on its own)
- `resolved_tickets.csv`, `new_tickets.csv`, `orders_context.csv` — data

## Deploy

Push this folder to a public GitHub repo, then deploy for free on
[Streamlit Community Cloud](https://streamlit.io/cloud) by pointing it at `app.py`.
