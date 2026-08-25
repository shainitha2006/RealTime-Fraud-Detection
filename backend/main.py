from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .database import get_transaction, init_db, recent_alerts, recent_transactions, save_result
from .generator import BroadcastManager, start_background_stream
from .models import Channel, PaymentStatus, Transaction
from .scoring import FraudScoringService


scoring_service = FraudScoringService()
broadcast_manager = BroadcastManager(replay_size=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    broadcast_manager.bind_loop(asyncio.get_running_loop())
    start_background_stream(broadcast_manager, scoring_service)
    yield


app = FastAPI(
    title="FraudWithLive — Real-Time Credit Card Fraud Detection",
    version="3.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class TransactionRequest(BaseModel):
    card_id: str = Field(min_length=2, max_length=64)
    merchant: str = "Online Merchant"
    amount: float = Field(gt=0)
    city: str = "Hyderabad"
    country: str = "India"
    lat: float = 17.3850
    lon: float = 78.4867
    timestamp: datetime | None = None
    channel: Channel = Channel.CARD_NOT_PRESENT
    device_id: str = "known-device"
    merchant_category: str = "General"
    transaction_type: str = "PURCHASE"
    payment_status: PaymentStatus = PaymentStatus.SUCCESS
    attempt_number: int = Field(default=1, ge=1, le=20)
    payment_reference: str | None = None


def build_transaction(request: TransactionRequest) -> Transaction:
    return Transaction(
        card_id=request.card_id,
        merchant=request.merchant,
        amount=request.amount,
        city=request.city,
        country=request.country,
        lat=request.lat,
        lon=request.lon,
        timestamp=request.timestamp or datetime.now(timezone.utc),
        channel=request.channel,
        device_id=request.device_id,
        merchant_category=request.merchant_category,
        transaction_type=request.transaction_type,
        payment_status=request.payment_status.value,
        attempt_number=request.attempt_number,
        payment_reference=request.payment_reference or uuid.uuid4().hex[:12],
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "fraudwithlive", "stream": "sse", "models": ["XGBoost", "Isolation Forest", "Threshold Tuning"]}


@app.get("/api/v1/model-info")
async def model_info():
    return scoring_service.ml_engine.dataset_info()


@app.post("/api/v1/transactions/analyze")
async def analyze(request: TransactionRequest):
    result = scoring_service.score(build_transaction(request)).to_dict()
    save_result(result)
    return result


@app.post("/api/v1/simulator")
async def simulator(request: TransactionRequest):
    return await analyze(request)


@app.get("/api/v1/transactions")
async def transactions(limit: int = 100):
    return recent_transactions(min(max(limit, 1), 5000))


@app.get("/api/v1/transactions/{txn_id}")
async def transaction_detail(txn_id: str):
    result = get_transaction(txn_id)
    if not result:
        raise HTTPException(404, "Transaction not found")
    return result


@app.get("/api/v1/alerts")
async def alerts(limit: int = 100):
    return recent_alerts(min(max(limit, 1), 5000))


@app.get("/api/v1/risk-entities")
async def risk_entities(limit: int = 20):
    rows = recent_transactions(5000)
    grouped = {}
    for row in rows:
        key = row.get("card_id", "unknown")
        item = grouped.setdefault(
            key,
            {"card_id": key, "flags": 0, "blocked": 0, "review": 0, "transactions": 0, "max_risk": 0, "fraud_labels": 0},
        )
        item["transactions"] += 1
        item["flags"] += int(row.get("verdict") != "APPROVE")
        item["blocked"] += int(row.get("verdict") == "BLOCK")
        item["review"] += int(row.get("verdict") == "REVIEW")
        item["max_risk"] = max(item["max_risk"], int(row.get("risk_score", 0)))
        item["fraud_labels"] += int(row.get("ground_truth_fraud") or 0)
    result = sorted(grouped.values(), key=lambda x: (x["blocked"], x["max_risk"], x["flags"]), reverse=True)
    return result[: min(max(limit, 1), 100)]


@app.get("/api/v1/analytics")
async def analytics():
    rows = recent_transactions(1000)
    total = len(rows)
    blocked = sum(r["verdict"] == "BLOCK" for r in rows)
    review = sum(r["verdict"] == "REVIEW" for r in rows)
    approved = total - blocked - review
    latencies = [float(r.get("latency_ms", 0)) for r in rows if r.get("latency_ms") is not None]
    info = scoring_service.ml_engine.dataset_info()
    return {
        "total": total,
        "approved": approved,
        "review": review,
        "blocked": blocked,
        "fraud_rate": round((blocked + review) / total * 100, 2) if total else 0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "under_50ms": sum(x < 50 for x in latencies) / len(latencies) * 100 if latencies else 0,
        "real_dataset": {"rows": info["rows"], "fraud_rows": info["fraud_rows"], "fraud_rate_percent": info["fraud_rate_percent"]},
        "validation": info["threshold_tuning"],
    }


@app.get("/stream")
async def stream(request: Request):
    queue = broadcast_manager.subscribe()

    async def event_source():
        try:
            yield "event: open\ndata: {}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    scored = await asyncio.wait_for(queue.get(), timeout=10)
                    yield f"data: {json.dumps(scored.to_dict())}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            broadcast_manager.unsubscribe(queue)

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
