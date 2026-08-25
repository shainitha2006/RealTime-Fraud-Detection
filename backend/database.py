from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'sentinelpay.db')}")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class TransactionRecord(Base):
    __tablename__ = "transactions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    card_id: Mapped[str] = mapped_column(String(64), index=True)
    amount: Mapped[float] = mapped_column(Float)
    country: Mapped[str] = mapped_column(String(80))
    city: Mapped[str] = mapped_column(String(80))
    lat: Mapped[float] = mapped_column(Float, default=0.0)
    lon: Mapped[float] = mapped_column(Float, default=0.0)
    merchant: Mapped[str] = mapped_column(String(120))
    merchant_category: Mapped[str] = mapped_column(String(80))
    device_id: Mapped[str] = mapped_column(String(120))
    channel: Mapped[str] = mapped_column(String(40))
    transaction_type: Mapped[str] = mapped_column(String(40))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    risk_score: Mapped[int] = mapped_column(Integer)
    risk_level: Mapped[str] = mapped_column(String(20))
    verdict: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    reasons: Mapped[str] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text)
    model_scores: Mapped[str] = mapped_column(Text)
    payment_status: Mapped[str] = mapped_column(String(20), default="SUCCESS")
    attempt_number: Mapped[int] = mapped_column(Integer, default=1)
    payment_reference: Mapped[str] = mapped_column(String(64), default="")
    previous_transaction_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    previous_transaction_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    previous_transaction_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    minutes_since_previous_transaction: Mapped[float | None] = mapped_column(Float, nullable=True)
    repeated_amount_match: Mapped[bool] = mapped_column(default=False)
    duplicate_credit_risk: Mapped[bool] = mapped_column(default=False)
    ground_truth_fraud: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dataset_source: Mapped[str] = mapped_column(String(120), default="live")
    account_profile_type: Mapped[str] = mapped_column(String(80), default="behavioral")
    stream_position: Mapped[int | None] = mapped_column(Integer, nullable=True)


class AlertRecord(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(32), index=True)
    severity: Mapped[str] = mapped_column(String(20))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(20), default="OPEN")


def init_db():
    Base.metadata.create_all(engine)


def save_result(result: dict[str, Any]):
    with SessionLocal() as db:
        row = TransactionRecord(
            id=result["id"], card_id=result["card_id"], amount=result["amount"], country=result["country"], city=result["city"],
            lat=result.get("lat", 0.0), lon=result.get("lon", 0.0), merchant=result["merchant"],
            merchant_category=result.get("merchant_category", "General"), device_id=result.get("device_id", "unknown"),
            channel=result["channel"], transaction_type=result.get("transaction_type", "PURCHASE"),
            timestamp=datetime.fromisoformat(result["timestamp"]), risk_score=result["risk_score"], risk_level=result["risk_level"],
            verdict=result["verdict"], confidence=result["confidence"], latency_ms=result["latency_ms"],
            reasons=json.dumps(result.get("reasons", [])), explanation=json.dumps(result.get("explanation", {})),
            model_scores=json.dumps(result.get("model_scores", {})), payment_status=result.get("payment_status", "SUCCESS"),
            attempt_number=result.get("attempt_number", 1), payment_reference=result.get("payment_reference", ""),
            previous_transaction_id=result.get("previous_transaction_id"), previous_transaction_timestamp=result.get("previous_transaction_timestamp"),
            previous_transaction_amount=result.get("previous_transaction_amount"), minutes_since_previous_transaction=result.get("minutes_since_previous_transaction"),
            repeated_amount_match=result.get("repeated_amount_match", False), duplicate_credit_risk=result.get("duplicate_credit_risk", False),
            ground_truth_fraud=result.get("ground_truth_fraud"), dataset_source=result.get("dataset_source", "live"),
            account_profile_type=result.get("account_profile_type", "behavioral"), stream_position=result.get("stream_position"),
        )
        db.merge(row)
        if result["verdict"] in {"BLOCK", "REVIEW"}:
            db.add(AlertRecord(
                transaction_id=result["id"], severity=result["risk_level"],
                message=f"{result['risk_level']} risk transaction — {result['verdict']}",
                created_at=datetime.now().astimezone(), status="OPEN",
            ))
        db.commit()


def _row_to_dict(r):
    d = {c.name: getattr(r, c.name) for c in r.__table__.columns}
    d["reasons"] = json.loads(d["reasons"] or "[]")
    d["explanation"] = json.loads(d["explanation"] or "{}")
    d["model_scores"] = json.loads(d["model_scores"] or "{}")
    d["score"] = d["risk_score"]
    d["decision"] = d["verdict"]
    d["prediction"] = "FRAUD" if d["verdict"] == "BLOCK" else "GENUINE"
    d["timestamp"] = d["timestamp"].isoformat() if d["timestamp"] else None
    return d


def recent_transactions(limit=100):
    """Return the newest transactions, in chronological order.

    We first select the newest ``limit`` rows and then reverse them for
    chronological display. This prevents analytics/risk-entity endpoints
    from accidentally using the oldest transactions in the database while
    preserving the UI's oldest-to-newest presentation order.
    """
    limit = max(int(limit), 1)
    with SessionLocal() as db:
        rows = (
            db.query(TransactionRecord)
            .order_by(desc(TransactionRecord.timestamp), desc(TransactionRecord.stream_position))
            .limit(limit)
            .all()
        )
        rows.reverse()
        return [_row_to_dict(r) for r in rows]


def get_transaction(txn_id):
    with SessionLocal() as db:
        row = db.get(TransactionRecord, txn_id)
        return _row_to_dict(row) if row else None


def recent_alerts(limit=100):
    """Return the newest alert window in chronological (oldest -> newest) order."""
    limit = max(int(limit), 1)
    with SessionLocal() as db:
        rows = (
            db.query(AlertRecord)
            .order_by(AlertRecord.created_at.desc(), AlertRecord.id.desc())
            .limit(limit)
            .all()
        )
        rows.reverse()
        return [{
            "id": r.id,
            "transaction_id": r.transaction_id,
            "severity": r.severity,
            "message": r.message,
            "created_at": r.created_at.isoformat(),
            "status": r.status,
        } for r in rows]
