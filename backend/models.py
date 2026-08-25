from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import uuid


class Channel(str, Enum):
    CARD_PRESENT = "CARD_PRESENT"
    CARD_NOT_PRESENT = "CARD_NOT_PRESENT"


class PaymentStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


@dataclass
class Transaction:
    card_id: str
    merchant: str
    amount: float
    city: str
    country: str
    lat: float
    lon: float
    timestamp: datetime
    channel: Channel = Channel.CARD_NOT_PRESENT
    device_id: str = "known-device"
    merchant_category: str = "General"
    transaction_type: str = "PURCHASE"
    payment_status: str = PaymentStatus.SUCCESS.value
    attempt_number: int = 1
    payment_reference: str = ""
    ml_features: list[float] | None = None
    ground_truth_fraud: int | None = None
    dataset_source: str = "live"
    account_profile_type: str = "behavioral"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])


@dataclass
class ScoredTransaction:
    id: str
    card_id: str
    merchant: str
    amount: float
    city: str
    country: str
    lat: float
    lon: float
    channel: str
    device_id: str
    merchant_category: str
    transaction_type: str
    timestamp: str
    payment_status: str
    attempt_number: int
    payment_reference: str
    risk_score: int
    risk_level: str
    verdict: str
    decision: str
    prediction: str
    confidence: float
    latency_ms: float
    reasons: list[str]
    explanation: dict
    model_scores: dict
    rule_score: int = 0
    previous_transaction_id: str | None = None
    previous_transaction_timestamp: str | None = None
    previous_transaction_amount: float | None = None
    minutes_since_previous_transaction: float | None = None
    repeated_amount_match: bool = False
    duplicate_credit_risk: bool = False
    ground_truth_fraud: int | None = None
    dataset_source: str = "live"
    account_profile_type: str = "behavioral"
    stream_position: int | None = None
    source_row_index: int | None = None

    @classmethod
    def from_transaction(cls, txn: Transaction, **kwargs) -> "ScoredTransaction":
        return cls(
            id=txn.id,
            card_id=txn.card_id,
            merchant=txn.merchant,
            amount=txn.amount,
            city=txn.city,
            country=txn.country,
            lat=txn.lat,
            lon=txn.lon,
            channel=txn.channel.value if isinstance(txn.channel, Channel) else str(txn.channel),
            device_id=txn.device_id,
            merchant_category=txn.merchant_category,
            transaction_type=txn.transaction_type,
            timestamp=txn.timestamp.isoformat(),
            payment_status=txn.payment_status,
            attempt_number=txn.attempt_number,
            payment_reference=txn.payment_reference,
            **kwargs,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = self.risk_score
        d["decision"] = self.verdict
        d["fraud_detected_after_minutes"] = (
            self.minutes_since_previous_transaction
            if self.risk_level in {"MEDIUM", "HIGH"}
            else None
        )
        d["fraud_duration_seconds"] = (
            round(self.minutes_since_previous_transaction * 60, 3)
            if self.minutes_since_previous_transaction is not None
            and self.risk_level in {"MEDIUM", "HIGH"}
            else None
        )
        return d
