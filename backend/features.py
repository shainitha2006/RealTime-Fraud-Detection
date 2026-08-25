from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import mean, pstdev

from .models import Transaction


@dataclass
class CustomerProfile:
    card_id: str
    typical_country: str
    typical_city: str
    avg_amount: float
    amount_std: float
    typical_hour_start: int
    typical_hour_end: int
    known_devices: list[str]
    common_merchants: list[str]
    common_categories: list[str]
    transactions_per_day: float

    def to_dict(self):
        return self.__dict__.copy()


class CustomerProfileEngine:
    def build(self, txn: Transaction, history: list[Transaction]) -> CustomerProfile:
        if not history:
            return CustomerProfile(
                txn.card_id, txn.country, txn.city, max(txn.amount, 1.0), max(txn.amount * 0.5, 1.0),
                txn.timestamp.hour, txn.timestamp.hour, [txn.device_id], [txn.merchant],
                [txn.merchant_category], 1.0,
            )
        amounts = [x.amount for x in history]
        hours = [x.timestamp.hour for x in history]
        return CustomerProfile(
            txn.card_id,
            max(set(x.country for x in history), key=[x.country for x in history].count),
            max(set(x.city for x in history), key=[x.city for x in history].count),
            mean(amounts),
            max(pstdev(amounts), 1.0),
            min(hours), max(hours),
            list(dict.fromkeys(x.device_id for x in history)),
            list(dict.fromkeys(x.merchant for x in history)),
            list(dict.fromkeys(x.merchant_category for x in history)),
            max(len(history), 1),
        )


@dataclass
class FeatureResult:
    named: dict
    deviations: dict


class FeatureEngine:
    def transform(self, txn: Transaction, history: list[Transaction], profile: CustomerProfile) -> FeatureResult:
        avg = max(profile.avg_amount, 1.0)
        amount_ratio = txn.amount / avg
        z = abs(txn.amount - profile.avg_amount) / max(profile.amount_std, 1.0)
        recent_60 = sum(1 for x in history if 0 <= (txn.timestamp - x.timestamp).total_seconds() < 60)
        return FeatureResult(
            named={
                "amount_ratio": amount_ratio,
                "amount_zscore": z,
                "velocity_60s": recent_60,
                "foreign_location": int(txn.country != profile.typical_country),
                "unusual_time": int(not (profile.typical_hour_start <= txn.timestamp.hour <= profile.typical_hour_end)),
                "new_device": int(txn.device_id not in profile.known_devices),
                "merchant_deviation": int(txn.merchant not in profile.common_merchants),
                "category_deviation": int(txn.merchant_category not in profile.common_categories),
            },
            deviations={
                "Amount anomaly": min(100.0, z * 20),
                "Location anomaly": 100.0 if txn.country != profile.typical_country else 0.0,
                "Time anomaly": 100.0 if not (profile.typical_hour_start <= txn.timestamp.hour <= profile.typical_hour_end) else 0.0,
                "Device anomaly": 100.0 if txn.device_id not in profile.known_devices else 0.0,
                "Merchant anomaly": 100.0 if txn.merchant not in profile.common_merchants else 0.0,
            },
        )
