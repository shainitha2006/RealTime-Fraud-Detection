from __future__ import annotations

import asyncio
import os
import threading
import time
from collections import deque
from typing import Generator

import pandas as pd

from .ml_engine import REAL_FEATURE_NAMES
from .models import Channel, PaymentStatus, ScoredTransaction, Transaction
from .scoring import FraudScoringService

# Dataset has no real location/channel/card identifiers.
# These are DEMONSTRATION proxy metadata only; the financial ML features remain real dataset values.
STREAM_INTERVAL_SECONDS = max(0.25, float(os.getenv("SENTINELPAY_STREAM_INTERVAL_SECONDS", "0.45")))

PROXY_LOCATIONS = [
    ("Hyderabad", "India", 17.3850, 78.4867),
    ("Mumbai", "India", 19.0760, 72.8777),
    ("Delhi", "India", 28.6139, 77.2090),
    ("Bengaluru", "India", 12.9716, 77.5946),
    ("London", "UK", 51.5074, -0.1278),
    ("New York", "USA", 40.7128, -74.0060),
    ("Toronto", "Canada", 43.6532, -79.3832),
    ("Singapore", "Singapore", 1.3521, 103.8198),
    ("Dubai", "UAE", 25.2048, 55.2708),
    ("Tokyo", "Japan", 35.6762, 139.6503),
    ("Sydney", "Australia", -33.8688, 151.2093),
    ("Berlin", "Germany", 52.5200, 13.4050),
]


# Demonstration merchant catalog.  The historical credit-card dataset does not
# contain merchant names/categories, so these are deterministic proxy fields
# used only to make the live dashboard realistic and varied.
MERCHANT_CATALOG = [
    ("Amazon", "E-commerce"),
    ("Flipkart", "E-commerce"),
    ("Walmart", "Retail"),
    ("Target", "Retail"),
    ("Best Buy", "Electronics"),
    ("Apple Store", "Electronics"),
    ("Uber", "Transport"),
    ("Swiggy", "Food Delivery"),
    ("Zomato", "Food Delivery"),
    ("Booking.com", "Travel"),
    ("Netflix", "Subscription"),
    ("Shell", "Fuel"),
    ("Myntra", "Fashion"),
    ("MakeMyTrip", "Travel"),
    ("Reliance Digital", "Electronics"),
    ("Airtel", "Telecom"),
]


def merchant_metadata(position: int) -> tuple[str, str]:
    return MERCHANT_CATALOG[(position - 1) % len(MERCHANT_CATALOG)]


def proxy_card_id(position: int) -> str:
    return f"CARD-PROXY-{((position - 1) // 12) + 1:04d}"


def transaction_generator(scoring_service: FraudScoringService) -> Generator[ScoredTransaction, None, None]:
    df = scoring_service.ml_engine.stream_df.copy()
    if df.empty:
        return

    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    stream_position = 0

    for source_index, row in df.iterrows():
            stream_position += 1
            city, country, lat, lon = PROXY_LOCATIONS[(stream_position - 1) % len(PROXY_LOCATIONS)]
            merchant, merchant_category = merchant_metadata(stream_position)

            raw = [float(row[c]) for c in REAL_FEATURE_NAMES]
            timestamp = (
                pd.Timestamp("2013-09-01", tz="UTC")
                + pd.to_timedelta(float(row["Time"]), unit="s")
            ).to_pydatetime()

            # Use stable proxy groups to make the online behavioral/rule engine meaningful.
            card_id = proxy_card_id(stream_position)
            channel = Channel.CARD_PRESENT if stream_position % 4 == 0 else Channel.CARD_NOT_PRESENT

            txn = Transaction(
                card_id=card_id,
                merchant=merchant,
                amount=round(float(row["Amount"]), 2),
                city=city,
                country=country,
                lat=lat,
                lon=lon,
                timestamp=timestamp,
                channel=channel,
                device_id=f"proxy-device-{((stream_position - 1) % 25) + 1:03d}",
                merchant_category=merchant_category,
                transaction_type="HISTORICAL_PURCHASE",
                payment_status=PaymentStatus.SUCCESS.value,
                attempt_number=1,
                payment_reference=f"hist_{stream_position:08d}",
                ml_features=raw,
                ground_truth_fraud=int(row["Class"]),
                dataset_source="ULB/Kaggle real historical dataset + demo proxy metadata",
                account_profile_type="deterministic_demo_proxy",
            )

            scored = scoring_service.score(txn)
            scored.stream_position = stream_position
            scored.source_row_index = int(source_index)
            yield scored
            if STREAM_INTERVAL_SECONDS:
                time.sleep(STREAM_INTERVAL_SECONDS)


class BroadcastManager:
    def __init__(self, replay_size: int = 100):
        self._subscribers: set[asyncio.Queue] = set()
        self._replay = deque(maxlen=replay_size)
        self._lock = threading.Lock()
        self._loop = None
        self._started = False

    def bind_loop(self, loop):
        self._loop = loop

    def subscribe(self):
        q = asyncio.Queue(maxsize=200)
        with self._lock:
            replay = list(self._replay)
            self._subscribers.add(q)
        # IMPORTANT: do not replay historical events to a newly connected
        # dashboard. Replay caused the UI to receive a burst of old events
        # and made the visible stream jump (for example 600 -> 700). A live
        # subscriber must receive only transactions generated after it connects.
        return q

    def unsubscribe(self, queue):
        with self._lock:
            self._subscribers.discard(queue)

    def publish(self, scored):
        with self._lock:
            self._replay.append(scored)
            queues = list(self._subscribers)
        if self._loop is None:
            return
        for q in queues:
            self._loop.call_soon_threadsafe(self._put, q, scored)

    @staticmethod
    def _put(q, scored):
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(scored)
        except asyncio.QueueFull:
            pass

    @property
    def started(self):
        return self._started

    @started.setter
    def started(self, value):
        self._started = value


def start_background_stream(manager: BroadcastManager, scoring_service: FraudScoringService):
    if manager.started:
        return None
    manager.started = True

    def run():
        from .database import save_result
        try:
            for scored in transaction_generator(scoring_service):
                payload = scored.to_dict()
                try:
                    save_result(payload)
                except Exception:
                    # Streaming must continue even if a database write is temporarily unavailable.
                    pass
                manager.publish(scored)
        except Exception as exc:
            print(f"Background stream stopped: {exc}")
            manager.started = False

    thread = threading.Thread(target=run, name="fraud-pseudo-stream", daemon=True)
    thread.start()
    return thread
