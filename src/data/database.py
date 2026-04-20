"""
Database module.

SQLAlchemy ORM models, database initialization, and query helpers
for asset operational history and risk predictions.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import List, Optional

from loguru import logger
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


def get_db_url() -> str:
    """Read DB URL from environment or fall back to SQLite."""
    return os.getenv("DB_URL", "sqlite:///data/assets.db")


# ── ORM Base ─────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class Asset(Base):
    """Represents a monitored asset (e.g. a turbofan engine)."""

    __tablename__ = "assets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    unit_id = Column(Integer, unique=True, nullable=False, index=True)
    name = Column(String(128), nullable=False)
    asset_type = Column(String(64), default="turbofan_engine")
    installed_at = Column(DateTime, default=datetime.utcnow)
    metadata_json = Column(Text, default="{}")

    def __repr__(self) -> str:
        return f"<Asset unit_id={self.unit_id} name={self.name!r}>"


class SensorReading(Base):
    """A single cycle's sensor snapshot for an asset."""

    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    unit_id = Column(Integer, nullable=False, index=True)
    cycle = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    op_1 = Column(Float)
    op_2 = Column(Float)
    op_3 = Column(Float)
    # Store remaining sensors as JSON blob for flexibility
    sensors_json = Column(Text)

    def __repr__(self) -> str:
        return f"<SensorReading unit_id={self.unit_id} cycle={self.cycle}>"


class RiskPrediction(Base):
    """Stored Mamba model risk predictions for an asset cycle."""

    __tablename__ = "risk_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    unit_id = Column(Integer, nullable=False, index=True)
    cycle = Column(Integer, nullable=False)
    predicted_rul = Column(Float, nullable=False)
    risk_score = Column(Float, nullable=False)  # 1 - (rul / max_rul)
    timestamp = Column(DateTime, default=datetime.utcnow)
    model_version = Column(String(32), default="1.0.0")

    def __repr__(self) -> str:
        return f"<RiskPrediction unit_id={self.unit_id} cycle={self.cycle} rul={self.predicted_rul:.1f}>"


class InterventionLog(Base):
    """Audit log of agent-generated intervention plans."""

    __tablename__ = "intervention_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    unit_id = Column(Integer, nullable=False, index=True)
    cycle = Column(Integer, nullable=False)
    risk_score = Column(Float)
    plan_text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<InterventionLog unit_id={self.unit_id} cycle={self.cycle}>"


# ── Engine / Session Factory ──────────────────────────────────────────

_engine = None
_SessionLocal = None


def init_db(db_url: Optional[str] = None) -> None:
    """
    Create all ORM tables and initialise the global session factory.

    Args:
        db_url: SQLAlchemy connection string. Defaults to env DB_URL.
    """
    global _engine, _SessionLocal

    db_url = db_url or get_db_url()

    # SQLite needs check_same_thread=False in single-process mode
    connect_args = {"check_same_thread": False, "timeout": 10} if db_url.startswith("sqlite") else {}
    _engine = create_engine(db_url, connect_args=connect_args, echo=False, pool_pre_ping=True)
    Base.metadata.create_all(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    logger.info(f"Database initialised: {db_url}")


def get_session() -> Session:
    """Return a new SQLAlchemy Session. Caller is responsible for closing."""
    if _SessionLocal is None:
        init_db()
    return _SessionLocal()


# ── Query Helpers ─────────────────────────────────────────────────────

def get_asset(unit_id: int) -> Optional[Asset]:
    """Fetch an Asset record by unit_id."""
    with get_session() as session:
        return session.execute(select(Asset).where(Asset.unit_id == unit_id)).scalar_one_or_none()


def get_asset_history(unit_id: int, last_n: int = 50) -> List[SensorReading]:
    """
    Retrieve the most recent *last_n* sensor readings for a unit.

    Args:
        unit_id: Asset identifier.
        last_n: Maximum number of most-recent rows to return.

    Returns:
        List of SensorReading ORM objects (oldest-first order).
    """
    with get_session() as session:
        rows = (
            session.execute(
                select(SensorReading)
                .where(SensorReading.unit_id == unit_id)
                .order_by(desc(SensorReading.cycle))
                .limit(last_n)
            )
            .scalars()
            .all()
        )
        return list(reversed(rows))


def get_latest_prediction(unit_id: int) -> Optional[RiskPrediction]:
    """Fetch the most recent RiskPrediction for a unit."""
    with get_session() as session:
        return session.execute(
            select(RiskPrediction)
            .where(RiskPrediction.unit_id == unit_id)
            .order_by(desc(RiskPrediction.cycle))
            .limit(1)
        ).scalar_one_or_none()


def get_prediction_history(unit_id: int, last_n: int = 50) -> List[RiskPrediction]:
    """Return risk prediction history for an asset."""
    with get_session() as session:
        rows = (
            session.execute(
                select(RiskPrediction)
                .where(RiskPrediction.unit_id == unit_id)
                .order_by(desc(RiskPrediction.cycle))
                .limit(last_n)
            )
            .scalars()
            .all()
        )
        return list(reversed(rows))


def save_prediction(unit_id: int, cycle: int, predicted_rul: float, risk_score: float) -> RiskPrediction:
    """Persist a new risk prediction."""
    with get_session() as session:
        pred = RiskPrediction(
            unit_id=unit_id,
            cycle=cycle,
            predicted_rul=predicted_rul,
            risk_score=risk_score,
        )
        session.add(pred)
        session.commit()
        session.refresh(pred)
        return pred


def save_intervention(unit_id: int, cycle: int, risk_score: float, plan_text: str) -> InterventionLog:
    """Persist an agent-generated intervention plan."""
    with get_session() as session:
        log = InterventionLog(
            unit_id=unit_id,
            cycle=cycle,
            risk_score=risk_score,
            plan_text=plan_text,
        )
        session.add(log)
        session.commit()
        session.refresh(log)
        return log


def seed_assets(unit_ids: List[int]) -> None:
    """Insert Asset records for each unit_id if they don't already exist."""
    with get_session() as session:
        for uid in unit_ids:
            existing = session.execute(select(Asset).where(Asset.unit_id == uid)).scalar_one_or_none()
            if existing is None:
                session.add(Asset(unit_id=uid, name=f"Engine-{uid:03d}"))
        session.commit()
    logger.info(f"Seeded {len(unit_ids)} assets.")


def seed_sensor_readings(df_raw, feature_cols: List[str]) -> None:
    """
    Bulk-insert sensor readings from a raw DataFrame.

    Args:
        df_raw: Raw CMAPSS DataFrame with unit_id, cycle, and sensor columns.
        feature_cols: Feature columns to store in sensors_json.
    """
    import json

    with get_session() as session:
        rows = []
        for _, row in df_raw.iterrows():
            sensors = {col: float(row[col]) for col in feature_cols if col.startswith("sensor_")}
            rows.append(
                SensorReading(
                    unit_id=int(row["unit_id"]),
                    cycle=int(row["cycle"]),
                    op_1=float(row.get("op_1", 0)),
                    op_2=float(row.get("op_2", 0)),
                    op_3=float(row.get("op_3", 0)),
                    sensors_json=json.dumps(sensors),
                )
            )
            if len(rows) >= 500:
                session.bulk_save_objects(rows)
                session.commit()
                rows = []
        if rows:
            session.bulk_save_objects(rows)
            session.commit()
    logger.success("Sensor readings seeded into database.")
