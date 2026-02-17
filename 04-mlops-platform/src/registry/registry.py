"""
Model registry with SQLAlchemy persistence.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class RegisteredModel(Base):
    """SQLAlchemy model for a registered ML model."""
    __tablename__ = "registered_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False, index=True)
    description = Column(Text, default="")
    owner = Column(String(255), nullable=True)
    tags = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ModelVersionRecord(Base):
    """SQLAlchemy model for a model version."""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(255), nullable=False, index=True)
    version = Column(String(50), nullable=False)
    stage = Column(String(50), default="none")
    description = Column(Text, default="")
    artifact_path = Column(Text, default="")
    framework = Column(String(100), default="")
    run_id = Column(String(255), nullable=True)
    experiment_id = Column(String(255), nullable=True)
    metrics = Column(JSON, default=dict)
    parameters = Column(JSON, default=dict)
    tags = Column(JSON, default=dict)
    input_schema = Column(JSON, nullable=True)
    output_schema = Column(JSON, nullable=True)
    created_by = Column(String(255), nullable=True)
    approved_by = Column(JSON, default=list)
    approval_status = Column(String(50), default="pending")
    lineage = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelRegistry:
    """
    Model registry backed by SQLAlchemy.
    Provides CRUD for registered models and their versions.
    """

    def __init__(self, database_url: str = "sqlite:///./mlops.db"):
        self._engine = create_engine(database_url, echo=False)
        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(bind=self._engine)
        logger.info("Model registry initialized", database_url=database_url)

    def _session(self) -> Session:
        return self._session_factory()

    # ---- Model CRUD ----

    def register_model(self, name: str, description: str = "", owner: str | None = None, tags: dict[str, str] | None = None) -> RegisteredModel:
        with self._session() as session:
            model = RegisteredModel(name=name, description=description, owner=owner, tags=tags or {})
            session.add(model)
            session.commit()
            session.refresh(model)
            logger.info("Registered model", model_name=name)
            return model

    def get_model(self, name: str) -> Optional[RegisteredModel]:
        with self._session() as session:
            return session.query(RegisteredModel).filter(RegisteredModel.name == name).first()

    def list_models(self, owner: str | None = None) -> list[RegisteredModel]:
        with self._session() as session:
            query = session.query(RegisteredModel)
            if owner:
                query = query.filter(RegisteredModel.owner == owner)
            return query.order_by(RegisteredModel.updated_at.desc()).all()

    def delete_model(self, name: str) -> bool:
        with self._session() as session:
            model = session.query(RegisteredModel).filter(RegisteredModel.name == name).first()
            if not model:
                return False
            session.query(ModelVersionRecord).filter(ModelVersionRecord.model_name == name).delete()
            session.delete(model)
            session.commit()
            logger.info("Deleted model", model_name=name)
            return True

    def update_model(self, name: str, **kwargs: Any) -> Optional[RegisteredModel]:
        with self._session() as session:
            model = session.query(RegisteredModel).filter(RegisteredModel.name == name).first()
            if not model:
                return None
            for key, value in kwargs.items():
                if hasattr(model, key):
                    setattr(model, key, value)
            model.updated_at = datetime.utcnow()
            session.commit()
            session.refresh(model)
            return model

    # ---- Version CRUD ----

    def create_version(
        self,
        model_name: str,
        version: str,
        artifact_path: str = "",
        framework: str = "",
        run_id: str | None = None,
        experiment_id: str | None = None,
        metrics: dict[str, float] | None = None,
        parameters: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        input_schema: dict | None = None,
        output_schema: dict | None = None,
        created_by: str | None = None,
        description: str = "",
    ) -> ModelVersionRecord:
        with self._session() as session:
            record = ModelVersionRecord(
                model_name=model_name,
                version=version,
                artifact_path=artifact_path,
                framework=framework,
                run_id=run_id,
                experiment_id=experiment_id,
                metrics=metrics or {},
                parameters=parameters or {},
                tags=tags or {},
                input_schema=input_schema,
                output_schema=output_schema,
                created_by=created_by,
                description=description,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.info("Created model version", model_name=model_name, version=version)
            return record

    def get_version(self, model_name: str, version: str) -> Optional[ModelVersionRecord]:
        with self._session() as session:
            return session.query(ModelVersionRecord).filter(
                ModelVersionRecord.model_name == model_name,
                ModelVersionRecord.version == version,
            ).first()

    def list_versions(self, model_name: str, stage: str | None = None) -> list[ModelVersionRecord]:
        with self._session() as session:
            query = session.query(ModelVersionRecord).filter(ModelVersionRecord.model_name == model_name)
            if stage:
                query = query.filter(ModelVersionRecord.stage == stage)
            return query.order_by(ModelVersionRecord.created_at.desc()).all()

    def get_latest_version(self, model_name: str, stage: str | None = None) -> Optional[ModelVersionRecord]:
        versions = self.list_versions(model_name, stage=stage)
        return versions[0] if versions else None

    def transition_stage(self, model_name: str, version: str, stage: str) -> Optional[ModelVersionRecord]:
        valid_stages = {"none", "staging", "production", "archived"}
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage: {stage}. Must be one of {valid_stages}")

        with self._session() as session:
            # If promoting to production, archive the current production version
            if stage == "production":
                current_prod = session.query(ModelVersionRecord).filter(
                    ModelVersionRecord.model_name == model_name,
                    ModelVersionRecord.stage == "production",
                ).all()
                for v in current_prod:
                    v.stage = "archived"

            record = session.query(ModelVersionRecord).filter(
                ModelVersionRecord.model_name == model_name,
                ModelVersionRecord.version == version,
            ).first()
            if not record:
                return None
            record.stage = stage
            session.commit()
            session.refresh(record)
            logger.info("Transitioned model stage", model_name=model_name, version=version, stage=stage)
            return record

    def update_approval(self, model_name: str, version: str, approver: str, approved: bool) -> Optional[ModelVersionRecord]:
        with self._session() as session:
            record = session.query(ModelVersionRecord).filter(
                ModelVersionRecord.model_name == model_name,
                ModelVersionRecord.version == version,
            ).first()
            if not record:
                return None
            approved_by = list(record.approved_by or [])
            if approved and approver not in approved_by:
                approved_by.append(approver)
            record.approved_by = approved_by
            if not approved:
                record.approval_status = "rejected"
            session.commit()
            session.refresh(record)
            return record

    def search_versions(self, **filters: Any) -> list[ModelVersionRecord]:
        with self._session() as session:
            query = session.query(ModelVersionRecord)
            if "framework" in filters:
                query = query.filter(ModelVersionRecord.framework == filters["framework"])
            if "stage" in filters:
                query = query.filter(ModelVersionRecord.stage == filters["stage"])
            if "model_name" in filters:
                query = query.filter(ModelVersionRecord.model_name == filters["model_name"])
            return query.order_by(ModelVersionRecord.created_at.desc()).all()
