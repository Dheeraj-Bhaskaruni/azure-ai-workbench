"""
Approval workflow for model promotion.
Supports N-of-M approver policies.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"


class ApprovalPolicy(BaseModel):
    """Defines how many approvers are needed and who can approve."""
    required_approvals: int = 2
    eligible_approvers: list[str] = Field(default_factory=list)
    auto_approve_for_stages: list[str] = Field(default_factory=lambda: ["staging"])
    require_different_from_creator: bool = True
    allow_self_approval: bool = False


class ApprovalRecord(BaseModel):
    """A single approval or rejection decision."""
    approver: str
    decision: ApprovalDecision
    comment: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ApprovalRequest(BaseModel):
    """A request for model version approval."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    version: str
    target_stage: str
    requested_by: str
    policy: ApprovalPolicy
    records: list[ApprovalRecord] = Field(default_factory=list)
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = None

    @property
    def approval_count(self) -> int:
        return sum(1 for r in self.records if r.decision == ApprovalDecision.APPROVE)

    @property
    def rejection_count(self) -> int:
        return sum(1 for r in self.records if r.decision == ApprovalDecision.REJECT)

    @property
    def is_resolved(self) -> bool:
        return self.status in {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED, ApprovalStatus.EXPIRED}

    @property
    def remaining_approvals(self) -> int:
        return max(0, self.policy.required_approvals - self.approval_count)


class ApprovalWorkflow:
    """
    Manages the approval workflow for model stage transitions.
    """

    def __init__(self, default_policy: ApprovalPolicy | None = None):
        self._default_policy = default_policy or ApprovalPolicy()
        self._requests: dict[str, ApprovalRequest] = {}
        self._policies: dict[str, ApprovalPolicy] = {}  # model_name -> policy

    def set_policy(self, model_name: str, policy: ApprovalPolicy) -> None:
        """Set approval policy for a specific model."""
        self._policies[model_name] = policy

    def get_policy(self, model_name: str) -> ApprovalPolicy:
        """Get the policy for a model, or the default."""
        return self._policies.get(model_name, self._default_policy)

    def request_approval(
        self,
        model_name: str,
        version: str,
        target_stage: str,
        requested_by: str,
    ) -> ApprovalRequest:
        """
        Create an approval request for a model version stage transition.
        Auto-approves if the target stage is in the auto-approve list.
        """
        policy = self.get_policy(model_name)

        request = ApprovalRequest(
            model_name=model_name,
            version=version,
            target_stage=target_stage,
            requested_by=requested_by,
            policy=policy,
        )

        # Auto-approve for certain stages
        if target_stage in policy.auto_approve_for_stages:
            request.status = ApprovalStatus.APPROVED
            request.resolved_at = datetime.utcnow()
            logger.info("Auto-approved", model_name=model_name, version=version, stage=target_stage)
        else:
            logger.info(
                "Approval requested",
                request_id=request.id,
                model_name=model_name,
                version=version,
                stage=target_stage,
                required=policy.required_approvals,
            )

        self._requests[request.id] = request
        return request

    def submit_decision(
        self,
        request_id: str,
        approver: str,
        decision: ApprovalDecision,
        comment: str = "",
    ) -> ApprovalRequest:
        """
        Submit an approval or rejection decision.

        Raises ValueError for invalid approver or already-resolved requests.
        """
        request = self._requests.get(request_id)
        if request is None:
            raise ValueError(f"Approval request not found: {request_id}")

        if request.is_resolved:
            raise ValueError(f"Request {request_id} is already resolved: {request.status}")

        policy = request.policy

        # Validate approver eligibility
        if policy.eligible_approvers and approver not in policy.eligible_approvers:
            raise ValueError(f"Approver {approver} is not eligible. Eligible: {policy.eligible_approvers}")

        if not policy.allow_self_approval and approver == request.requested_by:
            raise ValueError("Approver must be different from request creator (self-approval is not allowed)")

        if policy.require_different_from_creator and approver == request.requested_by:
            raise ValueError("Approver must be different from request creator")

        # Check for duplicate decisions
        if any(r.approver == approver for r in request.records):
            raise ValueError(f"Approver {approver} has already submitted a decision")

        record = ApprovalRecord(approver=approver, decision=decision, comment=comment)
        request.records.append(record)

        # Evaluate result
        if decision == ApprovalDecision.REJECT:
            request.status = ApprovalStatus.REJECTED
            request.resolved_at = datetime.utcnow()
            logger.info("Approval rejected", request_id=request_id, approver=approver)
        elif request.approval_count >= policy.required_approvals:
            request.status = ApprovalStatus.APPROVED
            request.resolved_at = datetime.utcnow()
            logger.info("Approval granted", request_id=request_id, total_approvals=request.approval_count)

        return request

    def get_request(self, request_id: str) -> Optional[ApprovalRequest]:
        return self._requests.get(request_id)

    def get_pending_requests(self, model_name: str | None = None) -> list[ApprovalRequest]:
        """Get all pending approval requests, optionally for a specific model."""
        results = [r for r in self._requests.values() if r.status == ApprovalStatus.PENDING]
        if model_name:
            results = [r for r in results if r.model_name == model_name]
        return sorted(results, key=lambda r: r.created_at, reverse=True)

    def get_requests_for_approver(self, approver: str) -> list[ApprovalRequest]:
        """Get pending requests that a specific approver can act on."""
        pending = [r for r in self._requests.values() if r.status == ApprovalStatus.PENDING]
        actionable: list[ApprovalRequest] = []
        for req in pending:
            policy = req.policy
            if policy.eligible_approvers and approver not in policy.eligible_approvers:
                continue
            if any(r.approver == approver for r in req.records):
                continue
            actionable.append(req)
        return sorted(actionable, key=lambda r: r.created_at, reverse=True)

    def check_approval(self, model_name: str, version: str, target_stage: str) -> bool:
        """Check if a model version has been approved for a given stage."""
        for req in self._requests.values():
            if (
                req.model_name == model_name
                and req.version == version
                and req.target_stage == target_stage
                and req.status == ApprovalStatus.APPROVED
            ):
                return True
        return False
