"""
doctune.core.security
---------------------
Reusable multi-tenant authorization primitives for FastAPI routes:
  - ``TenantContext``: verified (user, project_id, role) context
  - ``require_tenant_context(min_role)``: FastAPI dependency enforcing
    ``ProjectMember`` membership and role hierarchy (viewer < operator < admin)
  - ``scoped_query(db, model, project_id)``: cross-tenant SQLAlchemy query filter
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, status

from doctune.db.models import User
from doctune.services.auth_service import auth_service
from doctune.services.config_service import config_service

ROLE_HIERARCHY: dict[str, int] = {
    "viewer": 1,
    "operator": 2,
    "admin": 3,
}


def resolve_project_id(request: Request) -> str:
    """Extract the requested project ID from request state, header, query, or cookie."""
    state_pid = getattr(request.state, "project_id", None)
    if state_pid:
        return str(state_pid)
    return (
        request.headers.get("X-Project-Id")
        or request.query_params.get("project_id")
        or request.cookies.get("doctune_project")
        or "proj_default"
    )


def scoped_query(db: Any, model: Any, project_id: str):
    """Return a SQLAlchemy query scoped to ``project_id`` when supported by ``model``."""
    query = db.query(model)
    if hasattr(model, "project_id"):
        query = query.filter(model.project_id == project_id)
    return query


@dataclass(frozen=True)
class TenantContext:
    """Authenticated multi-tenant execution context for a FastAPI request."""

    user: User
    project_id: str
    role: str
    is_site_admin: bool = False

    def has_role(self, min_role: str) -> bool:
        """Check whether this context satisfies at least ``min_role``."""
        if self.is_site_admin:
            return True
        required = ROLE_HIERARCHY.get(min_role.lower(), 1)
        current = ROLE_HIERARCHY.get((self.role or "").lower(), 0)
        return current >= required

    def query(self, db: Any, model: Any):
        """Return a tenant-scoped SQLAlchemy query for ``model``."""
        return scoped_query(db, model, self.project_id)

    @classmethod
    def require(cls, min_role: str = "viewer") -> Callable[[Request], TenantContext]:
        """FastAPI dependency factory enforcing membership and ``min_role``."""
        return require_tenant_context(min_role=min_role)


def require_tenant_context(min_role: str = "viewer") -> Callable[[Request], TenantContext]:
    """Return a FastAPI dependency resolving and verifying ``TenantContext``.

    Enforces:
      1. Active authenticated user when auth is enabled (401 otherwise)
      2. ``ProjectMember`` membership for the resolved ``project_id`` (403 otherwise)
      3. Role hierarchy ``viewer < operator < admin`` (403 if insufficient)
      Site admins (``user.role == "admin"``) are granted ``admin`` project role.
    """
    required_level = ROLE_HIERARCHY.get(min_role.lower(), 1)

    async def _dependency(request: Request) -> TenantContext:
        project_id = resolve_project_id(request)
        auth_cfg = config_service.get_auth_config()

        if not auth_cfg.get("enabled", False):
            dev_user = getattr(request.state, "user", None) or User(
                id=1,
                username="admin",
                email="admin@doctune.local",
                role="admin",
                is_active=True,
            )
            return TenantContext(
                user=dev_user,
                project_id=project_id,
                role="admin",
                is_site_admin=True,
            )

        user = getattr(request.state, "user", None)
        if not user or not getattr(user, "is_active", True):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Please sign in.",
            )

        if user.role == "admin":
            return TenantContext(
                user=user,
                project_id=project_id,
                role="admin",
                is_site_admin=True,
            )

        member_role = auth_service.get_user_project_role(user.id, project_id)
        current_level = ROLE_HIERARCHY.get((member_role or "").lower(), 0)
        if not member_role or current_level < required_level:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions for project '{project_id}'. "
                    f"Requires '{min_role}' role or higher."
                ),
            )

        return TenantContext(
            user=user,
            project_id=project_id,
            role=member_role.lower(),
            is_site_admin=False,
        )

    return _dependency
