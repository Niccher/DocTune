"""add last_used_at to api_keys

Revision ID: 0010_add_api_key_last_used_at
Revises: 0009_ensure_runs_columns
Create Date: 2026-11-24 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0010_add_api_key_last_used_at"
down_revision: Union[str, None] = "0009_ensure_runs_columns"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "api_keys" in existing_tables:
        existing_cols = {c["name"] for c in inspector.get_columns("api_keys")}
        if "last_used_at" not in existing_cols:
            op.add_column("api_keys", sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "api_keys" in existing_tables:
        existing_cols = {c["name"] for c in inspector.get_columns("api_keys")}
        if "last_used_at" in existing_cols:
            op.drop_column("api_keys", "last_used_at")
