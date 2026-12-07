"""audit fixes: alter uploaded_documents.size_bytes to BigInteger and add missing project_id/dataset_id indexes

Revision ID: 0011_audit_fixes_bigint_and_indexes
Revises: 0010_add_api_key_last_used_at
Create Date: 2026-12-07 08:00:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011_audit_fixes_bigint_and_indexes"
down_revision: str | None = "0010_add_api_key_last_used_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX_SPECS = [
    ("runs", "ix_runs_project_id", ["project_id"]),
    ("checkpoints", "ix_checkpoints_project_id", ["project_id"]),
    ("uploaded_documents", "ix_uploaded_documents_project_id", ["project_id"]),
    ("dataset_samples", "ix_dataset_samples_project_id", ["project_id"]),
    ("eval_benchmarks", "ix_eval_benchmarks_project_id", ["project_id"]),
    ("playground_logs", "ix_playground_logs_project_id", ["project_id"]),
    ("dataset_versions", "ix_dataset_versions_project_id", ["project_id"]),
    ("dataset_versions", "ix_dataset_versions_dataset_id", ["dataset_id"]),
    ("jobs", "ix_jobs_project_id", ["project_id"]),
    ("datasets", "ix_datasets_project_id", ["project_id"]),
    ("api_keys", "ix_api_keys_project_id", ["project_id"]),
    ("provider_credentials", "ix_provider_credentials_project_id", ["project_id"]),
    ("project_members", "ix_project_members_project_id", ["project_id"]),
]


def _has_index(inspector, table_name: str, index_name: str, columns: list[str]) -> bool:
    for idx in inspector.get_indexes(table_name):
        if idx.get("name") == index_name or idx.get("column_names") == columns:
            return True
    return False


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    # 1. Alter uploaded_documents.size_bytes to BigInteger
    if "uploaded_documents" in existing_tables:
        cols = {c["name"]: c for c in inspector.get_columns("uploaded_documents")}
        if "size_bytes" in cols and not isinstance(cols["size_bytes"]["type"], sa.BigInteger):
            if bind.dialect.name == "sqlite":
                with op.batch_alter_table("uploaded_documents") as batch_op:
                    batch_op.alter_column(
                        "size_bytes",
                        existing_type=cols["size_bytes"]["type"],
                        type_=sa.BigInteger(),
                        existing_nullable=cols["size_bytes"].get("nullable", True),
                    )
            else:
                op.alter_column(
                    "uploaded_documents",
                    "size_bytes",
                    existing_type=cols["size_bytes"]["type"],
                    type_=sa.BigInteger(),
                    existing_nullable=cols["size_bytes"].get("nullable", True),
                )

    # 2. Add missing project_id and dataset_id indexes idempotently
    for table_name, index_name, columns in _INDEX_SPECS:
        if table_name not in existing_tables:
            continue
        table_cols = {c["name"] for c in inspector.get_columns(table_name)}
        if not all(col in table_cols for col in columns):
            continue
        if not _has_index(inspector, table_name, index_name, columns):
            op.create_index(index_name, table_name, columns, unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    for table_name, index_name, _ in reversed(_INDEX_SPECS):
        if table_name not in existing_tables:
            continue
        existing_idx_names = {idx.get("name") for idx in inspector.get_indexes(table_name)}
        if index_name in existing_idx_names:
            op.drop_index(index_name, table_name=table_name)

    if "uploaded_documents" in existing_tables and bind.dialect.name != "sqlite":
        cols = {c["name"]: c for c in inspector.get_columns("uploaded_documents")}
        if "size_bytes" in cols:
            op.alter_column(
                "uploaded_documents",
                "size_bytes",
                existing_type=sa.BigInteger(),
                type_=sa.Integer(),
                existing_nullable=cols["size_bytes"].get("nullable", True),
            )
