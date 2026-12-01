"""Saved chat-user profiles (skills from a CV), so a new chat does not need a new upload."""

import sqlalchemy as sa
from alembic import op

revision = "20261201_07"
down_revision = "20261019_06"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user_profiles",
        sa.Column("user_id", sa.String(255), primary_key=True),
        sa.Column("skills", sa.JSON(), nullable=False),
        sa.Column("years_experience", sa.Integer()),
        sa.Column("desired_roles", sa.JSON(), nullable=False),
        sa.Column("locations", sa.JSON(), nullable=False),
        sa.Column("summary", sa.Text()),
        sa.Column("source", sa.String(10), nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("source IN ('cv', 'chat')", name="ck_user_profiles_source"),
    )


def downgrade() -> None:
    op.drop_table("user_profiles")
