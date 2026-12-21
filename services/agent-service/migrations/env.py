from alembic import context

from agent_service.db import get_engine
from agent_service.models import Base


def run():
    with get_engine().connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


run()
