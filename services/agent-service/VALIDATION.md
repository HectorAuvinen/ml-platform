# Validation

Performed during creation:

- Seven automated tests passed: authentication/OpenAPI, persistent entry and dataset CRUD, membership idempotency and cascading deletes, JSONL export, feedback validation, artifact upload/checksum/download/conflict/deletion, upload limit/empty file cleanup, prompt/skill CRUD, and migration upgrade/schema comparison/downgrade. Parameterization covers both text resources.
- Ruff lint and formatting checks passed.
- Alembic initial migration upgrades and downgrades on SQLite; `alembic check` reports no model/schema differences.
- Compose and Kubernetes YAML parsed successfully; manifest image placeholders remain intentionally unset.
- Dependency versions are captured in uv.lock.

Not executed here:

- PostgreSQL integration tests (no PostgreSQL server or Docker available in the creation environment). GitHub CI configures a dedicated PostgreSQL 17 database for API tests.
- Docker image build, image push, Kubernetes server-side validation, deployment, GPU integration or live homelab access.

Before deployment, set the image tags and real secrets, verify the PostgreSQL role/database and local-path provisioner, then follow README.md. A successful SQLite test run does not establish live PostgreSQL or cluster compatibility.
