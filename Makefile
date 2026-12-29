.PHONY: lint typecheck test cov check test-docker gen-secrets fetch-cities migrate up-local up-local-api up-ext

lint:
	ruff check src tests migrations embedder scripts

typecheck:
	mypy src tests
	pyright src

test:
	pytest

cov:
	pytest --cov=bot_core --cov-report=term-missing

check: lint typecheck cov

# Runs ruff + mypy + pytest with coverage inside a disposable read-only Docker container (zero host venv)
test-docker:
	docker run --rm -v "$$PWD:/src:ro" -v tg_bot_pip_cache:/root/.cache/pip python:3.14-slim sh -c 'cp -r /src /tmp/work && cd /tmp/work && pip install -q --root-user-action=ignore --disable-pip-version-check ".[dev]" && ruff check src tests migrations embedder scripts && mypy src tests && pytest -v --cov=bot_core --cov-report=term-missing'

# Generates URL-safe DB password, webhook secret token, and valid Fernet key for .env
gen-secrets:
	@python3 -c 'import secrets; from cryptography.fernet import Fernet; \
	print("# Paste these into your .env:"); \
	print(f"DB_PASSWORD={secrets.token_urlsafe(24)}"); \
	print(f"WEBHOOK_SECRET={secrets.token_urlsafe(32)}"); \
	print(f"ENCRYPTION_KEY={Fernet.generate_key().decode()}")'

migrate:
	alembic upgrade head

up-local:
	docker compose --profile local-db up -d --build

up-local-api:
	docker compose --profile local-db --profile local-api up -d --build

up-ext:
	docker compose up -d --build

fetch-cities:
	python3 scripts/fetch_world_cities.py
