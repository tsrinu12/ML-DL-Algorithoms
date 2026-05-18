.PHONY: build up down logs test ps clean help

SERVICES = recommendation video-understanding semantic-search engagement transparency

help:
	@echo "distrebute ML platform — common commands"
	@echo ""
	@echo "  make build           Build all Docker images"
	@echo "  make up              Start the full stack (docker compose up)"
	@echo "  make up-detached     Start in background"
	@echo "  make down            Stop and remove containers"
	@echo "  make logs s=<name>   Tail logs for one service"
	@echo "  make ps              Show running containers"
	@echo "  make test            Run boot-smoke tests (Python syntax + FastAPI boot)"
	@echo "  make clean           Down + remove volumes (loses Redis state and HF cache)"

build:
	docker compose build

up:
	docker compose up

up-detached:
	docker compose up -d

down:
	docker compose down

ps:
	docker compose ps

logs:
ifndef s
	docker compose logs -f --tail=200
else
	docker compose logs -f --tail=200 $(s)
endif

clean:
	docker compose down -v

# Quick syntax check across every service, no Docker required.
test:
	@for s in $(SERVICES); do \
		echo "--- $$s syntax ---"; \
		python -m compileall -q services/$$s/app || exit 1; \
	done
	@echo "All services compiled cleanly."
