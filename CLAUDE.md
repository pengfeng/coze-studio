# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Coze Studio is an all-in-one AI agent development platform. The project is split into:

- **Backend**: Go-based microservices architecture using Hertz web framework, following Domain-Driven Design (DDD) principles
- **Frontend**: React + TypeScript monorepo using Rush.js for project management, Rsbuild for bundling
- **Docker**: Complete containerized development environment with middleware stack

## Development Commands

### Backend (Go)
```bash
# Build and run server with frontend assets
make server

# Build server binary only  
make build_server

# Run debug environment (middleware + python + server)
make debug

# Database operations
make sync_db        # Apply schema migrations
make dump_db        # Export database schema
make sql_init       # Initialize database with seed data
```

### Frontend (React/TypeScript)
```bash
# Install dependencies and setup (from root)
cd frontend && rush install && rush build

# Main application development
cd frontend/apps/coze-studio
npm run dev         # Start development server
npm run build       # Production build
npm run test        # Run tests with Vitest
npm run lint        # ESLint check
```

### Docker Environment
```bash
# Start complete stack
make web            # All services including app server
make middleware     # Just infrastructure services

# Environment management
make down           # Stop all containers
make clean          # Stop containers and remove volumes
```

## Architecture Overview

### Backend Structure
- **Domain Layer**: Core business logic organized by domain (agent, workflow, knowledge, etc.)
- **Application Layer**: Use cases and application services
- **Infrastructure Layer**: External integrations (databases, message queues, search, etc.)
- **API Layer**: HTTP handlers and middleware using Hertz framework

Key domains:
- `agent/singleagent`: AI agent management and execution
- `workflow`: Visual workflow builder and runtime
- `knowledge`: RAG knowledge base system
- `conversation`: Chat and message handling
- `plugin`: Third-party tool integrations

### Frontend Structure
- **Monorepo**: Rush.js manages multiple packages
- **Main App**: `apps/coze-studio` - Primary user interface
- **Config Packages**: `config/` - Shared build, lint, and type configurations
- **Infrastructure**: `infra/` - Build tools, IDL processing, utilities

### Key Technologies
- **Backend**: Go 1.24+, Hertz web framework, GORM, MySQL, Redis, Elasticsearch, Milvus (vector DB)
- **Frontend**: React 18, TypeScript, Tailwind CSS, Zustand state management
- **Build**: Rsbuild (frontend), Docker Compose (full stack)
- **Testing**: Vitest (frontend), Go testing (backend)

## Database and Migrations

Database schema managed with Atlas migrations:
- Schema: `docker/atlas/opencoze_latest_schema.hcl`
- Migrations: `docker/atlas/migrations/`
- Export schema: `make dump_sql_schema`

## Configuration

### Model Configuration
LLM models configured in `backend/conf/model/`. Copy from templates:
```bash
cp backend/conf/model/template/model_template_*.yaml backend/conf/model/
```

### Environment
Copy and modify: `cp docker/.env.example docker/.env`

## Testing

### Backend Tests
```bash
cd backend
go test ./...
```

### Frontend Tests  
```bash
cd frontend
rush test        # All packages
# Or specific package:
cd apps/coze-studio && npm run test
```

## Development Workflow

1. **Setup**: `make env && make middleware` (starts infrastructure)
2. **Backend Dev**: `make server` (builds frontend + starts Go server)
3. **Frontend Dev**: `cd frontend/apps/coze-studio && npm run dev`
4. **Database**: `make sync_db` when schema changes
5. **Testing**: Run tests before commits

## Ports and Services

- **8888**: Main application
- **3306**: MySQL
- **6379**: Redis  
- **9200**: Elasticsearch
- **19530**: Milvus vector database
- **9000**: MinIO object storage
- **4150/4151**: NSQ message queue

## Troubleshooting

- Check container health: `docker compose ps`
- View logs: `docker compose logs [service-name]`
- Reset environment: `make clean && make web`
- Database issues: Ensure MySQL is healthy before running migrations