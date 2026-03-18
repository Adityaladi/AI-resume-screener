# Claude Code Configuration - RuFlo V3

## Domain Context

RuFlo V3 is a comprehensive AI agent orchestration framework that transforms Claude Code into a powerful multi-agent development platform. It enables engineering teams to deploy, coordinate, and optimize specialized AI agents working together on complex software engineering tasks.

**Primary users**: Software engineers and developers building or extending the RuFlo platform.

**Core entities**: Agent, Swarm, Task, Session, Memory, Hook, Flow, Coordinator, Worker.

**Stack**: Mixed TypeScript (Node.js) and Python. TypeScript handles orchestration, CLI, and agent coordination. Python handles ML/neural components, memory backends, and data processing.

When making architectural decisions, always consider how they affect agent coordination, memory efficiency, and swarm scalability. Prefer solutions that are observable, debuggable, and fault-tolerant — agents failing silently is the worst outcome.

---

## Behavioral Rules (Always Enforced)

- Do what has been asked; nothing more, nothing less
- NEVER create files unless they're absolutely necessary for achieving your goal
- ALWAYS prefer editing an existing file to creating a new one
- NEVER proactively create documentation files (*.md) or README files unless explicitly requested
- NEVER save working files, text/mds, or tests to the root folder
- Never continuously check status after spawning a swarm — wait for results
- ALWAYS read a file before editing it
- NEVER commit secrets, credentials, or .env files

---

## File Organization

- NEVER save to root folder — use the directories below
- Use `/src` for source code files
- Use `/tests` for test files
- Use `/docs` for documentation and markdown files
- Use `/config` for configuration files
- Use `/scripts` for utility scripts
- Use `/examples` for example code

---

## Language & Code Standards

### TypeScript
- Target: Node.js 20+, TypeScript 5+, strict mode enabled
- Use `interface` over `type` for public APIs; `type` for unions and aliases
- Naming: `PascalCase` for classes/interfaces, `camelCase` for functions/variables, `SCREAMING_SNAKE_CASE` for constants
- File naming: `kebab-case.ts` for modules, `PascalCase.ts` for classes
- Always use `async/await` over raw Promises; never mix `.then()` chains with `await`
- Prefer `const` over `let`; never use `var`
- Export types explicitly — no implicit `any`

### Python
- Target: Python 3.12+
- Follow PEP 8; use `black` for formatting and `ruff` for linting
- Naming: `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_CASE` for constants
- Use type hints on all function signatures
- Prefer dataclasses or Pydantic models over plain dicts for structured data
- Use `pathlib.Path` over `os.path`

### Both
- No `console.log` or `print` left in production code — use the project logger
- No commented-out code committed to the repo
- Every public function needs a docstring/JSDoc comment
- Files must stay under 500 lines — split if approaching the limit

---

## Project Architecture

- Follow Domain-Driven Design with bounded contexts
- Keep files under 500 lines
- Use typed interfaces for all public APIs
- Prefer TDD London School (mock-first) for new code
- Use event sourcing for state changes
- Ensure input validation at system boundaries

### Project Config

- **Topology**: hierarchical-mesh
- **Max Agents**: 15
- **Memory**: hybrid
- **HNSW**: Enabled
- **Neural**: Enabled

---

## Build & Test

```bash
# Build
npm run build

# Test
npm test

# Lint
npm run lint
```

- ALWAYS run tests after making code changes
- ALWAYS verify build succeeds before committing

---

## Definition of Done

A task is **not complete** until all of the following are true:

1. `npm test` exits with code 0 — no skipped or mocked-out tests
2. `npm run lint` exits with code 0 — no warnings suppressed with inline ignores
3. `npm run build` succeeds without errors or type errors
4. New functionality has corresponding unit tests (London School: mock dependencies)
5. No `console.log`, `print`, or debug statements left in code
6. No hardcoded values that belong in config or environment variables
7. Git commit message follows conventional commit format (see Git Conventions)

If any of these fail, the task is not done — fix root causes, not symptoms.

---

## Error Handling Standards

- Always use typed custom error classes that extend a base `RuFloError` / `RuFloException`
- Never swallow errors silently — if you catch, you must log or rethrow
- Log errors with full context: operation name, input parameters, agent ID, trace ID
- Use structured logging (JSON) — not bare string messages
- At system boundaries (API endpoints, agent inputs, CLI args): validate first, throw typed errors on invalid input
- For agent failures: emit an error event to the swarm coordinator — never let an agent die quietly
- TypeScript: prefer returning `Result<T, E>` types for recoverable errors over throwing
- Python: use custom exception hierarchy; document which exceptions each function can raise

---

## Git Conventions

- Use **conventional commits**: `feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `perf:`, `ci:`
- Branch naming: `feature/[ticket-id]-short-description`, `fix/[ticket-id]-short-description`
- Never commit directly to `main` or `develop`
- PR titles must mirror the conventional commit format
- Each commit should represent one logical change — do not batch unrelated changes
- Write commit messages in imperative mood: "Add agent timeout handler" not "Added agent timeout handler"

---

## Debugging Protocol

When something breaks, follow this order — do not skip steps:

1. **Read the full error** before touching any code. Understand what failed and where.
2. **Check recent changes** — what changed since it last worked?
3. **Reproduce the failure** with a minimal test case before fixing
4. **Fix the root cause**, not the symptom — never suppress errors or adjust tests to pass around a bug
5. **Verify the fix** by running the full test suite, not just the failing test
6. **Add a regression test** if one didn't exist for this failure path

Never skip a failing test. Never mock away the thing that is actually broken.

---

## Agent Assignment Rules

Use the right agents for the right work — always assemble a team, not a solo agent:

| Task Type | Required Agents |
|-----------|----------------|
| New feature | `planner` → `coder` + `tester` + `reviewer` |
| Bug fix | `researcher` (diagnose first) → `coder` + `tester` |
| Auth / security changes | `coder` + `security-auditor` + `reviewer` (mandatory trio) |
| Architecture decision | `planner` + `researcher` → document before any `coder` |
| Performance work | `performance-engineer` + `coder` + `tester` |
| Release / deploy | `release-manager` + `pr-manager` |
| Refactor | `reviewer` (assess first) → `coder` + `tester` |

- `planner` and `researcher` must always run **before** `coder` on anything non-trivial
- `reviewer` must always review `coder` output before a task is marked done
- `security-auditor` is mandatory for any change touching auth, credentials, agent permissions, or data boundaries
- Use `memory-specialist` to store architectural decisions and patterns for future sessions

---

## Security Rules

- NEVER hardcode API keys, secrets, or credentials in source files
- NEVER commit .env files or any file containing secrets
- Always validate user input at system boundaries
- Always sanitize file paths to prevent directory traversal
- Run `npx @claude-flow/cli@latest security scan` after security-related changes

---

## Concurrency: 1 MESSAGE = ALL RELATED OPERATIONS

- All operations MUST be concurrent/parallel in a single message
- Use Claude Code's Task tool for spawning agents, not just MCP
- ALWAYS batch ALL todos in ONE TodoWrite call (5-10+ minimum)
- ALWAYS spawn ALL agents in ONE message with full instructions via Task tool
- ALWAYS batch ALL file reads/writes/edits in ONE message
- ALWAYS batch ALL Bash commands in ONE message

---

## Swarm Orchestration

- MUST initialize the swarm using CLI tools when starting complex tasks
- MUST spawn concurrent agents using Claude Code's Task tool
- Never use CLI tools alone for execution — Task tool agents do the actual work
- MUST call CLI tools AND Task tool in ONE message for complex work

### 3-Tier Model Routing (ADR-026)

| Tier | Handler | Latency | Cost | Use Cases |
|------|---------|---------|------|-----------|
| **1** | Agent Booster (WASM) | <1ms | $0 | Simple transforms (var→const, add types) — Skip LLM |
| **2** | Haiku | ~500ms | $0.0002 | Simple tasks, low complexity (<30%) |
| **3** | Sonnet/Opus | 2-5s | $0.003-0.015 | Complex reasoning, architecture, security (>30%) |

- Always check for `[AGENT_BOOSTER_AVAILABLE]` or `[TASK_MODEL_RECOMMENDATION]` before spawning agents
- Use Edit tool directly when `[AGENT_BOOSTER_AVAILABLE]`

---

## Swarm Configuration & Anti-Drift

- ALWAYS use hierarchical topology for coding swarms
- Keep maxAgents at 6-8 for tight coordination
- Use specialized strategy for clear role boundaries
- Use `raft` consensus for hive-mind (leader maintains authoritative state)
- Run frequent checkpoints via `post-task` hooks
- Keep shared memory namespace for all agents

```bash
npx @claude-flow/cli@latest swarm init --topology hierarchical --max-agents 8 --strategy specialized
```

---

## Swarm Execution Rules

- ALWAYS use `run_in_background: true` for all agent Task calls
- ALWAYS put ALL agent Task calls in ONE message for parallel execution
- After spawning, STOP — do NOT add more tool calls or check status
- Never poll TaskOutput or check swarm status — trust agents to return
- When agent results arrive, review ALL results before proceeding

---

## V3 CLI Commands

### Core Commands

| Command | Subcommands | Description |
|---------|-------------|-------------|
| `init` | 4 | Project initialization |
| `agent` | 8 | Agent lifecycle management |
| `swarm` | 6 | Multi-agent swarm coordination |
| `memory` | 11 | AgentDB memory with HNSW search |
| `task` | 6 | Task creation and lifecycle |
| `session` | 7 | Session state management |
| `hooks` | 17 | Self-learning hooks + 12 workers |
| `hive-mind` | 6 | Byzantine fault-tolerant consensus |

### Quick CLI Examples

```bash
npx @claude-flow/cli@latest init --wizard
npx @claude-flow/cli@latest agent spawn -t coder --name my-coder
npx @claude-flow/cli@latest swarm init --v3-mode
npx @claude-flow/cli@latest memory search --query "authentication patterns"
npx @claude-flow/cli@latest doctor --fix
```

---

## Available Agents (60+ Types)

### Core Development
`coder`, `reviewer`, `tester`, `planner`, `researcher`

### Specialized
`security-architect`, `security-auditor`, `memory-specialist`, `performance-engineer`

### Swarm Coordination
`hierarchical-coordinator`, `mesh-coordinator`, `adaptive-coordinator`

### GitHub & Repository
`pr-manager`, `code-review-swarm`, `issue-tracker`, `release-manager`

### SPARC Methodology
`sparc-coord`, `sparc-coder`, `specification`, `pseudocode`, `architecture`

---

## Memory Commands Reference

```bash
# Store (REQUIRED: --key, --value; OPTIONAL: --namespace, --ttl, --tags)
npx @claude-flow/cli@latest memory store --key "pattern-auth" --value "JWT with refresh" --namespace patterns

# Search (REQUIRED: --query; OPTIONAL: --namespace, --limit, --threshold)
npx @claude-flow/cli@latest memory search --query "authentication patterns"

# List (OPTIONAL: --namespace, --limit)
npx @claude-flow/cli@latest memory list --namespace patterns --limit 10

# Retrieve (REQUIRED: --key; OPTIONAL: --namespace)
npx @claude-flow/cli@latest memory retrieve --key "pattern-auth" --namespace patterns
```

---

## Quick Setup

```bash
claude mcp add claude-flow -- npx -y @claude-flow/cli@latest
npx @claude-flow/cli@latest daemon start
npx @claude-flow/cli@latest doctor --fix
```

---

## Claude Code vs CLI Tools

- Claude Code's Task tool handles ALL execution: agents, file ops, code generation, git
- CLI tools handle coordination via Bash: swarm init, memory, hooks, routing
- NEVER use CLI tools as a substitute for Task tool agents

---

## Support

- Documentation: https://github.com/ruvnet/claude-flow
- Issues: https://github.com/ruvnet/claude-flow/issues
