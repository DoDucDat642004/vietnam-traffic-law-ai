# Repository Engineering & Anti-Slop Contract (`AGENTS.md`)

## 1. Core Quality Invariants
- **Zero Type Escapes**: Do not introduce `: any`, `as any`, `<any>`, `@ts-ignore`, `@ts-expect-error`, or blanket `# type: ignore`. Fix underlying domain interfaces, DTOs, or Mongoose/ORM types.
- **Zero Silent Swallows**: Never write bare `except:`, `except ...: pass`, or broad `except Exception:` returning silent fallbacks without narrow typed exception classes and structured logging.
- **Zero Production Mocks or Placeholders**: Never commit `MOCK_*` arrays, fake `setTimeout` latency stubs (`Giả lập`), commented-out API calls, or `via.placeholder.com` URLs in production routes or services.
- **WHY-Only Engineering Comments**: Document non-obvious invariants, security boundaries, or protocol constraints only. Do not commit emojis in comments, conversational LLM notes, or numbered tutorial headers (`// 1.`, `# Step 1:`).
- **Git & Modular Hygiene**: Keep runtime `uploads/`, derived `.pkl` caches, unstripped `.ipynb` outputs, and dead `legacy/` trees out of Git. Keep production source files cohesive and under `800` LOC (target `<= 450` LOC).

## 2. Mandatory Pre-Commit Verification
Run the repository static anti-slop gate and test suite before committing:

```bash
python3 scripts/anti_slop_gate.py .
```
