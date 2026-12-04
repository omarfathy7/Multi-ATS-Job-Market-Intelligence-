# Workspace Customizations (`.agents/`)

Project rules live in a single canonical file at the repository root: [`AGENTS.md`](../AGENTS.md).

## Skill Policy (No Duplication)
- General engineering, ML, EDA, notebook, visualization, UI/UX, documentation, and Docker skills are consumed directly from globally installed skills (`~/.agents/skills/` and `~/.gemini/antigravity/`):
  - `exploratory-data-analysis`, `scikit-learn`, `ml-best-practices`, `ml-pipeline-workflow`, `statistical-analysis`, `scientific-critical-thinking`
  - `jupyter-notebook`, `notebook-guidance`, `scientific-visualization`, `matplotlib`, `seaborn`
  - `frontend-design`, `ui-ux-pro-max`, `web-design-guidelines`
  - `markdown-mermaid-writing`, `scientific-writing`
  - `get-available-resources`, `managing-python-dependencies`, `context-engineering`, `agy-customizations`, `devops-engineer`
- Project-local skills under `.agents/skills/` strictly contain **project-specific** operational runbooks that do not exist globally:
  - [`job-intel-ops`](./skills/job-intel-ops/SKILL.md): End-to-end verification sequence for pinned data ingestion, SQLite FTS5 warehouse rebuild, grouped-CV artifact integrity, and FastAPI/UI smoke checks.

