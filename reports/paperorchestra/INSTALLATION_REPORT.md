# PaperOrchestra Installation Report (2026-12-07)

## Summary

| Item | Value |
|---|---|
| Repository | https://github.com/Ar9av/PaperOrchestra.git |
| Commit | `8fa11ba82f840116a01f8b367a3e14150d44a963` (2026-12-04, "fix(literature-review): verify citations only on a real index match") |
| Location | `~/paper-orchestra/` (outside BhashaProbe); fresh clone, working tree clean |
| Python environment | `~/paper-orchestra/.venv` (Python 3.15.2, Homebrew), separate from BhashaProbe's `venv/` |
| Dependencies (`requirements.txt`) | jsonschema 4.26.0, python-Levenshtein 0.27.5, reportlab 5.1.3, matplotlib 3.11.2, pypdf 7.3.0 (plus numpy 2.5.5, pillow 13.0.0 pulled in) |
| Skills installed | 10 of 10 directories that contain a `SKILL.md`, symlinked into `~/.claude/skills/` |
| API keys | none created or stored |

## What was and was not run

- **Read before installing:**
  - `README.md`, `docs/coding-agent-integration.md`, `skills/paper-orchestra/references/host-integration.md`;
  - the front matter of every `SKILL.md`;
  - `setup.sh`;
  - every helper script checked for network access and process execution.
- **`setup.sh` was not run.** Besides linking the skills, it:
  - creates `.env` and prompts for five optional API keys;
  - writes `~/.paperorchestra/config`;
  - links the skills into `~/.agents/skills`, `~/.codex/skills`, `~/.gemini/antigravity/skills`;
  - links them into project-local `.claude/.cursor/.windsurf/.agents` directories.

  None of that is needed for Claude Code. Only its Claude Code skill-linking step was reproduced, with the same safety rules: real directories are skipped and only stale symlinks are replaced.
- **Network access in the skill scripts** exists only in the literature-review helpers: Crossref, OpenAlex and Semantic Scholar clients, plus opt-in Exa, Tavily, Serply and Keenable search. Those run only when a skill invokes them.
- **No helper script launches subprocesses or evaluates code.**

## Installed skills

| Skill | Link | Resolves | `SKILL.md` | `references/` | `scripts/` |
|---|---|---|---|---|---|
| agent-research-aggregator | `~/.claude/skills/agent-research-aggregator` → `~/paper-orchestra/skills/agent-research-aggregator` | yes | yes | yes | yes |
| claim-evidence-audit | → `…/skills/claim-evidence-audit` | yes | yes | yes | yes |
| content-refinement-agent | → `…/skills/content-refinement-agent` | yes | yes | yes | yes |
| literature-review-agent | → `…/skills/literature-review-agent` | yes | yes | yes | yes |
| outline-agent | → `…/skills/outline-agent` | yes | yes | yes | yes |
| paper-autoraters | → `…/skills/paper-autoraters` | yes | yes | yes | yes |
| paper-orchestra | → `…/skills/paper-orchestra` | yes | yes | yes | yes |
| paper-writing-bench | → `…/skills/paper-writing-bench` | yes | yes | yes | — (the skill has no scripts) |
| plotting-agent | → `…/skills/plotting-agent` | yes | yes | yes | yes |
| section-writing-agent | → `…/skills/section-writing-agent` | yes | yes | yes | yes |

- **Not installed:** `skills/shared/` has no `SKILL.md`; it holds support files that the skills reach through the symlinks.
- **No broken links.** Before this, `~/.claude/skills/` did not exist, so no existing skill was affected.
- **Note:** the docs' install loop lists 9 skills. The repository currently ships 10; `agent-research-aggregator` is the extra one.

**Caution, `agent-research-aggregator`.** By design it scans agent cache directories (`~/.claude`, `.cursor`, `.antigravity`, `.openclaw`) for experiment logs when asked to "aggregate my agent logs". Those caches can hold private conversation data. Use it only deliberately, and check its output for personal information.

## Verification

The installed skills were checked with a Python script that, for every entry of `~/.claude/skills/`, tested `is_symlink`, `resolve().exists()`, `SKILL.md`, `references/` and `scripts/`; the results are in the table above. Then:

```bash
ls -la ~/.claude/skills/      # 10 symlinks into ~/paper-orchestra/skills/
```

**Bundled unit tests** (run with the PaperOrchestra venv from each script directory): 10 test files, **163 tests, all OK**. They are:
- `agent-research-aggregator/test_evidence_source`
- `claim-evidence-audit/test_claim_evidence_audit`, `test_evidence_gates`
- `content-refinement-agent/test_reverse_outline`
- `literature-review-agent/test_cross_verify`, `test_retraction_check`
- `paper-orchestra/test_claim_evidence_gate`, `test_pdf_preflight`
- `plotting-agent/test_figure_lint`
- `section-writing-agent/test_table_lint`

## Smoke test (official minimal example, outside BhashaProbe)

The workspace was in the session scratch directory, not inside BhashaProbe. The example's "results" are **fabricated by the PaperOrchestra authors for software testing**, and were used only to exercise the helpers. The full log is in [`smoke_test_log.txt`](smoke_test_log.txt).

| Helper | Result |
|---|---|
| `paper-orchestra/scripts/init_workspace.py --out <ws>` | OK: workspace tree created |
| `paper-orchestra/scripts/validate_inputs.py --workspace <ws>` | OK: "all 4 required inputs present and well-formed" |
| `section-writing-agent/scripts/extract_metrics.py` | OK: 4 tables extracted (6×9, 4×9, 4×9, 2×6) |
| `section-writing-agent/scripts/latex_sanity.py template.tex` | OK: passes structural checks |
| `paper-orchestra/scripts/anti_leakage_check.py template.tex` | OK: no violations |
| `literature-review-agent/scripts/levenshtein_match.py` (citation title matching) | OK: identical titles 100 PASS; unrelated titles 32 FAIL |
| `paper-orchestra/scripts/check_tex_packages.py` | **exit 1**: `pdflatex` not installed, so it wrote a fallback profile |

The full writing pipeline was not run, and no paper was generated.

## Limitations

- **No TeX distribution** (`pdflatex` and `latexmk` are missing). PDF compilation in a future writing session needs one, e.g. MacTeX or BasicTeX. Installing it was out of scope.
- **Web search and citation verification** depend on the host agent's tools at run time; nothing was configured.
- **The skills are global symlinks.** Updating `~/paper-orchestra` (e.g. `git pull`) changes the installed skills immediately.
