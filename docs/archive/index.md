# docs/archive/

This folder holds era-stale documentation that has been superseded by later
refactors, migrations, or truth passes. Files here are kept for historical
reference but are **not** considered current. Canonical documentation lives in
the parent `docs/` directory and in `README.md`; the table below records why
each archived document was moved.

## Archive inventory

| Source path (now archived) | Era / reason for archiving |
|----------------------------|---------------------------|
| `docs/GPU_DIAGNOSIS_SUMMARY.md` | Pre-0.22 / pre-coordinator GPU diagnostics; references old line numbers, old `dispatch_training!` macro syntax, and the legacy VecEnv training path. Superseded by the Burn 0.22 migration and the coordinator-based runner. |
| `docs/GPU_DIAGNOSTIC_GUIDE.md` | Same era as above; commands and diagnostic markers no longer match the current `train_model.rs` structure. |
| `docs/AMD_780M_OPTIMIZATION.md` | WGPU/SPIR-V tuning notes from an earlier backend generation; backend feature names and recommended env vars are out of date. |
| `docs/IMPLEMENTATION_SUMMARY.md` | Burn 0.20 / early-implementation completion report (71 tests, old module tree). Superseded by `REVIEW_REMEDIATION_PLAN.md` and the 0.22 migration notes. |
| `docs/IMPLEMENTATION_SUMMARY_v1.md` | First version of the implementation summary; superseded by later passes and the v2 remediation plan. |
| `docs/FINAL_SUMMARY.md` | Original "project complete" summary (Burn 0.20, 71 tests, old dependency table including `gymnasia`). Superseded by `REVIEW_REMEDIATION_PLAN.md`. |
| `docs/REFACTOR_SUMMARY.md` | Early dependency refactor notes (burn-rl removal, Burn 0.20). Superseded by the 0.22 migration and P3 dead-code removal records. |
| `docs/architecture.md` | Lower-case twin of `docs/ARCHITECTURE.md`; README links to the upper-case version, and this config-API focused doc is not in the current canonical doc set. |

## Notes

- Files were moved here during the 2026-11-10 docs truth pass that followed the
  KISS/DRY dedup round and the parallel decision-#5 sweep.
- If you need the current architecture, training contract, or evaluation rules,
  see `docs/ARCHITECTURE.md`, `docs/TRAINING_REGIMES.md`,
  `docs/ENV_SEMANTICS.md`, and `docs/EVALUATION_PROTOCOL.md`.
