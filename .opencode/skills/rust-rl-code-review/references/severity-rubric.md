# Severity Rubric

| Severity | Definition | Examples |
|----------|------------|----------|
| Critical | Produces scientifically wrong results, crashes, corrupts data, or violates RL/math correctness | TD target leaking gradients; done-flag not masking bootstrap; resume path silently resetting optimizer/epsilon; integer overflow on realistic data |
| Major | Wrong or surprising behavior in plausible scenarios; correctness-adjacent fragility; significant maintainability hazards | Epsilon decayed per-batch instead of per-step; nondeterministic seeding across runs; docs claiming a different algorithm than implemented |
| Minor | Style, docs drift, hygiene, dead code, minor perf | README version drift; committed artifacts; duplicate deprecated module trees |
| Praise | Genuinely good engineering worth preserving | Excellent test coverage on X; clean error taxonomy; thoughtful CLI validation |

Research-code specifics: anything that undermines *comparability* of experiments
(nondeterminism, leakage between train/eval, frozen-mode side effects) is Critical even
if the software "works".
