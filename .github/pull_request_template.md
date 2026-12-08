## What changed and why?

<!-- Explain the user-facing result and affected scope. -->

## Evidence

<!-- List what was verified, the exact head, and the results. Separate pending, failed, and skipped checks from passes. -->

## PR shepherding

- Batch diagnosis and preparation by shared blocker, but carry each PR’s scope, evidence, and exceptions separately. Qualify and merge one at a time against the actual current base; refresh the next PR after the base moves.
- Classify the actual diff, not a docs label. Docs that change commands, credentials, or permissions need human review appropriate to their impact. Behavior changes require independent review and the owner’s explicit merge decision; never use native auto-merge for them.
- Verify GitHub signatures across the entire PR commit range when required. Check the exact PR head and expected GitHub App when pinned. Pending, failed, and skipped checks are distinct and do not prove a pass.
- Use native auto-merge only for a named, verified low-risk docs-only PR with owner consent and only when GitHub enforces every essential gate. Otherwise, keep the final merge manual.
- Immediately before any merge or auto-merge action, recheck the repository, PR number, merge method, exact head and current base against the authorized scope and evidence. If they changed, stop and requalify. Verify the resulting commit on the intended base after landing.
