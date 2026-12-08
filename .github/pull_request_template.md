## What changed and why?

<!-- Explain the user-facing result and affected scope. -->

## Evidence

<!-- List what was verified, the exact head, and the results. Separate pending, failed, and skipped checks from passes. -->

## PR shepherding

- Batch diagnosis and preparation by shared blocker, but carry each PR’s scope, evidence, and exceptions separately. Qualify and merge one at a time against the actual current base; refresh the next PR after the base moves.
- Classify the actual diff, not a docs label. Docs that change commands, credentials, or permissions need human review appropriate to their impact. Behavior changes require independent review and the owner’s explicit merge decision; never use native auto-merge for them.
- Verify GitHub signatures across the entire PR commit range when required. Check the exact PR head and expected GitHub App when pinned. Pending, failed, and skipped checks are distinct and do not prove a pass.
- **Native auto-merge:** A verified, low-risk docs-only PR is only a candidate.
  Patrick must explicitly approve native auto-merge for that named repository and
  PR with the selected merge method and exact current head and base. GitHub must
  enforce every essential gate for the approved scope. External results may inform
  human review but cannot stand in for a gate GitHub does not enforce. If approval
  or enforcement is missing, do not enroll the PR.
  If GitHub cannot enforce the approved head and target revisions through
  landing, do not enroll; recheck them and squash manually instead.
- **Before and after:** Immediately before enrollment or manual merge, recheck the
  repository, PR, method, head, and actual current base. If the head or base moved,
  stop and requalify; renew any approval pinned to the old revisions. Verify the
  landed commit afterward. Never bypass protections.
