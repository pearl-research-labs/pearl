# CI Security Tiers

This repository uses a 3-tier CI system to safely support open-source contributions.

## Tier Overview

| Tier | Trigger | Secrets | Runners | Purpose |
|------|---------|---------|---------|---------|
| 1 — Untrusted PRs | `pull_request` | None | `ubuntu-latest` | Lint, format, basic unit tests |
| 2 — Maintainer-Approved | `merge_group` or `pull_request_target` + `safe-to-test` label | No repository secrets on ARC. EC2 credentials, PAT and HF_TOKEN on the temporary GPU queue path | `arc-pearl-h100`, EC2, `large-runner` | GPU tests, Docker builds, integration tests, perf tests |
| 3 — Protected Release | `workflow_dispatch` + `release` environment | GITHUB_TOKEN | Various (matrix) | Binary builds, GitHub Releases |

## Tier 1 Workflows (run on every PR, including forks)

- **`miner_ci.yml`** — Ruff/clang-format checks, Pearl Gateway + Miner Base pytest
- **`rust_ci.yml`** — pearl-blake3, zk-pow, py-pearl-mining (fmt, clippy, tests)
- **`plonky2_ci.yml`** — Plonky2 fmt, clippy, tests
- **`blockchain_ci.yml`** — Go fmt/tidy, blockchain build + tests

## Tier 2 Workflows (require maintainer approval)

- **`miner_gpu_ci.yml`** — Miner GPU tests on ARC
- **`integration_tests_ci.yml`** — Full integration tests on ARC (pearld + vLLM + miner)
- **`miner_gpu_ci_queue.yml` and `integration_tests_ci_queue.yml`** — Temporary EC2 equivalents for merge groups targeting `master`
- **`miner_heavy_ci.yml`** — Performance tests + vLLM Docker image build
- **`pearl-desktop-wallet.yml`** — Cross-platform Electron + Go builds
- **`blockchain_build.yml`** — Continuous per-commit build (on `push` to master +
  manual `workflow_dispatch`, including side branches). Publishes commit-hash-only
  `pearld` images (`ghcr.io/.../pearld:sha-<commit>`, needs `packages: write`)
  and commit-hash-named binary artifacts for internal/testnet testing. Never
  produces version/`latest` tags — those are release-only. Because it holds
  `packages: write`, keep `workflow_dispatch` maintainer-triggered so untrusted
  forks cannot push to GHCR.

### How Tier 2 gating works

1. **Merge queue** (`merge_group`): Tier 2 workflows run automatically when a PR enters the merge queue. This requires branch protection approval first.

2. **Label-based** (`pull_request_target` + `safe-to-test`): A maintainer adds the `safe-to-test` label to run Tier 2 checks before queueing. When new commits are pushed to the PR, the label is automatically removed (by `remove_safe_label.yml`), requiring re-approval.

### GPU workflow migration

The ARC runner group allows the two GPU workflows only on `master`. Adding
`safe-to-test` to a PR targeting `master` runs that trusted workflow code against
the head SHA from the label event. The GPU jobs run directly in the runner image
with a workspace virtual environment and read-only repository access.

Merge groups use temporary refs. Keep the EC2 queue workflows until both ARC
workflows support `workflow_call` on `master` and the label path has passed on
ARC. Then the queue can call those workflows at `@master` to test the merge
group SHA while keeping both required check names.

## Tier 3 Workflows (release only)

- **`blockchain_release.yml`** — Promotion-only (workflow_dispatch, `release`
  environment). Does not rebuild: it promotes the artifacts `blockchain_build.yml`
  already produced for the release commit — re-tagging the `sha-<commit>` image to
  `:vX.Y.Z` + `:latest`, and renaming the tested binaries to their version names
  for the GitHub Release.
- **`pearl-desktop-wallet.yml`** release job — Wallet release (protected by `release` environment)
