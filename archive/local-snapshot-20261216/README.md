# PromptControlLab workspace snapshot

The public default branch was not modified.
1. Clone https://github.com/VeraPyuyi/prompt_control_lab.git. Checkout the root commit in worktrees.json and create the additional worktrees at their recorded relative paths and commits.
2. Download every ZIP part from the local-snapshot-20261216 release and check SHA256SUMS.txt. Extract every part over the project/worktrees. ZIP parts have distinct paths.
3. Restore staged changes where recorded by running git apply --cached with the corresponding archived index patch in that worktree.
4. Reinstall local environments as needed. No credentials, local Git administration, or editor machine settings are required. REDACTED-LOGS.txt lists logs whose credential-like strings were removed.

The capture has 12922 paths and 5 sanitized logs.
