# GitHub Package Notes

This repository was rebuilt from a larger internal submission archive.

What was changed for public packaging:

- removed checkpoints, cached tensors, and other large binaries
- dropped redundant backup code trees
- removed archived log directories from the initial GitHub package
- changed configs to use repository-relative `data/` and `ckpts/` paths
- changed helper scripts to write outputs under the repository `logs/` directory by default

What was not rewritten:

- rebuttal summary markdown files may still describe historical runs from the larger archive
