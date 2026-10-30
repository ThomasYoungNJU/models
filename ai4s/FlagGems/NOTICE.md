# Attribution and source boundaries

FlagGems bases are derived from the exact upstream commits/original wheel listed in platforms.lock.json and from the qualified project deltas in reproduction/fg. Each base retains upstream source headers, metadata and LICENSE. Apache2.0 license texts are additionally preserved in reproduction/upstream_licenses. The original wheel metadata under bases/mthreads/original-wheel-metadata is provenance, not an installation RECORD for the modified tree.

The common supplement is an exact copy of ai4s/fengwu/fengwu_gems plus fengwu_version.py. Original derived/backported-kernel headers and LICENSE.FlagGems are retained. The bundle version1.0.10 identifies this project's source release; upstream version fields in each base remain unchanged and are not a claim that all vendor distributions share one upstream commit.

No Torch, Triton/FlagTree, SDK, drivers, container images, privatekeys, tokens, weights or datasets are included. Their qualified environments remain external deployment inputs. Only the non-runtime third-party Hugo documentation theme is omitted from the copied upstream repository shells; platforms.lock.json lists the exact omitted paths. All accepted flag_gems package files are present and hash-verified.
