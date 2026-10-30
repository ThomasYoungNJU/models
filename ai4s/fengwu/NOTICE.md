# Attribution and redistribution notice

This directory combines and adapts code from the public FengWu inference and
training repositories:

- Inference: <https://github.com/OpenEarthLab/FengWu>
- Training: <https://github.com/yuchendoudou/FengWu>

The multi-accelerator runtime abstraction, FlagGems policy, portable launchers,
timing summaries, checkpoint policy and compatibility fixes in this directory
were added for this adaptation.

The project FlagGems supplement includes qualified derived kernels, dispatch
glue and backports from the existing personal vendor environments. Original
copyright/license headers are retained. The original FlagGems repository's
license text is included as `fengwu_gems/LICENSE.FlagGems`; source provenance
and exact per-backend prerequisites are recorded in the supplement catalog.
Vendor FlagGems distributions, Torch/Triton SDKs and drivers are not replaced or
redistributed in full. A single project supplement version does not imply the
five vendor upstream bases have the same version or licensing provenance.

No pretrained weights, ERA5 data, sample NPY inputs, generated NetCDF files or
vendor SDK components are redistributed here. Those artifacts remain subject
to their original providers' terms. Before redistributing an upstream artifact,
verify that its license or explicit authorization permits the intended use.

