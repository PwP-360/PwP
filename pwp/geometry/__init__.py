# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Pi3 "split" geometry for PwP: ERP/rig/single-view inputs -> one A-only Pi3 cloud -> ERP PCD video.

Modules: ``erp`` (conventions, ERP <-> perspective), ``views`` (8 anchors), ``rigs`` (rig_json v1,
presets, rig -> ERP), ``single_view`` (``--image``), ``pi3_reconstruction`` (A-only Pi3),
``trajectories`` (presets, ``--poses``), ``renderer`` (ERP splatting), ``alignment`` (B -> A gauge,
data preparation only), ``poses`` (SE(3) helpers). Pure numpy/torch/OpenCV/PIL; no Cosmos imports.
"""
