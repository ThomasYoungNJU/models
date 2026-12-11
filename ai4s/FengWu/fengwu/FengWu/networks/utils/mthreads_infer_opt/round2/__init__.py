"""Qualified exact S5000 inference layouts and operation-order-preserving fusion."""


def install(model):
    from . import (
        conv_layout,
        decoder_cat,
        head_layout,
        layout_opt,
        norm_chain,
        rope_scale,
        selected_norm,
        surface_layout,
        unused_mean,
    )

    return [
        unused_mean.install(model),
        layout_opt.install(model),
        selected_norm.install(model),
        surface_layout.install(model),
        conv_layout.install(model),
        decoder_cat.install(model),
        norm_chain.install(model),
        head_layout.install(model),
        rope_scale.install(model),
    ]
