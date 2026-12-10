"""Qualified exact S5000 inference layouts and operation-order-preserving fusion."""
def install(model):
 from . import unused_mean,layout_opt,selected_norm,surface_layout,conv_layout,decoder_cat,norm_chain,head_layout,rope_scale
 return [unused_mean.install(model),layout_opt.install(model),selected_norm.install(model),surface_layout.install(model),conv_layout.install(model),decoder_cat.install(model),norm_chain.install(model),head_layout.install(model),rope_scale.install(model)]
