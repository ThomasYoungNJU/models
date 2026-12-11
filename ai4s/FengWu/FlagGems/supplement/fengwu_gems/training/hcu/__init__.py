"""The accepted serial FP32 training composition; no tuning or research lookup."""


def install(trainer):
    from . import attention_layout, fp32_bmm, loss_views, pyramid, rope

    model = trainer.model["lgunet_all"]
    undo = []
    metadata = {"matrix": fp32_bmm.configure(exact_only=True)}
    try:
        metadata["rope"] = rope.install(model)
        undo.append(lambda: rope.uninstall(model))
        restore, metadata["loss_views"] = loss_views.install(trainer)
        undo.append(restore)
        metadata["attention_layout"], restore = attention_layout.install(
            trainer,
            validate_masks=False,
            window_layout=True,
            dense_mask=True,
            flatten_residual=False,
            blas=True,
        )
        undo.append(restore)
        metadata["pyramid"] = pyramid.install(model)
        undo.append(lambda: pyramid.uninstall(model))
    except BaseException:
        for restore in reversed(undo):
            restore()
        raise

    def close():
        for restore in reversed(undo):
            restore()
        fp32_bmm.close()

    return metadata, close
