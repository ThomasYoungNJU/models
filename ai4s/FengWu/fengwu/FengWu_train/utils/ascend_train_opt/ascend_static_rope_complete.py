"""Exact static work plus all-source-observed first-order FP32 project RoPE."""


def install(model):
    from . import ascend_rope_complete, ascend_static

    static = ascend_static.install(model)
    try:
        rope = ascend_rope_complete.install(model)
    except BaseException:
        static.uninstall()
        raise

    class Session:
        def metadata(self):
            return {
                "candidate": "static_complete_project_RoPE",
                "static": static.metadata(),
                "project_rope": rope.metadata(),
                "native_FA": False,
            }

        def uninstall(self):
            rope.uninstall()
            static.uninstall()

    return Session()
