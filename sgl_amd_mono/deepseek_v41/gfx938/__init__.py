# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 FlyDSL decode kernels for gfx938."""

SGLANG_READS = {
    "srt/monokernels/spec.py": ("register", "register(architecture)", "register(path)"),
}


def register():
    try:
        import sglang.srt.monokernels.spec as registry
    except ModuleNotFoundError as exc:
        # DAS exposes the v1 registry here. Newer upstream installations
        # load the gfx950 specs through their own entry point.
        if exc.name in {"sglang.srt.monokernels", "sglang.srt.monokernels.spec"}:
            return
        raise

    for arch in ("DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"):
        registry.register(
            backend="hcu-flydsl",
            architecture=arch,
            path="sgl_amd_mono.deepseek_v41.gfx938.spec:SPEC",
        )
