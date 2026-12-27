from .hook_qwen3 import Qwen3RouterHook


class GptOssRouterHook(Qwen3RouterHook):
    """Router hook of GPT-OSS.

    `GptOssTopKRouter` returns the same (logits, scores, indices) as the router of Qwen3-MoE, so
    the offloading steps are the same.
    """
