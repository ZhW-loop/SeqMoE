import torch
import functools

class ModelHook:
    """Base class for hooks that run before and after the forward pass of a module.

    `no_grad` selects whether the forward pass runs under `torch.no_grad()`.
    """

    no_grad = True

    def init_hook(self, module):
        """Called when the hook is attached to `module`. Returns the module."""
        return module

    def pre_forward(self, module, *args, **kwargs):
        """Called before the forward pass. Returns the arguments to pass to it."""
        return args, kwargs

    def post_forward(self, module, output):
        """Called after the forward pass. Returns the output to pass on."""
        return output

    def detach_hook(self, module):
        """Called when the hook is removed from `module`. Returns the module."""
        return module


class RouterSyncHook(ModelHook):
    """Copies the ids of the active experts to the host, which synchronizes the device."""

    def __init__(self):
        pass    
    def pre_forward(self, module, *args, **kwargs):
        return super().pre_forward(module, *args, **kwargs)
    
    def post_forward(self, module, output):
        router_logits, router_scores, router_indices = output
        _ = torch.unique(router_indices).cpu().tolist()
        return output

class SequentialHook(ModelHook):
    """Chains several hooks. `post_forward` runs them in reverse order."""

    def __init__(self, *hooks):
        self.hooks = hooks

    def init_hook(self, module):
        for hook in self.hooks:
            module = hook.init_hook(module)
        return module

    def pre_forward(self, module, *args, **kwargs):
        for hook in self.hooks:
            args, kwargs = hook.pre_forward(module, *args, **kwargs)
        return args, kwargs

    def post_forward(self, module, output):
        for hook in reversed(self.hooks):
            output = hook.post_forward(module, output)
        return output

    def detach_hook(self, module):
        for hook in self.hooks:
            module = hook.detach_hook(module)
        return module


def add_hook_to_module(module: torch.nn.Module, hook: ModelHook, append: bool = True):
    """Attach `hook` to `module` by wrapping its `forward` method.

    Args:
        module: The module to attach the hook to.
        hook: The hook to attach.
        append: Whether to chain the hook after an existing one instead of replacing it.

    Returns:
        The module, modified in place.
    """

    if append and (getattr(module, "_hf_hook", None) is not None):
        old_hook = module._hf_hook
        remove_hook_from_module(module)
        hook = SequentialHook(old_hook, hook)

    if hasattr(module, "_hf_hook") and hasattr(module, "_old_forward"):
        # Replace the existing hook, keeping the original forward method.
        old_forward = module._old_forward
    else:
        old_forward = module.forward
        module._old_forward = old_forward

    module = hook.init_hook(module)
    module._hf_hook = hook

    def new_forward(module, *args, **kwargs):
        args, kwargs = module._hf_hook.pre_forward(module, *args, **kwargs)
        if module._hf_hook.no_grad:
            with torch.no_grad():
                output = module._old_forward(*args, **kwargs)
        else:
            output = module._old_forward(*args, **kwargs)
        return module._hf_hook.post_forward(module, output)

    module.forward = functools.update_wrapper(functools.partial(new_forward, module), old_forward)

    return module

def remove_hook_from_module(module: torch.nn.Module, recurse=False):
    """Detach the hook of `module`, if any, and restore its original `forward` method.

    With `recurse`, the hooks of all submodules are removed too.
    """

    if hasattr(module, "_hf_hook"):
        module._hf_hook.detach_hook(module)
        delattr(module, "_hf_hook")

    if hasattr(module, "_old_forward"):
        module.forward = module._old_forward
        delattr(module, "_old_forward")

    if recurse:
        for child in module.children():
            remove_hook_from_module(child, recurse)

    return module