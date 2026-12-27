import torch
from typing import Dict


def get_all_sub_modules(module: torch.nn.Module, prefix_name: str) -> Dict[str, torch.nn.Module]:
    """Return all submodules of `module` by name, with `prefix_name` prepended."""
    all_modules = {}
    for name, module in module.named_modules(prefix=prefix_name):
        all_modules[name] = module
    return all_modules

def get_target_sub_modules(
        module: torch.nn.Module, prefix_name: str, target_sub_module: torch.nn.Module
    ) -> Dict[str, torch.nn.Module]:
    """Return the submodules of type `target_sub_module` by name."""
    target_modules = {}
    
    for name, module in module.named_modules(prefix=prefix_name):
        if isinstance(module, target_sub_module):
            target_modules[name] = module
    
    return target_modules

def get_module_parameters(
        module: torch.nn.Module, prefix_name: str = ""
    ) -> Dict[str, torch.nn.Parameter]:
    """Return all parameters of `module` by name."""
    return dict(module.named_parameters(prefix=prefix_name))

def update_module_parameters(
        module: torch.nn.Module, new_params: Dict[str, torch.Tensor], prefix_name: str = ""
    ) -> None:
    """Replace every parameter of `module` with the tensor of the same name in `new_params`."""
    
    expected = set(get_module_parameters(module, prefix_name))
    assert expected == set(new_params), f"missing: {expected - set(new_params)}, extra: {set(new_params) - expected}"
    for name, sub_module in module.named_modules(prefix=prefix_name):
        for local_name, _ in list(sub_module.named_parameters(recurse=False)):
            sub_module._parameters[local_name] = new_params[name + "." + local_name if name else local_name]
