"""Shared helpers of the kernel tests, which compare every kernel with a plain PyTorch reference."""
import torch


def randn(*shape, dtype=torch.bfloat16) -> torch.Tensor:
    return torch.randn(*shape, device="cuda").to(dtype)


def assert_close(actual: torch.Tensor, expected: torch.Tensor, tol: float):
    """Check that the error relative to the RMS of `expected` is at most `tol` everywhere."""
    assert actual.shape == expected.shape
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).abs().max() / expected.square().mean().sqrt()
    assert error <= tol, f"relative error {error:.2e} exceeds {tol:.0e}"


def random_routes(tokens: int, experts: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return distinct random experts for each token and their normalized weights."""
    indices = torch.rand(tokens, experts, device="cuda").topk(top_k, dim=-1).indices
    return indices, torch.rand(tokens, top_k, device="cuda").softmax(-1).to(torch.bfloat16)
