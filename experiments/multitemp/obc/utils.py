import torch


def ising_energy(cfgs, pbdc=False):
    assert cfgs.dim() == 3
    L = cfgs.shape[1]
    energy = torch.zeros(cfgs.size(0), device=cfgs.device, dtype=torch.float)
    # Horizontal interactions (right direction)
    energy += -torch.sum(cfgs[:, :, : L - 1] * cfgs[:, :, 1:], dim=(1, 2))
    # Vertical interactions (down direction)
    energy += -torch.sum(cfgs[:, : L - 1, :] * cfgs[:, 1:, :], dim=(1, 2))
    if pbdc:
        # Periodic boundary conditions
        energy += -torch.sum(cfgs[:, :, 0] * cfgs[:, :, L - 1], dim=1)  # Horizontal wrap
        energy += -torch.sum(cfgs[:, 0, :] * cfgs[:, L - 1, :], dim=1)  # Vertical wrap

    return energy


def dec2bin(x, length):
    mask = 2 ** torch.arange(length - 1, -1, -1).to(x.device, x.dtype)
    return x.unsqueeze(-1).bitwise_and(mask).ne(0).int()


def bin2dec(b, length):
    mask = 2 ** torch.arange(length - 1, -1, -1).to(b.device, torch.int)
    return torch.sum(mask * b.int(), -1)


def gen_all_binary_vectors(length):
    return (torch.arange(2**length).unsqueeze(1) >> torch.arange(length - 1, -1, -1)) & 1


def patch_to_config(patched, L, px, py=None):
    """
    Transforms a patched representation back into 2D Ising configurations.

    Args:
        patched (torch.Tensor): The patched representation of shape (bs, (L//px)*(L//py)).
        L (int): The original lattice size.
        px (int): The patch size along the x-axis (width).
        py (int, optional): The patch size along the y-axis (height). If None, defaults to px.

    Returns:
        torch.Tensor: The reconstructed Ising configurations of shape (bs, L, L).
    """
    if py is None:
        py = px

    bs = patched.shape[0]
    num_patches_x = L // px  # Number of patches along x-axis
    num_patches_y = L // py  # Number of patches along y-axis

    # Convert the decimal representation back to binary patches
    binary_patches = dec2bin(patched, px * py)
    binary_patches = binary_patches.view(bs, num_patches_y, num_patches_x, py, px)

    # Reshape and combine the patches to reconstruct the configurations
    binary_patches = binary_patches.permute(0, 1, 3, 2, 4).contiguous()
    reconstructed_configs = binary_patches.view(bs, L, L)

    return reconstructed_configs
