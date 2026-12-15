import argparse

parser = argparse.ArgumentParser()

# Physical config
group = parser.add_argument_group("Physical config")
group.add_argument("--L", type=int, default=16, help="System size, default: 16")
group.add_argument("--beta", type=float, default=1.0, help="Beta, default: 1.0")
group.add_argument("--annealing", type=float, default=0.998, help="Annealing rate, default: 0.998, 0 to disable")

# Transformer config
group = parser.add_argument_group("Transformer config")
# group.add_argument("--ps", type=int, default=2, help="Patch size, default: 2")
group.add_argument("--px", type=int, default=2, help="Patch size along x axis, default: 2")
group.add_argument("--py", type=int, default=2, help="Patch size along y axis, default: 2")
# phy-dim and max-len is calculated from L, ps
# group.add_argument("--phy-dim", type=int, default=16, help="Physical dimension, default: 16")
# group.add_argument("--max-len", type=int, default=16, help="Max length, default: 16")
group.add_argument("--emb-dim", type=int, default=64, help="Embedding dimension, default: 16")
group.add_argument("--mlp-dim", type=int, default=256, help="MLP dimension, default: 64")
group.add_argument("--num-heads", type=int, default=8, help="Number of heads, default: 1")
group.add_argument("--num-layers", type=int, default=1, help="Number of layers, default: 1")
group.add_argument("--use-bias", action="store_true", help="Use bias in transformer")
group.add_argument("--beta-dim", type=int, default=10, help="Number of beta values (vocabulary size), default: 10")

# Training config
group = parser.add_argument_group("Training config")
group.add_argument("--seed", type=int, default=1, help="Random seed, default: 1")
group.add_argument("--lr", type=float, default=1e-3, help="Learning rate, default: 1e-3")
group.add_argument("--use-lr-scheduler", action="store_true", help="Use learning rate scheduler")
group.add_argument(
    "--lr-final-ratio", type=float, default=0.1, help="Final learning rate ratio to initial lr, default: 0.1"
)
group.add_argument("--epochs", type=int, default=100000, help="Number of epochs, default: 10000")
group.add_argument("--batch-size", type=int, default=1024, help="Batch size, default: 1024")
group.add_argument("--device", type=str, default="cuda:0", help="device, default: cuda:0")
group.add_argument("--path", type=str, default="./output/test", help="Output path")
group.add_argument("--log-interval", type=int, default=10, help="Log interval, default: 10")
group.add_argument("--load-pool", action="store_true", help="Load sample pool")

group.add_argument("--save-model", action="store_true", help="Save model")
group.add_argument("--load-model", action="store_true", help="Load model")
# group.add_argument("--model-path", type=str, default="./output/test/model.pt", help="Model path")

args = parser.parse_args()