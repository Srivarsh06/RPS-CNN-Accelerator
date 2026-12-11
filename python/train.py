"""Train the small hardware-friendly CNN. Run:  python train.py [--input skin|outline|raw] [--no-webcam] [--epochs N]
Input : --input skin (default): data/skin32.npz (prep_webcam.py; webcam sessions only);
        --input outline: data/rps32_outline.npz plus data/outline32.npz if it exists;
        --input raw: data/rps32.npz (from prep_data.py) plus data/webcam32.npz if it exists
        (rps_data.py; the input kind is saved in model/metrics.json for quantize and export)
Output: model/rps_cnn.pt, model/metrics.json, model/confusion.png (if matplotlib present)
Each test set (original, webcam) is scored separately; the webcam one holds whole sessions.
Mask inputs (skin, outline) train with augment_mask (geometry plus simulated mask noise), raw
input with augment (geometry plus brightness/contrast jitter).

Architecture (chosen so every op maps to the RTL; no padding, no batchnorm, no bias-free tricks).
C1/C2 are the channel widths (WIDTHS, default 8/16; --widths 4 8 trains the original net).
Both must be multiples of 4: the accelerator runs four output channels at a time.
  input  1x32x32
  conv1  3x3, 1->C1,  valid  -> C1x30x30   ReLU
  pool   2x2 max             -> C1x15x15
  conv2  3x3, C1->C2, valid  -> C2x13x13   ReLU
  pool   2x2 max (floor)     -> C2x6x6
  fc     C2*36 -> 4  (argmax)
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import rps_data

CLASSES = ["rock", "paper", "scissors", "none"]
MODEL_DIR = Path(__file__).resolve().parent / "model"
torch.manual_seed(385); np.random.seed(385)


WIDTHS = (8, 16)


class RPSNet(nn.Module):
    def __init__(self, widths=WIDTHS):
        super().__init__()
        c1, c2 = widths
        if c1 % 4 or c2 % 4:
            raise ValueError(f"channel widths must be multiples of 4, got {widths}")
        self.conv1 = nn.Conv2d(1, c1, 3)
        self.conv2 = nn.Conv2d(c1, c2, 3)
        self.fc = nn.Linear(c2 * 6 * 6, 4)

    @property
    def widths(self):
        return self.conv1.out_channels, self.conv2.out_channels

    @classmethod
    def load(cls, path):
        """Rebuild a saved net at whatever widths it was trained with."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = cls((state["conv1.weight"].shape[0], state["conv2.weight"].shape[0]))
        net.load_state_dict(state)
        return net

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(x.flatten(1))


def augment(x):
    """x: (B,1,32,32) in [0,1]. Random horizontal flip, rotation +-15 deg, scale +-10%,
    shift +-3 px (one affine warp, edges replicated), then brightness/contrast jitter."""
    B = x.shape[0]
    flip = torch.rand(B) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    angle = (torch.rand(B) * 2 - 1) * (15 * np.pi / 180)
    scale = 1 + (torch.rand(B) * 2 - 1) * 0.1
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = torch.cos(angle) / scale; theta[:, 0, 1] = -torch.sin(angle) / scale
    theta[:, 1, 0] = torch.sin(angle) / scale; theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, :, 2] = (torch.rand(B, 2) * 2 - 1) * (3 / 16)   # 3 px; 32 px span 2 units
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    c = 1 + 0.3 * (torch.rand(B, 1, 1, 1) - .5) * 2
    b = 0.15 * (torch.rand(B, 1, 1, 1) - .5) * 2
    return ((out - .5) * c + .5 + b).clamp(0, 1)


def augment_mask(x):
    """x: (B,1,32,32) binary hand masks in [0,1]. Random horizontal flip, rotation +-15 deg,
    scale 0.85-1.15, shift +-3 px (zeros enter at the edges: no hand there), then the mask's own
    failure modes: speckle (up to 4% of pixels flipped), holes (a 3-9 px block cleared, p=0.3)
    and a white-out band from one edge (3-11 px set to 1, p=0.1).
    Picked by leave-one-session-out evaluation (docs/webcam.md)."""
    B = x.shape[0]
    flip = torch.rand(B) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    angle = (torch.rand(B) * 2 - 1) * (15 * np.pi / 180)
    scale = 0.85 * (1.15 / 0.85) ** torch.rand(B)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = torch.cos(angle) / scale; theta[:, 0, 1] = -torch.sin(angle) / scale
    theta[:, 1, 0] = torch.sin(angle) / scale; theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, :, 2] = (torch.rand(B, 2) * 2 - 1) * (3 / 16)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    speckle = torch.rand_like(x) < 0.04 * torch.rand(B, 1, 1, 1)
    x = torch.where(speckle, 1 - x, x)
    for i in torch.nonzero(torch.rand(B) < 0.3).flatten().tolist():
        h, w = np.random.randint(3, 10, 2)
        r, c = np.random.randint(0, 32 - h), np.random.randint(0, 32 - w)
        x[i, :, r:r + h, c:c + w] = 0
    for i in torch.nonzero(torch.rand(B) < 0.1).flatten().tolist():
        k, edge = np.random.randint(3, 12), np.random.randint(4)
        band = [(slice(None), slice(0, k)), (slice(None), slice(32 - k, 32)),
                (slice(None), slice(None), slice(0, k)), (slice(None), slice(None), slice(32 - k, 32))][edge]
        x[i][band] = 1
    return x


def to_tensor(images):
    return torch.tensor(images, dtype=torch.float32)[:, None] / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-webcam", action="store_true", help="train on the original dataset only")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--input", choices=rps_data.INPUTS, default="skin",
                        help="CNN input: skin (skin-color mask, default), outline (background subtracted) "
                             "or raw grayscale")
    parser.add_argument("--widths", type=int, nargs=2, default=WIDTHS, metavar=("C1", "C2"),
                        help=f"conv1 and conv2 channels, multiples of 4 (default {WIDTHS[0]} {WIDTHS[1]})")
    args = parser.parse_args()

    webcam = rps_data.use_webcam(False if args.no_webcam else None, args.input)
    x_train, y_train, tests = rps_data.load(webcam, args.input)
    print(f"input: {args.input}")
    xtr, ytr = to_tensor(x_train), torch.tensor(y_train)
    tests = {name: (to_tensor(x), torch.tensor(y)) for name, (x, y) in tests.items()}
    print(f"train {len(ytr)} images, per class {np.bincount(y_train, minlength=4).tolist()}"
          f" ({'with' if webcam else 'without'} webcam data)")
    for name, (_, y) in tests.items():
        print(f"test '{name}' {len(y)} images, per class {np.bincount(y.numpy(), minlength=4).tolist()}")

    aug = augment_mask if args.input in rps_data.MASK_INPUTS else augment
    net = RPSNet(tuple(args.widths))
    print(f"widths {net.widths}, {sum(p.numel() for p in net.parameters())} params")
    opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    # Recipe picked by 4-fold cross-validation on the training set (docs/accuracy.md)
    EPOCHS, BS = args.epochs, 32
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=EPOCHS * ((len(xtr) + BS - 1) // BS))
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(xtr)); tl = 0
        for i in range(0, len(xtr), BS):
            idx = perm[i:i + BS]
            loss = F.cross_entropy(net(aug(xtr[idx].clone())), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(idx)
        if ep % 10 == 9 or ep == EPOCHS - 1:
            net.eval()
            with torch.no_grad():
                accs = "  ".join(f"{name}_acc {(net(x).argmax(1) == y).float().mean().item():.3f}"
                                 for name, (x, y) in tests.items())
            print(f"epoch {ep+1:3d}  train_loss {tl/len(xtr):.4f}  {accs}")

    net.eval()
    results = {}
    with torch.no_grad():
        tr_acc = (net(xtr).argmax(1) == ytr).float().mean().item()
        for name, (x, y) in tests.items():
            pred = net(x).argmax(1)
            cm = np.zeros((4, 4), int)
            for t, p in zip(y.tolist(), pred.tolist()):
                cm[t, p] += 1
            results[name] = {"test_acc": float((pred == y).float().mean()), "confusion": cm.tolist(), "n_test": len(y)}
    print(f"\nfloat32 train acc: {tr_acc:.4f}")
    for name, r in results.items():
        print(f"float32 '{name}' test accuracy: {r['test_acc']:.4f}  confusion (rows=true, cols=pred) {CLASSES}")
        print(np.array(r["confusion"]))
    print("params:", sum(p.numel() for p in net.parameters()))

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(net.state_dict(), MODEL_DIR / "rps_cnn.pt")
    main = results[rps_data.main_test(results)] if results else {"test_acc": None, "confusion": None, "n_test": 0}
    metrics = {"test_acc": main["test_acc"], "train_acc": tr_acc, "classes": CLASSES,
               "confusion": main["confusion"], "n_test": main["n_test"], "main_test": rps_data.main_test(results),
               "n_train": len(ytr), "epochs": EPOCHS, "widths": list(net.widths), "input": args.input, "tests": results}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8), squeeze=False)
        for ax, (name, r) in zip(axes[0], results.items()):
            cm = np.array(r["confusion"]); ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(4), CLASSES, rotation=30); ax.set_yticks(range(4), CLASSES)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="w" if cm[i, j] > cm.max() / 2 else "k")
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name} test {r['test_acc']*100:.1f}%")
        fig.tight_layout(); fig.savefig(MODEL_DIR / "confusion.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
