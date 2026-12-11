"""Re-check the saved model without retraining. Run:  python evaluate.py
Loads model/rps_cnn.pt, scores the training data and every test set (original, and webcam if
prep_webcam.py has built it), and sanity-checks that no test image appears in training.
"""
import numpy as np
import torch
import rps_data
from train import MODEL_DIR, RPSNet, CLASSES


def main():
    x_train, y_train, tests = rps_data.load()
    print(f"train {len(y_train):4d} images, per class {dict(zip(CLASSES, np.bincount(y_train, minlength=4).tolist()))}"
          f" ({'with' if rps_data.use_webcam() else 'without'} webcam data, {rps_data.trained_input()} input)")
    train_hashes = {x.tobytes() for x in x_train}
    for name, (x, y) in tests.items():
        print(f"test '{name}' {len(y):4d} images, per class {dict(zip(CLASSES, np.bincount(y, minlength=4).tolist()))}")
        # No test image may appear verbatim in the training set.
        print(f"  test images duplicated in train: {sum(img.tobytes() in train_hashes for img in x)}")

    net = RPSNet.load(MODEL_DIR / "rps_cnn.pt").eval()
    print("widths:", net.widths, " params:", sum(p.numel() for p in net.parameters()))

    with torch.no_grad():
        for name, (x, y) in [("train", (x_train, y_train))] + list(tests.items()):
            pred = net(torch.tensor(x, dtype=torch.float32)[:, None] / 255).argmax(1).numpy()
            print(f"{name} accuracy: {np.mean(pred == y):.4f}")
            if name != "train":
                cm = np.zeros((4, 4), int)
                np.add.at(cm, (y, pred), 1)
                print(f"  confusion (rows=true, cols=pred) {CLASSES}")
                print(cm)


if __name__ == "__main__":
    main()
