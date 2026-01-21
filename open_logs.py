#!/usr/bin/env python3

import numpy as np
import glob
import os

X_DIR = "/home/jeff/vicon_quad_ws"

def load_all_X(x_dir):
    files = sorted(glob.glob(os.path.join(x_dir, "X_*.npy")))
    if not files:
        raise RuntimeError(f"No X_*.npy files found in {x_dir}")

    X_list = []
    for f in files:
        X = np.load(f, allow_pickle=True)
        X_list.append(X)

    return X_list


if __name__ == "__main__":
    X_list = load_all_X(X_DIR)

    print(f"Loaded {len(X_list)} MPC trajectories")

    # Example inspections
    X0 = X_list[0]
    print("X[0] shape:", X0.shape)
    print(X0[0])
    print("X[0] dtype:", X0.dtype)

    # Example: stack if shapes match
    try:
        X_stack = np.stack(X_list, axis=0)
        print("Stacked X shape:", X_stack.shape)
    except ValueError:
        print("X have different shapes; keeping as list")
