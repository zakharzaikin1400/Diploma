import numpy as np
from config import SIGMA_XI, SIGMA_WE, SIGMA_V, ALPHA, BETA, h1, h2, h3, h4

def generate_data(num_traj=100, T=1000, clip_x=50.0):
    all_z, all_x = [], []
    for _ in range(num_traj):
        x = np.zeros(T)
        x[0] = 0.0
        z = np.zeros((4, T))
        for k in range(1, T):
            xi = np.random.normal(0, SIGMA_XI)
            we = np.random.normal(0, SIGMA_WE)
            ve = [np.random.normal(0, sv) for sv in SIGMA_V]
            w = ALPHA * xi + we
            x_prev = np.clip(x[k-1], -clip_x, clip_x)
            x_new = (0.5 * x_prev
                     + 25 * x_prev / (1 + x_prev**2)
                     + 8 * np.cos(1.2 * (k-1))
                     + w)
            x[k] = np.clip(x_new, -clip_x, clip_x)
            z[0, k] = h1(x[k]) + BETA[0] * xi + ve[0]
            z[1, k] = h2(x[k]) + BETA[1] * xi + ve[1]
            z[2, k] = h3(x[k]) + BETA[2] * xi + ve[2]
            z[3, k] = h4(x[k]) + BETA[3] * xi + ve[3]
        all_z.append(z[:, 1:].T)
        all_x.append(x[1:])
    return np.vstack(all_z), np.vstack(all_x).reshape(-1, 1)

def generate_test_data(num_traj=5, T=1000, clip_x=50.0):
    all_z, all_x = [], []
    for _ in range(num_traj):
        x = np.zeros(T)
        x[0] = 0.0
        z = np.zeros((4, T))
        for k in range(1, T):
            xi = np.random.normal(0, SIGMA_XI)
            we = np.random.normal(0, SIGMA_WE)
            ve = [np.random.normal(0, sv) for sv in SIGMA_V]
            w = ALPHA * xi + we
            x_prev = np.clip(x[k-1], -clip_x, clip_x)
            x_new = (0.5 * x_prev
                     + 25 * x_prev / (1 + x_prev**2)
                     + 8 * np.cos(1.2 * (k-1))
                     + w)
            x[k] = np.clip(x_new, -clip_x, clip_x)
            z[0, k] = h1(x[k]) + BETA[0] * xi + ve[0]
            z[1, k] = h2(x[k]) + BETA[1] * xi + ve[1]
            z[2, k] = h3(x[k]) + BETA[2] * xi + ve[2]
            z[3, k] = h4(x[k]) + BETA[3] * xi + ve[3]
        all_z.append(z[:, 1:].T)
        all_x.append(x[1:])
    return np.vstack(all_z), np.vstack(all_x).reshape(-1, 1)