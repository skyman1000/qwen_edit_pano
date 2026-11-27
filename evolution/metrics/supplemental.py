"""Numerical kernels for the supplemental Matterport3D val923 evaluation."""

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist


def seam_ds(rgb):
    """ERP wrap seam. Christensen et al. eqs. 5–6, survey Scharr convention."""
    from scipy.ndimage import correlate

    strip = np.concatenate((rgb[:, -3:], rgb[:, :3]), axis=1)
    gray = strip @ np.array([0.299, 0.587, 0.114])
    kernel = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]])
    edge = np.abs(correlate(gray, kernel, mode='constant')[:, 1:5])
    return float(np.mean(edge[:, 1] / (edge[:, 0] + 0.1) + edge[:, 2] / (edge[:, 3] + 0.1)) / 2)


def psnr(mse):
    """Float RGB in [0,1]. A 1e-12 MSE floor represents exact matches as 120 dB."""
    return -10 * np.log10(np.maximum(mse, 1e-12))


def ws_psnr(real, fake):
    """Latitude-weighted RGB PSNR on two already aligned ERP rasters."""
    height = real.shape[0]
    weights = np.cos(np.pi * ((np.arange(height) + 0.5) / height - 0.5))
    row_mse = np.square(real - fake).mean(axis=(1, 2), dtype=np.float64)
    return float(psnr(np.average(row_mse, weights=weights)))


def kid(real, generated):
    """Full-set unbiased MMD², cubic polynomial kernel on Inception features."""
    x, y = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    dim = x.shape[1]
    xx, yy, xy = ((a @ b.T / dim + 1) ** 3 for a, b in ((x, x), (y, y), (x, y)))
    m, n = len(x), len(y)
    return float((xx.sum() - np.trace(xx)) / (m * (m - 1))
                 + (yy.sum() - np.trace(yy)) / (n * (n - 1)) - 2 * xy.mean())


def prdc(real, generated, k=5):
    """Naeem et al. PRDC using Euclidean distances and strict ball membership."""
    if min(len(real), len(generated)) <= k:
        raise ValueError('PRDC requires more than k samples in each set')
    real_k = np.partition(cdist(real, real, 'sqeuclidean'), k, axis=1)[:, k]
    gen_k = np.partition(cdist(generated, generated, 'sqeuclidean'), k, axis=1)[:, k]
    distance = cdist(real, generated, 'sqeuclidean')
    in_real = distance < real_k[:, None]
    return {'Precision': float(in_real.any(axis=0).mean()),
            'Recall': float((distance < gen_k[None, :]).any(axis=1).mean()),
            'Density': float(in_real.sum(axis=0).mean() / k),
            'Coverage': float((distance.min(axis=1) < real_k).mean())}


def frechet(real, generated):
    """Gaussian Fréchet distance, stable even for N < feature dimension."""
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    mean_delta = real.mean(0) - generated.mean(0)
    x = (real - real.mean(0)) / np.sqrt(len(real) - 1)
    y = (generated - generated.mean(0)) / np.sqrt(len(generated) - 1)
    # Covariances are XᵀX and YᵀY. The covariance cross term is the nuclear norm
    # of XYᵀ. For lower-dimensional embeddings use compact QR factors first.
    if x.shape[1] < min(len(x), len(y)):
        x = linalg.qr(x, mode='r', check_finite=False)[0][:x.shape[1]]
        y = linalg.qr(y, mode='r', check_finite=False)[0][:y.shape[1]]
    distance = mean_delta @ mean_delta + np.square(x).sum() + np.square(y).sum()
    distance -= 2 * linalg.svdvals(x @ y.T, check_finite=False).sum()
    if not np.isfinite(distance) or distance < -1e-6:
        raise ValueError(f'Invalid Fréchet distance: {distance}')
    return float(max(0, distance))


def omni_fid(real, generated):
    """Arrays are [N,6,D] ordered F,R,B,L,U,D. Return both published poolings."""
    poles = [frechet(real[:, i], generated[:, i]) for i in (4, 5)]
    horizontal = frechet(real[:, :4].mean(1), generated[:, :4].mean(1))
    facewise = np.mean([frechet(real[:, i], generated[:, i]) for i in range(4)])
    return {'OmniFID': float(np.mean([horizontal, *poles])),
            'OmniFID-Survey-Pooling': float(np.mean([facewise, *poles]))}
