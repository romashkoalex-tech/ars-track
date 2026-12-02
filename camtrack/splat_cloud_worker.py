"""Read Gaussian centers and convert their DC coefficients to display RGB."""

import os
import sys

import numpy as np
import open3d as o3d


def main(directory):
    os.chdir(directory)
    cloud = o3d.t.io.read_point_cloud("gaussians.ply")
    xyz = cloud.point.positions.numpy()
    rgb = 255 * (.5 + .28209479177387814 * cloud.point.f_dc.numpy())
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
    np.savez("result.npz", xyz=xyz[valid], rgb=np.clip(np.rint(rgb[valid]), 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main(sys.argv[1])
