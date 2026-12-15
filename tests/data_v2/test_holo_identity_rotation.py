import numpy as np
from multiflowdock.data_v2.pt_schema_v2 import _rotmat_to_rotvec


def test_float32_identity_product_has_zero_log():
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 0] = np.nextafter(np.float32(1), np.float32(0))
    np.testing.assert_allclose(_rotmat_to_rotvec(matrix), 0, atol=1e-8)


def test_small_rotation_retains_angle_and_sign():
    angle = 1e-4
    matrix = np.array([[np.cos(angle), -np.sin(angle), 0],
                       [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], dtype=np.float32)
    np.testing.assert_allclose(_rotmat_to_rotvec(matrix), [0, 0, angle], atol=1e-8)
