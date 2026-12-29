"""Exit-plane power for physical seed fields and two input columns."""

import numpy as np
import pytest

from gabes.paraxial import ParaxialGrid


def test_single_arm_multiplies_by_the_full_precision_pixel_area():
    grid = ParaxialGrid.square(.00271, 16)
    field = np.full(grid.shape, 2 + .1j, dtype=np.complex64)
    assert grid.integrated_power(field) == float((abs(field)**2).sum())*grid.pixel_area_m2


def test_integrated_power_preserves_each_arm_and_input_on_a_rectangular_grid():
    grid = ParaxialGrid(np.arange(10)*.125, np.arange(8)*.25)
    y, x = np.indices(grid.shape)
    fields = (x + 1j*y)[..., None, None]*np.array([[1, -2j], [3j, 0]])
    expected = sum(i*i+j*j for i in range(8) for j in range(10))*.125*.25
    np.testing.assert_allclose(grid.integrated_power(fields),
                               expected*np.array([[1, 4], [9, 0]]), rtol=1e-14)
    assert grid.integrated_power(fields[..., 0, 1]) == pytest.approx(4*expected)
    single = fields[..., 0]
    np.testing.assert_allclose(grid.integrated_power(single), [expected, 9*expected])
    with pytest.raises(ValueError, match="grid axes"):
        grid.integrated_power(single.swapaxes(0, 1))
