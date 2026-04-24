import numpy as np


# Precompute 20-point Gauss-Legendre quadrature nodes/weights for [0, 1]
_gl_x, _gl_w = np.polynomial.legendre.leggauss(20)
_gl_x01 = (_gl_x + 1) / 2  # transform from [-1,1] to [0,1]
_gl_w01 = _gl_w / 2


class InductionMatch():
    """Model the axisymetric induction from rotor average induction including tip and root correction
    This model is extracted from jdwm written by Jaime Liew"""

    def __init__(self, r_max=3, Nr=501, Nb=3, delta=0.1, root_a=1.256):
        self.r_max = r_max
        self.Nr = Nr
        self.Nb = Nb
        self.delta = delta
        self.root_a = root_a

        self._root_b = (np.exp(self.root_a) - 1) / self.root_a
        # Precompute root correction at GL nodes (tsr-independent)
        self._root_corr_gl = 1 - np.exp(-self.root_a * (_gl_x01 / self.delta) ** self._root_b)

    def _tip_correction(self, x, tsr):
        return (2 / np.pi * np.arccos(np.exp(-self.Nb / 2 * np.sqrt(1 + tsr ** 2) * (1 - x))))

    def _root_correction(self, x):
        return 1 - np.exp(-self.root_a * (x / self.delta) ** self._root_b)

    def __call__(self, a_target, tsr, r=None):
        a_mean = a_target
        # Fast Gauss-Legendre quadrature instead of scipy.integrate.quad
        tip_gl = self._tip_correction(_gl_x01, tsr)
        integrand = tip_gl * self._root_corr_gl * _gl_x01
        quad_result = np.dot(_gl_w01, integrand)
        a_hat = a_mean / (2 * quad_result)
        if r is None:
            r = np.linspace(0, self.r_max, self.Nr)
        a = np.zeros_like(r)
        a[r <= 1] = (a_hat * self._tip_correction(r[r <= 1], tsr) * self._root_correction(r[r <= 1]))

        return r, a
