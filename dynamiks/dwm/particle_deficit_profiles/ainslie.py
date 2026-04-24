import numpy as np
from dynamiks.dwm.particle_deficit_profiles.particle_deficit_profile import ParticleDeficitGenerator, \
    ParticleDeficitProfile
from jDWM import BoundaryCondition
from jDWM import EddyViscosityModel
from jDWM.Solvers import implicit
from jDWM.EddyViscosityModel import madsen, larsen, IEC, keck
from jDWM.Ainslie import make_transition_matrix, calculate_radial_velocity
import inspect
import warnings
import numba


@numba.njit(cache=True)
def _thomas_solve(ab, B):
    """Solve tridiagonal system Ax=B using Thomas algorithm.
    ab is (3, N) banded format: ab[0,1:]=upper, ab[1,:]=diag, ab[2,:-1]=lower."""
    N = len(B)
    d = ab[1].copy()
    b = B.copy()
    upper = ab[0].copy()
    lower = ab[2].copy()

    for i in range(1, N):
        w = lower[i - 1] / d[i - 1]
        d[i] -= w * upper[i]
        b[i] -= w * b[i - 1]

    x = np.empty(N)
    x[N - 1] = b[N - 1] / d[N - 1]
    for i in range(N - 2, -1, -1):
        x[i] = (b[i] - upper[i + 1] * x[i + 1]) / d[i]
    return x


@numba.njit(cache=True)
def _fast_gradient(U, dr):
    """Compute gradient of uniformly-spaced U, matching np.gradient behavior."""
    N = len(U)
    out = np.empty(N)
    out[0] = (U[1] - U[0]) / dr
    for i in range(1, N - 1):
        out[i] = (U[i + 1] - U[i - 1]) / (2.0 * dr)
    out[N - 1] = (U[N - 1] - U[N - 2]) / dr
    return out


@numba.njit(cache=True)
def _fast_evolve(r, U, V, visc, dx, dr):
    """Complete Ainslie evolve step in a single numba function.

    Inlines: transition matrix build + Thomas solve + radial velocity computation.
    """
    Nr = len(r)

    # --- Build banded matrix ab and RHS B ---
    ab = np.zeros((3, Nr))
    B = np.empty(Nr)

    # Interior points
    for j in range(1, Nr - 1):
        ab[2, j - 1] = -V[j] / (2 * dr) + visc[j] / (2 * r[j] * dr) - visc[j] / dr**2
        ab[1, j] = U[j] / dx + 2 * visc[j] / dr**2
        ab[0, j + 1] = V[j] / (2 * dr) - visc[j] / (2 * r[j] * dr) - visc[j] / dr**2

    # Wake center boundary
    ab[1, 0] = U[0] / dx + 2 * visc[0] / dr**2
    ab[0, 1] = -2 * visc[0] / dr**2
    # Wake edge boundary
    ab[2, Nr - 2] = 0.0
    ab[1, Nr - 1] = 1.0 / dx

    # RHS
    for j in range(Nr - 1):
        B[j] = U[j]**2 / dx
    B[Nr - 1] = U[Nr - 1] / dx

    # --- Thomas solve ---
    U_out = _thomas_solve(ab, B)

    # --- Radial velocity from continuity ---
    rdudx = r * (U_out - U) / dx
    V_out = np.zeros(Nr)
    cumsum_val = 0.0
    for j in range(1, Nr):
        cumsum_val += (rdudx[j] + rdudx[j - 1]) * dr / 2
        V_out[j] = -cumsum_val / r[j]

    return U_out, V_out


@numba.njit(cache=True)
def _madsen_visc(x, r, U, TI, k1, k2):
    """Inlined madsen eddy viscosity (avoids Python dispatch overhead)."""
    Nr = len(r)
    # wake_width: find radius encapsulating 95% of deficit
    total_def = 0.0
    for j in range(Nr - 1):
        total_def += (1.0 - U[j + 1]) * (r[j + 1] ** 2 - r[j] ** 2)
    width = 0.0
    if total_def > 0:
        cum = 0.0
        for j in range(Nr - 1):
            cum += (1.0 - U[j + 1]) * (r[j + 1] ** 2 - r[j] ** 2)
            if cum / total_def < 0.95:
                width = (r[j] + r[j + 1]) * 0.5
    # madsen filter functions
    if x < 4.0:
        x1 = x / 4.0
    else:
        x1 = 1.0
    if x < 4.0:
        x2 = 0.0625
    elif x < 12.0:
        x2 = 0.025 * x - 0.0375
    elif x < 20.0:
        x2 = 0.00105 * (x - 12.0) ** 3 + 0.025 * x - 0.0375
    else:
        x2 = 1.0
    U_min = U[0]
    for j in range(1, Nr):
        if U[j] < U_min:
            U_min = U[j]
    val = x1 * k1 * TI + x2 * k2 * width * (1.0 - U_min)
    result = np.empty(Nr)
    for j in range(Nr):
        result[j] = val
    return result


@numba.njit(cache=True)
def _evolve_loop_madsen(r, U, V, dr, step_dx, target_x_R, evolved_x_R, TI, k1, k2):
    """Full evolution loop in numba with inlined madsen viscosity."""
    while (evolved_x_R + step_dx) < target_x_R:
        evolved_x_R += step_dx
        visc = _madsen_visc(evolved_x_R, r, U, TI, k1, k2)
        U, V = _fast_evolve(r, U, V, visc, step_dx, dr)
    remainder = target_x_R - evolved_x_R
    if remainder > 1e-12:
        evolved_x_R += remainder
        visc = _madsen_visc(evolved_x_R, r, U, TI, k1, k2)
        U, V = _fast_evolve(r, U, V, visc, remainder, dr)
    return U, V, evolved_x_R


class ViscosityModelWrapper():
    def __init__(self, viscosity_model):
        self.visocity_model_cls = viscosity_model.__class__
        self.kwargs = {k: getattr(viscosity_model, k, 'missing')
                       for k in inspect.getfullargspec(viscosity_model.__init__).args[2:]}

    def __call__(self, TI):
        return self.visocity_model_cls(TI=TI, **self.kwargs)


class jDWMAinslieGenerator(ParticleDeficitGenerator):
    def __init__(self, boundaryConditionModel=BoundaryCondition.madsen,
                 viscosity_model=EddyViscosityModel.madsen, solver=implicit(),
                 scale_with_freestream=False, r_max=3, n_r=51, dx=0.1):
        """
        Parameters
        ----------
        boundaryConditionModel : jDWM.BoundaryConditionModel, optional
            boundary condition
        viscosity_model : jDWM.EddyViscosityModel, optional
            Eddy viscosity model, class or object (TI will be overriden, so it can be set to TI=1)
        solver : jDWM.Solver, optional
            solver
        scale_with_freestream : bool, optional
            Specify if normalized ainlie deficit should be scaled with freestream (i.e. without wakes) or
            effective wind speed including wakes (default)
        r_max : int or float
            Width of axisymmetric control volume [R] (normalized by rotor radius)
        n_r : int
            Number of points in axisymmetric control volume
        """
        if inspect.isclass(viscosity_model):
            viscosity_model = viscosity_model(TI=1)
        assert (isinstance(viscosity_model, EddyViscosityModel.EddyViscosityModel))
        assert issubclass(boundaryConditionModel, BoundaryCondition.BoundaryCondition)
        self.viscosity_model = ViscosityModelWrapper(viscosity_model)  # wrap to allow change of TI
        self.solver = solver
        self.boundaryConditionModel = boundaryConditionModel()
        self.scale_with_freestream = scale_with_freestream
        self.r_max = r_max
        self.n_r = n_r
        dr = r_max / (n_r - 1)
        if isinstance(solver, implicit) and (dr > .2 or dx < dr**2 * 25):
            warnings.warn(
                "The implicit solver is probably unstable for the current dr and dx. See https://doi.org/10.5194/wes-8-1387-2023 figure 2",
                RuntimeWarning)

        self.dx = dx

    def get_kwargs_func(self):
        r_cached = np.linspace(0, self.r_max, self.n_r)
        _cache_ws = {}
        _cache_result = {}

        def kwargs_func(windTurbine):
            if self.scale_with_freestream:
                u_scale = windTurbine.rotor_avg_freestream[0]
            else:
                u_scale = windTurbine.rotor_avg_windspeed[0]
            wt_idx = windTurbine.idx
            ws_val = float(u_scale)
            if wt_idx in _cache_ws and _cache_ws[wt_idx] == ws_val:
                cached = _cache_result[wt_idx]
                return {'u_scale': u_scale, 'a': cached['a'],
                        'TI': cached['TI'], 'D': cached['D'], 'CT': cached['CT']}
            result = {'u_scale': u_scale,
                      'a': windTurbine.axisymetric_induction(r_cached)[:, 0],
                      'TI': windTurbine.rotor_avg_ti()[0],
                      'D': windTurbine.diameter(),
                      'CT': windTurbine.ct()}
            _cache_ws[wt_idx] = ws_val
            _cache_result[wt_idx] = result
            return result
        return kwargs_func

    def new_particle_deficit(self, particle_position, ip, u_scale, a, TI, D, CT):
        r = self._r_cached if hasattr(self, '_r_cached') else np.linspace(0, self.r_max, self.n_r)
        if not hasattr(self, '_r_cached'):
            self._r_cached = r
        U, V = self.boundaryConditionModel(r, a)
        kwargs = dict(D_src_il=np.reshape(D, (1, 1)),
                      ct_ilk=np.reshape(CT, (1, 1, 1)),
                      )
        return AinslieDeficitProfile(generator=self, particle_position=particle_position, ip=ip,
                                     u_scale=u_scale,
                                     diameter=D, r=r, U=U, V=V, TI=TI, kwargs=kwargs)


class AinslieDeficitProfile(ParticleDeficitProfile):
    def __init__(self, generator, particle_position, ip, diameter, u_scale, r, U, V, TI, kwargs):
        ParticleDeficitProfile.__init__(
            self,
            generator=generator,
            initial_position=particle_position,
            u_scale=u_scale,
            ip=ip)
        self.R = float(np.atleast_1d(diameter)[0]) / 2
        self.r = r
        self.dr = float(r[1] - r[0])
        self.U = U
        self.V = V
        self.dx = float(self.generator.dx or 25. * self.dr**2)
        self.evolved_x_R = 0.0
        self._dUdr = U * 0
        self._dUdr_dirty = False
        self._u_min = float(U.min())
        self.viscosity_model = self.generator.viscosity_model(TI=TI)
        self.kwargs = kwargs
        self._u_scale_f = float(np.atleast_1d(u_scale)[0])
        # Cache viscosity params for numba fast path
        vm = self.viscosity_model
        if hasattr(vm, 'k1') and hasattr(vm, 'k2') and hasattr(vm, 'TI'):
            self._visc_params = (float(vm.TI), float(vm.k1), float(vm.k2))
        else:
            self._visc_params = None

    @property
    def dUdr(self):
        if self._dUdr_dirty:
            self._dUdr = _fast_gradient(self.U, self.dr)
            self._dUdr_dirty = False
        return self._dUdr

    @dUdr.setter
    def dUdr(self, value):
        self._dUdr = value
        self._dUdr_dirty = False

    def _evolve_step(self, dx):
        """Single evolution step using fast Thomas solver, deferring gradient."""
        self.evolved_x_R = float(self.evolved_x_R + dx)
        visc = self.viscosity_model(float(self.evolved_x_R), self.r, self.U)
        self.U, self.V = _fast_evolve(self.r, self.U, self.V, visc, dx, self.dr)
        self._dUdr_dirty = True

    def _evolve_to(self, target_x_R):
        """Evolve profile to target_x_R, deferring gradient computation."""
        if self._visc_params is not None:
            # Full numba fast path for madsen-family viscosity models
            TI, k1, k2 = self._visc_params
            self.U, self.V, self.evolved_x_R = _evolve_loop_madsen(
                self.r, self.U, self.V, self.dr, self.dx,
                target_x_R, self.evolved_x_R, TI, k1, k2)
        else:
            # Fallback for other viscosity models
            step_dx = self.dx
            r = self.r
            dr = self.dr
            visc_model = self.viscosity_model
            U = self.U
            V = self.V
            evolved = self.evolved_x_R
            while (evolved + step_dx) < target_x_R:
                evolved = float(evolved + step_dx)
                visc = visc_model(evolved, r, U)
                U, V = _fast_evolve(r, U, V, visc, step_dx, dr)
            remainder = target_x_R - evolved
            if remainder > 1e-12:
                evolved = float(evolved + remainder)
                visc = visc_model(evolved, r, U)
                U, V = _fast_evolve(r, U, V, visc, remainder, dr)
            self.U = U
            self.V = V
            self.evolved_x_R = evolved
        self._dUdr_dirty = True

    def evolve_profile(self, dx):
        self._evolve_step(dx)

    def _get_profile_norm(self, rel_x, rel_y, rel_z):
        rel_x, rel_y, rel_z = [v / self.R for v in [rel_x, rel_y, rel_z]]
        deficit = np.zeros(rel_x.shape)
        for x in np.sort(np.unique(rel_x)):
            m = rel_x == x
            self._evolve_to(x)
            deficit[m] = np.interp(rel_y[m]**2 + rel_z[m]**2, self.r**2, 1 - self.U)
        return deficit

    def _get_profile_norm_gradient(self, rel_x, rel_y, rel_z):
        rel_x, rel_y, rel_z = [v / self.R for v in [rel_x, rel_y, rel_z]]
        assert len(np.unique(rel_x)) == 1
        assert np.unique(rel_x) <= self.evolved_x_R, (self.ip,
                                                      np.unique(rel_x), self.evolved_x_R)  # Call get_profile first
        deficit_gradient_norm = np.interp(rel_y**2 + rel_z**2, self.r**2, self.dUdr)
        return deficit_gradient_norm / self.R

    def deficit_norm_magnitude(self, rel_x):
        if isinstance(rel_x, (list, np.ndarray)):
            target_x_R = float(rel_x[0]) / self.R
        else:
            target_x_R = float(rel_x) / self.R
        if target_x_R > self.evolved_x_R:
            if self._visc_params is not None:
                TI, k1, k2 = self._visc_params
                self.U, self.V, self.evolved_x_R = _evolve_loop_madsen(
                    self.r, self.U, self.V, self.dr, self.dx,
                    target_x_R, self.evolved_x_R, TI, k1, k2)
            else:
                self._evolve_to(target_x_R)
            self._dUdr_dirty = True
            self._u_min = float(self.U.min())
        return self._u_scale_f * (1.0 - self._u_min)

    def _get_wake_radius(self, rel_x):
        dU = 1 - self.U
        lim = dU.max() * np.exp(-2)  # 2*sigma assuming gaussian profile
        return np.reshape(self.r[np.argmin(dU > lim)] * self.R, rel_x.shape)
