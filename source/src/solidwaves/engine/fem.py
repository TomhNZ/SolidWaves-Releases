"""Tier 2 interior: Helmholtz FEM in the enclosure air, reduced to terminal impedances.

3D:    integral grad p . grad v - k^2 p v dV + wall loss = -j w rho integral_terminals v_n v dS
2.5D:  the same on a plan section with every term weighted by the local depth h(x, y), plus the loss of the
       top and bottom walls (depth-averaged pressure; valid below the first height mode).
The wall loss is the boundary layer as a boundary condition (Berggren, Bernland and Noreland, J. Comput. Phys. 371,
2018): the thermal layer as a normal admittance, jk beta_t integral_walls p v dS, the viscous layer on the pressure's
tangential gradient, j (1 + j) dv / 2 integral_walls grad_t p . grad_t v dS (dv = sqrt(2 nu / w)). For a grazing plane
wave grad_t p . grad_t v -> k^2 p v and the two give Kirchhoff's beta. In a port's bore at a Helmholtz tuning the
tangential gradient is many times k p, and the viscous loss follows the flow there.  Each terminal is driven with unit outward
volume velocity in turn, giving the terminal impedance matrix Z (p_i averaged over terminal i) and the
pressure fields used for slices.

Losses (Tier 2 step 3, docs/engine/tier2_step3.md): the operator is affine in fixed matrices,

    A(f) = K - s M + sum_j theta_j(f) A_j,      s = k^2      (affine_terms)

  wall          thermal: theta = j k beta_t(f) on Mw (3D walls; 2.5D: h-weighted side walls) and 2 j k beta_t(f) on M0
                (2.5D top and bottom); viscous: theta = j (1 + j) dv(f) / 2 on Kw (the walls' tangential gradients) and
                twice that on K0 (2.5D top and bottom: the in-plane gradient); beta_t, dv ~ sqrt(f): not affine in s.
  stuffing      a region (or a part of one: its elements) as an equivalent fluid rho_e(f), K_e(f) (losses.Stuffing.fluid,
                the model Tier 1 uses), the weak form scaled by rho0:
                    integral (rho0 / rho_e) grad p . grad v - k^2 (rho0 c^2 / K_e) p v
                so theta = rho0 / rho_e - 1 on K_r and -s (rho0 c^2 / K_e - 1) on M_r (K_r, M_r: K and M assembled on the
                region's elements). The terminal right-hand side is unchanged: (1 / rho) dp/dn = -j w v_n, times rho0.
                A partial fill (Tier 1's "fill") is homogenised over the region (losses.homogenised_fluid: volume-
                weighted 1 / K, the compliance Tier 1 uses, exactly; rho0, the flow through the open part, as Tier 1).
  box loss QB   Tier 1's Y = j w C (1 - j / QB) with C real: the region's compliance factor c_r = rho0 c^2 / K_e (1
                without stuffing) becomes c_r - j Re(c_r) / QB, i.e. theta = -s (c_r - 1 - j Re(c_r) / QB) on M_r.
The wall term stays on the walls of a stuffed region (small there beside the stuffing's own loss).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla
from skfem import (Basis, BilinearForm, ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2, FacetBasis,
                   LinearForm, asm)
from skfem.helpers import dot, grad

from .medium import AIR, Air
from .meshing import MeshData, facet_mapping


NUDGE = 1e-5                     # relative frequency shift of the retry at an exactly singular factorisation
WEIGHT_INTORDER = 19             # facet quadrature of a weighted terminal (73 points per triangle): an Sd piston's w
                                 # jumps at its edge, which the facets do not follow; at degree 6 (12 points) its
                                 # integral w dS was off by up to 1.5 % at cells a, 0.5 % at a/3; at 19 by <= 0.2 %
LOSSLESS_BETA = 1e-12            # |wall admittance| below this at 1 kHz: lossless air, the operator real (tier2.lossless:
                                 # 1.3e-16; real air 7e-4)
VISCOUS_TANGENTIAL = True        # B-306, 2.12: the viscous layer on the walls' tangential gradient (off: both layers in
#                                  one normal admittance, Kirchhoff's beta for grazing plane waves, as before)


def _tangential(g, n):
    """The part of a gradient g along a wall: g - (g . n) n."""
    return g - dot(g, n) * n


class Interior:
    """weights: {terminal: w(x, n)} (x: (3, ...) points in m, n: the outward unit normal there) for a terminal whose
    normal velocity is not uniform, e.g. a rigid cone moving along its axis a: w = n_in . a = -n . a, so
    b_t = integral w phi dS and A_t = integral w dS (the projected area, = Sd); terminals not named have w = 1.
    regions: the lossy regions [{name, elements (element indices), stuffing (losses.Stuffing or None), fill (0-1),
    QB (or None)}] (module docstring); wall: the boundary-layer wall loss (default: on unless the air is lossless,
    tier2.lossless). With neither the operator is real (K - k^2 M)."""

    def __init__(self, md: MeshData, terminals: list[str], order: int = 1, depth=None, air: Air = AIR,
                 weights: dict | None = None, regions: list | None = None, wall: bool | None = None):
        m = md.mesh
        self.md, self.terminals, self.air = md, list(terminals), air
        self.dim = m.dim()
        if self.dim == 2:
            e = ElementTriP1() if order == 1 else ElementTriP2()
            if depth is None:
                raise ValueError("2.5D needs a depth function h(x, y)")
            hk = lambda w: depth(w.x[0], w.x[1])
        else:
            e = ElementTetP1() if order == 1 else ElementTetP2()
            hk = lambda w: 1.0 + 0 * w.x[0]
        ib = Basis(m, e, intorder=4)
        self.ib = ib
        self.K = asm(BilinearForm(lambda u, v, w: hk(w) * dot(grad(u), grad(v))), ib)
        self.M = asm(BilinearForm(lambda u, v, w: hk(w) * u * v), ib)
        self.M0 = asm(BilinearForm(lambda u, v, w: u * v), ib) if self.dim == 2 else None
        bf = m.boundary_facets()
        fmap = facet_mapping(m)                          # (None: straight; a curved mesh: a robust inverse map)
        term = np.concatenate([md.facets[t] for t in self.terminals])
        walls = np.setdiff1d(bf, term)
        wb = FacetBasis(m, e, facets=walls, intorder=4, mapping=fmap)
        self.Mw = asm(BilinearForm(lambda u, v, w: hk(w) * u * v), wb)
        self.wall = bool(abs(air.wall_admittance(1000.0)) >= LOSSLESS_BETA) if wall is None else bool(wall)
        self.Kw = self.K0 = None                          # the viscous layer's terms (module docstring), with wall loss
        self.tangential = bool(VISCOUS_TANGENTIAL)
        if self.wall and self.tangential:
            self.Kw = asm(BilinearForm(lambda u, v, w: hk(w) * dot(_tangential(grad(u), w.n),
                                                                   _tangential(grad(v), w.n))), wb)
            if self.dim == 2:
                self.K0 = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib)
        self.b, self.A = {}, {}
        weights = weights or {}
        for t in self.terminals:
            wt = weights.get(t)
            fb = FacetBasis(m, e, facets=md.facets[t], intorder=6 if wt is None else WEIGHT_INTORDER, mapping=fmap)
            if wt is None:
                self.b[t] = asm(LinearForm(lambda v, w: hk(w) * v), fb)
            else:
                self.b[t] = asm(LinearForm(lambda v, w, wt=wt: hk(w) * wt(w.x, w.n) * v), fb)
            self.A[t] = float(self.b[t].sum())                # (P1 / P2 partition of unity: the sum is integral w)
        self.V = float(asm(LinearForm(lambda v, w: hk(w) * v), ib).sum())
        self.regions = []                                 # [(entry, K_r, M_r)] of the lossy regions
        for rg in regions or ():
            el = np.asarray(rg.get("elements", ()), int)
            if not len(el) or (rg.get("stuffing") is None and not rg.get("QB")):
                continue
            rb = Basis(m, e, intorder=4, elements=el)
            self.regions.append((dict(rg), asm(BilinearForm(lambda u, v, w: hk(w) * dot(grad(u), grad(v))), rb),
                                 asm(BilinearForm(lambda u, v, w: hk(w) * u * v), rb)))
        self._terms = None

    @property
    def real(self) -> bool:
        """Lossless air (tier2.lossless: nu 1e-30, wall admittance ~1e-16) and no lossy region: the operator K - k^2 M
        is real symmetric to 16 digits and is built and factorised as float64 (2.5x faster, 0.6x the LU memory of
        complex; Z equal to 1e-12, test_v92); with losses (step 3) it is complex symmetric."""
        r = getattr(self, "_real", None)
        if r is None:
            r = self._real = not self.affine_terms()
        return r

    def affine_terms(self) -> list:
        """The loss terms [(label, A_j (sparse, real symmetric), theta_j(f) -> complex, vectorised over f)] of
        A(f) = K - s M + sum theta_j(f) A_j (module docstring); empty for the lossless operator."""
        if self._terms is not None:
            return self._terms
        a = self.air
        out = []
        if self.wall and not self.tangential:            # (VISCOUS_TANGENTIAL off: the formulation before B-306)
            out.append(("wall", self.Mw, lambda f, a=a: 1j * (2 * np.pi * np.asarray(f, float) / a.c)
                        * a.wall_admittance(np.asarray(f, float))))
            if self.dim == 2:
                out.append(("wall top/bottom", self.M0, lambda f, a=a: 2j * (2 * np.pi * np.asarray(f, float) / a.c)
                            * a.wall_admittance(np.asarray(f, float))))
        elif self.wall:
            out.append(("wall, thermal", self.Mw, lambda f, a=a: 1j * (2 * np.pi * np.asarray(f, float) / a.c)
                        * a.thermal_admittance(np.asarray(f, float))))
            out.append(("wall, viscous", self.Kw, lambda f, a=a: 0.5j * (1 + 1j) * a.viscous_layer(f)))
            if self.dim == 2:
                out.append(("wall top/bottom, thermal", self.M0, lambda f, a=a: 2j * (2 * np.pi * np.asarray(f, float)
                                                                                      / a.c)
                            * a.thermal_admittance(np.asarray(f, float))))
                out.append(("wall top/bottom, viscous", self.K0, lambda f, a=a: 1j * (1 + 1j) * a.viscous_layer(f)))
        for rg, Kr, Mr in self.regions:
            st, fill, QB = rg.get("stuffing"), float(rg.get("fill", 1.0)), rg.get("QB")
            name = rg.get("name", "region")
            if st is not None and fill > 0:
                from .losses import homogenised_fluid

                def fl(f, st=st, fill=fill):
                    fa = np.atleast_1d(np.asarray(f, float))
                    rho, K = homogenised_fluid(st, fill, fa, a)
                    return (rho, K) if np.ndim(f) else (rho[0], K[0])
                if fill >= 1.0:                           # (a partial fill keeps rho0: no density term)
                    out.append((f"{name}: stuffing (density)", Kr, lambda f, fl=fl: a.rho / fl(f)[0] - 1))
            else:
                fl = None

            def mc(f, fl=fl, QB=QB):
                s = (2 * np.pi * np.asarray(f, float) / a.c) ** 2
                c = a.rho * a.c ** 2 / fl(f)[1] if fl is not None else 1.0 + 0j * s
                d = c - 1
                if QB:
                    d = d - 1j * np.real(c) / float(QB)
                return -s * d
            out.append((f"{name}: " + ("stuffing (compliance)" + (", QB" if QB else "") if fl is not None else "QB"),
                        Mr, mc))
        self._terms = out
        return out

    def operator(self, f):
        a = self.air
        w = 2 * np.pi * f
        k = w / a.c
        if self.real:
            return (self.K - k ** 2 * self.M).astype(float)
        A = self.K - k ** 2 * self.M
        for _lab, Aj, th in self.affine_terms():
            A = A + complex(th(f)) * Aj
        return A

    def coefs(self, f) -> list:
        """The coefficients of A(f) = K - s M + sum theta_j A_j over [K, M, A_j ...] (real: [1, -s])."""
        s = (2 * np.pi * f / self.air.c) ** 2
        if self.real:
            return [1.0, -s]
        return [1.0, -s] + [complex(th(f)) for _lab, _Aj, th in self.affine_terms()]

    def _shifted(self):
        """The PARDISO operator of this mesh and kind (sparse_solve.Shifted: the analysis once, reused at every f)."""
        from .sparse_solve import Shifted
        ops = self.__dict__.setdefault("_ops", {})
        key = bool(self.real)
        if key not in ops:
            mats = [self.K, self.M] + ([] if key else [Aj for _lab, Aj, _th in self.affine_terms()])
            ops[key] = Shifted(mats, key)
        return ops[key]

    def factor(self, f):
        """The factorisation of A(f): PARDISO (sparse_solve: real symmetric for the lossless operator, complex
        symmetric with losses; the analysis reused across frequencies), else SuperLU (MKL not loaded, PARDISO failed,
        or perturbed pivots at a near-singular f: SuperLU then raises RuntimeError when exactly singular, as before).
        self.solves counts the factorisations by solver; self.solver_note says why PARDISO stopped, if it did."""
        from . import sparse_solve as SS
        counts = self.__dict__.setdefault("solves", {})
        if SS.pardiso() is not None and not getattr(self, "solver_note", ""):
            try:
                lu = self._shifted().factor(self.coefs(f))
                counts[SS.PARDISO] = counts.get(SS.PARDISO, 0) + 1
                return lu
            except SS.PerturbedPivots:
                counts["perturbed"] = counts.get("perturbed", 0) + 1
            except SS.PardisoFailed as ex:
                self.solver_note = str(ex)
        lu = SS.SuperLUFactor(self.operator(f), self.real)
        counts[SS.SUPERLU] = counts.get(SS.SUPERLU, 0) + 1
        return lu

    @property
    def solver(self) -> str:
        """The solver of the factorisations so far: "PARDISO", "SuperLU" or "PARDISO, SuperLU at 2" (the
        factorisations SuperLU took over); before the first, the one this process would use."""
        from . import sparse_solve as SS
        c = getattr(self, "solves", None) or {}
        if not c:
            return SS.solver_name() if not getattr(self, "solver_note", "") else SS.SUPERLU
        if c.get(SS.PARDISO) and c.get(SS.SUPERLU):
            return f"{SS.PARDISO}, {SS.SUPERLU} at {c[SS.SUPERLU]}"
        return SS.PARDISO if c.get(SS.PARDISO) else SS.SUPERLU

    def factor_info(self, f) -> dict:
        """One factorisation at f, timed: {seconds (the factorisation a frequency costs), analysis_s (PARDISO's
        ordering and symbolic factorisation when this call did it: once per mesh), bytes (the factor: values and
        indices), peak (the solver's peak memory: PARDISO's report; SuperLU: 0, none), solver}."""
        import time
        t0 = time.perf_counter()
        lu = self.factor(f)
        t = time.perf_counter() - t0
        a = float(getattr(lu, "analysis", 0.0))
        return dict(seconds=max(t - a, 0.0), analysis_s=a, bytes=int(lu.bytes), peak=int(lu.peak), solver=lu.solver)

    def factor_stats(self, f) -> tuple[float, int]:
        """(seconds, bytes) of one factorisation at f: the measured cost per frequency and the factor's memory (float64
        values of a lossless run, complex128 otherwise, plus int32 indices)."""
        r = self.factor_info(f)
        return r["seconds"], r["bytes"]

    def rhs(self) -> np.ndarray:
        """(ndof, k) the terminal right-hand sides b_t / A_t (real): P = -j w rho (K - k^2 M)^-1 of them."""
        return np.column_stack([self.b[t] / self.A[t] for t in self.terminals])

    def factor_nudged(self, f, nudge: float = NUDGE):
        """(lu, f used): the factorisation at f, or at f (1 + nudge) when it is exactly singular (a closed-cavity mode
        hit exactly; SuperLU RuntimeError; PARDISO's perturbed pivots go to SuperLU first, fem.Interior.factor)."""
        try:
            return self.factor(f), float(f)
        except RuntimeError:
            if not nudge:
                raise
            fu = float(f) * (1 + nudge)
            return self.factor(fu), fu

    def solve(self, f, keep: bool = False, nudge: float = NUDGE, with_f: bool = False):
        """Z (k, k) at f, (Z, P) with keep. At a closed-cavity eigenfrequency the factorisation can be exactly
        singular (SuperLU RuntimeError): it is retried once at f (1 + nudge), where Z is finite (a true pole of Z; Y =
        Z^-1 stays finite). self.f_used is the frequency solved; with_f appends it to the return value. Lossless: the
        real factorisation of K - k^2 M with the real right-hand sides, P = -j w rho x (complex, as before)."""
        lu, fu = self.factor_nudged(f, nudge)
        self.f_used = fu
        w = 2 * np.pi * fu
        if self.real:
            X = lu.solve(self.rhs())
            P = -1j * w * self.air.rho * X
        else:
            R = np.column_stack([-1j * w * self.air.rho * self.b[t] / self.A[t] for t in self.terminals])
            P = lu.solve(R)
        Z = np.array([[self.b[ti] @ P[:, j] / self.A[ti] for j in range(len(self.terminals))] for ti in self.terminals])
        out = (Z, P) if keep else (Z,)
        if with_f:
            out = out + (fu,)
        return out if len(out) > 1 else out[0]

    def eigenfrequencies(self, n: int = 14):
        """Closed-cavity (all terminals rigid) eigenfrequencies in Hz, lowest first (includes the 0 Hz mode)."""
        sig = -(2 * np.pi * 5 / self.air.c) ** 2
        lam, _ = spla.eigsh(self.K.tocsc(), k=n, M=self.M.tocsc(), sigma=sig, which="LM")
        return np.sqrt(np.clip(np.sort(lam), 0, None)) * self.air.c / (2 * np.pi)
