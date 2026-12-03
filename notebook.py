# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.20",
#     "numpy>=1.26",
#     "matplotlib>=3.8",
# ]
# ///
"""Rare Earth Separation Lab: a marimo notebook.

Pages: 1 Project Background, 2 Technical Background, 3 Interactive lab, 4 Python code,
5 Attribution, 6 AI critique. Only marimo, numpy and matplotlib are used so the notebook runs
unchanged in molab and in a WebAssembly (Pyodide) export.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Rare Earth Separation Lab")


# ----------------------------------------------------------------------------
# Imports and page navigation
# ----------------------------------------------------------------------------
@app.cell(hide_code=True)
def _():
    import inspect
    import linecache
    import textwrap

    import marimo as mo
    import numpy as np
    from matplotlib.figure import Figure

    return Figure, inspect, linecache, mo, np, textwrap


@app.cell(hide_code=True)
def _(mo):
    # The seven pages, in order. The tab bar is created once in its own cell so
    # that the selected page survives every re-run of the lab cells.
    PAGES = [
        "1 · Project Background",
        "2 · Technical Background",
        "3 · Interactive lab",
        "4 · Python code",
        "5 · Attribution",
        "6 · AI critique",
        "7 · Video Presentation",
    ]
    nav = mo.ui.tabs({_p: "" for _p in PAGES}, value=PAGES[0])
    return PAGES, nav


@app.cell(hide_code=True)
def _(mo, nav):
    mo.vstack(
        [
            mo.md(
                "# Rare Earth Separation Lab\n"
                "Solvent extraction of La, Ce, Pr, Nd, Sm and Y with PC88A / D2EHPA: "
                "equilibrium, staging, cascades, mixer-settler dynamics and PI control. "
                "*Choose a page:*"
            ),
            nav,
        ]
    )
    return


# ============================================================================
# CODE CELLS (shown in full on page 4)
# ============================================================================
@app.cell
def _(np):
    # ---------------------------------------------------------------- chemistry
    # Cation exchange with a dimeric acidic extractant (PC88A or D2EHPA):
    #     M3+ + 3 (HA)2  <=>  M(HA2)3 + 3 H+
    # gives  log10 D = idx + 3 (pH - 2.0) + 3 log10(C / 0.5)
    # where idx is log10 D of the element at pH 2.0 and C = 0.5 mol/L,
    # expressed relative to Nd (idx_Nd = 0).

    ELEMENTS = ["La", "Ce", "Pr", "Nd", "Sm", "Y"]  # order of extraction

    IDX = {
        "La": -1.0792,  # log10(1/12):  Ce/La = 4  (US 10,227,676)
        "Ce": -0.4771,  # log10(1/3):   Pr/Ce = 2  (US 10,227,676)
        "Pr": -0.1761,  # log10(1/1.5): Nd/Pr = 1.5 (US 10,227,676)
        "Nd": 0.0,      # reference element
        "Sm": +0.8451,  # log10(7):     Sm/Nd = 7, TEACHING ESTIMATE
        "Y": +2.4472,   # log10(280):   Y/Sm = 40, TEACHING ESTIMATE
    }
    IDX_SOURCE = {
        "Ce/La": "US 10,227,676",
        "Pr/Ce": "US 10,227,676",
        "Nd/Pr": "US 10,227,676",
        "Sm/Nd": "teaching estimate",
        "Y/Sm": "teaching estimate",
    }
    PH_REF = 2.0      # reference pH of the idx values
    C_REF = 0.5       # reference extractant concentration, mol/L (as HA)
    CE4_SHIFT = 4.0   # illustrative: Ce(IV) is extracted ~10^4 times more strongly

    def log10_D(el, pH, C=C_REF, ce4=False):
        """log10 of the distribution ratio D = [M]org / [M]aq."""
        value = IDX[el] + 3.0 * (np.asarray(pH, float) - PH_REF) + 3.0 * np.log10(C / C_REF)
        if ce4 and el == "Ce":
            value = value + CE4_SHIFT  # Ce oxidised to Ce(IV): extracted far earlier
        return value

    def distribution_ratio(el, pH, C=C_REF, ce4=False):
        """Distribution ratio D (dimensionless)."""
        return 10.0 ** log10_D(el, pH, C, ce4)

    def pH50(el, C=C_REF, ce4=False):
        """pH at which D = 1 (50 % extraction at O/A = 1)."""
        shift = CE4_SHIFT if (ce4 and el == "Ce") else 0.0
        return PH_REF - (IDX[el] + shift) / 3.0 - np.log10(C / C_REF)

    def percent_extracted(D, OA=1.0):
        """One equilibrium stage: %E = 100 E / (1 + E), extraction factor E = D * O/A."""
        E = np.asarray(D, float) * OA
        return 100.0 * E / (1.0 + E)

    def separation_factor(heavy, light, ce4=False):
        """beta = D_heavy / D_light (independent of pH and C in this model)."""
        return float(distribution_ratio(heavy, PH_REF, ce4=ce4) / distribution_ratio(light, PH_REF, ce4=ce4))

    def adjacent_factors(ce4=False):
        """Separation factors of neighbours in the extraction order."""
        return [(f"{h}/{l}", separation_factor(h, l, ce4)) for l, h in zip(ELEMENTS[:-1], ELEMENTS[1:])]

    def fenske_nmin(beta, purity=0.999):
        """Minimum stages at total reflux for `purity` in both products.
        With purity 0.999 this is ln(999^2) / ln(beta)."""
        b = max(beta, 1.0 / beta)  # an inverted pair separates just as well
        if b <= 1.0 + 1e-12:
            return float("inf")
        ratio = purity / (1.0 - purity)
        return float(np.log(ratio * ratio) / np.log(b))

    return (
        CE4_SHIFT,
        C_REF,
        ELEMENTS,
        IDX,
        IDX_SOURCE,
        PH_REF,
        adjacent_factors,
        distribution_ratio,
        fenske_nmin,
        log10_D,
        pH50,
        percent_extracted,
        separation_factor,
    )


@app.cell
def _(np):
    # ------------------------------------------- Kremser and McCabe-Thiele
    def kremser_raffinate_fraction(E, N):
        """Fraction of the feed left in the raffinate after N ideal
        counter-current stages: (E - 1) / (E^(N+1) - 1); 1/(N+1) when E = 1."""
        E = np.asarray(E, float)
        N = np.asarray(N, float)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            phi = np.where(
                np.abs(E - 1.0) < 1e-9,
                1.0 / (N + 1.0),
                (E - 1.0) / (E ** (N + 1.0) - 1.0),
            )
        return phi

    def kremser_recovery(E, N):
        """Extracted fraction 1 - phi."""
        return 1.0 - kremser_raffinate_fraction(E, N)

    def kremser_ceiling(E):
        """Recovery with infinitely many stages: E if E < 1, otherwise 1."""
        return np.minimum(np.asarray(E, float), 1.0)

    def isotherm(x, D, Q):
        """Loading-limited isotherm y = D x / (1 + D x / Q), Q = C/6."""
        return D * x / (1.0 + D * x / Q)

    def mccabe_thiele(xF, D, OA, n, Q, tol=1e-12):
        """Counter-current extraction with fresh solvent, n ideal stages.

        Stages are numbered i = 1..n from the raffinate end (as everywhere in
        this notebook): fresh solvent enters stage 1, the feed enters stage n.
        Stage i has (x_i, y_i) on the isotherm. A balance around stages 1..i gives
        the operating line  O y_i = A (x_{i+1} - x_1),  i.e.  x_{i+1} = x_1 + (O/A) y_i.
        Guess the raffinate x_1, step up to x_{n+1}, and bisect on x_1 until
        x_{n+1} = xF.  Returns (x_1, [x_1, ..., x_{n+1}], [y_1, ..., y_n])."""

        def march(x1):
            xs, ys, x = [x1], [], x1
            for _ in range(n):
                y = isotherm(x, D, Q)          # stage i at equilibrium
                ys.append(y)
                x = x1 + OA * y                # operating line -> x_{i+1}
                xs.append(x)
            return x, xs, ys

        lo, hi = 0.0, xF
        for _ in range(200):  # x_{n+1} rises monotonically with x_1
            mid = 0.5 * (lo + hi)
            if march(mid)[0] > xF:
                hi = mid
            else:
                lo = mid
            if hi - lo < tol * max(xF, 1e-30):
                break
        xN = 0.5 * (lo + hi)
        _, xs, ys = march(xN)
        return xN, xs, ys

    return (
        isotherm,
        kremser_ceiling,
        kremser_raffinate_fraction,
        kremser_recovery,
        mccabe_thiele,
    )


@app.cell
def _(C_REF, distribution_ratio, np):
    # ------------------------------------------- steady extraction/scrub cascade
    # Cascade-extraction notation: n extraction stages and m scrub stages
    # (code: n_ext = n, n_scr = m), indexed i = 1..n+m from the raffinate end.
    # Fresh solvent S enters stage 1 and leaves loaded from stage n+m (heavy
    # product = extract). Scrub W enters stage n+m and the aqueous phase leaves
    # from stage 1 (light product = raffinate). The feed F enters stage n, so the
    # aqueous flow is W + F in stages 1..n and W in stages n+1..n+m.
    # Flows are per unit feed when F = 1.

    PAIR_DEFAULTS = {  # S, W, pH_ext, pH_scr, n_ext, n_scr
        "Pr|Nd": dict(S=2.9, W=0.45, pH_ext=1.9, pH_scr=1.8, n_ext=10, n_scr=10),
        "La|Ce": dict(S=2.9, W=0.55, pH_ext=2.2, pH_scr=2.0, n_ext=4, n_scr=4),
        "Ce|Pr": dict(S=2.9, W=0.55, pH_ext=2.0, pH_scr=1.9, n_ext=8, n_scr=8),
        "La|Nd": dict(S=2.9, W=0.75, pH_ext=2.2, pH_scr=1.9, n_ext=4, n_scr=4),
        "Nd|Sm": dict(S=2.9, W=1.4, pH_ext=1.9, pH_scr=1.7, n_ext=3, n_scr=3),
        "Sm|Y": dict(S=2.9, W=0.95, pH_ext=1.6, pH_scr=1.1, n_ext=3, n_scr=3),
    }
    CF_DEFAULT = 100.0  # total feed concentration, mmol/L (a modelling choice)

    def thomas_solve(a, b, c, d):
        """Tridiagonal solve: a = sub-, b = main-, c = super-diagonal."""
        n = len(b)
        cp, dp = np.zeros(n), np.zeros(n)
        cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
        for i in range(1, n):
            m = b[i] - a[i] * cp[i - 1]
            cp[i] = c[i] / m if i < n - 1 else 0.0
            dp[i] = (d[i] - a[i] * dp[i - 1]) / m
        x = np.zeros(n)
        x[-1] = dp[-1]
        for i in range(n - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i + 1]
        return x

    def cascade_flows(n_ext, n_scr, W, F=1.0):
        """Aqueous flow leaving each stage: W+F up to the feed stage, W after."""
        N = n_ext + n_scr
        L = np.array([W + F if n <= n_ext else W for n in range(1, N + 1)], float)
        return N, L

    def cascade_steady(pair, n_ext, n_scr, S, W, pH_ext, pH_scr, F=1.0,
                       cF=CF_DEFAULT, frac_heavy=0.5, C=C_REF, loading="dilute",
                       beta_scale=1.0, omega=0.5, tol=1e-10, max_iter=5000):
        """Ideal-stage steady state. For each element and stage i = 1..n+m:
           S D(i-1) x(i-1) - (S D(i) + L(i)) x(i) + L(i+1) x(i+1) = -F cF [i = n]
        which is tridiagonal, one system per element.

        loading = "dilute":      D is constant (the dilute limit); the elements do not
                                 interact. Valid only while the organic is far from full.
        loading = "competitive": both elements share the loading capacity Q = C/6,
                                 y_k = D_k x_k / (1 + sum_j D_j x_j / Q)  (the McCabe-Thiele
                                 isotherm extended to two elements). Solved by damped
                                 successive substitution on the stage loading factor
                                 theta_i = 1/(1 + sum_j D_j x_j / Q); each pass is the same
                                 tridiagonal solve with D_eff = D theta, so every pass
                                 conserves mass exactly.
        beta_scale multiplies D of the heavy element (a separation-factor sensitivity knob)."""
        light, heavy = pair.split("|")
        N, L = cascade_flows(n_ext, n_scr, W, F)
        pH = np.array([pH_ext if n <= n_ext else pH_scr for n in range(1, N + 1)])
        f = n_ext - 1                     # 0-based feed stage
        Q = 1000.0 * C / 6.0              # loading capacity, mmol/L
        D0 = {light: distribution_ratio(light, pH, C),
              heavy: distribution_ratio(heavy, pH, C) * beta_scale}
        theta = np.ones(N)                # loading factor per stage (1 = unloaded)
        it = 0
        for it in range(1, max_iter + 1):
            xs = {}
            for el, frac in ((light, 1.0 - frac_heavy), (heavy, frac_heavy)):
                D = D0[el] * theta
                a, b, c, d = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
                for i in range(N):
                    b[i] = -(S * D[i] + L[i])
                    if i > 0:
                        a[i] = S * D[i - 1]   # organic arriving from stage i-1
                    if i < N - 1:
                        c[i] = L[i + 1]       # aqueous arriving from stage i+1
                d[f] = -F * cF * frac
                xs[el] = thomas_solve(a, b, c, d)
            if loading == "dilute":
                break
            new = 1.0 / (1.0 + (D0[light] * xs[light] + D0[heavy] * xs[heavy]) / Q)
            err = float(np.max(np.abs(new - theta)))
            theta = (1.0 - omega) * theta + omega * new
            if err < tol:
                break
        out = {"N": N, "L": L, "pH": pH, "Q": Q, "light": light, "heavy": heavy,
               "n_ext": n_ext, "S": S, "loading": loading, "iterations": it,
               "theta_min": float(theta.min()), "beta_scale": beta_scale}
        for el, frac in ((light, 1.0 - frac_heavy), (heavy, frac_heavy)):
            D = D0[el] * theta            # effective D (equals D0 in the dilute model)
            x = xs[el]
            out[el] = {"x": x, "y": D * x, "D": D, "D0": D0[el],
                       "raff": L[0] * x[0],             # leaves stage 1 in the aqueous
                       "ext": S * D[-1] * x[-1],        # leaves stage n+m in the organic
                       "feed": F * cF * frac}
        rl, rh = out[light]["raff"], out[heavy]["raff"]
        el_, eh = out[light]["ext"], out[heavy]["ext"]
        out["raff_purity"] = 100.0 * rl / (rl + rh)    # light element in raffinate
        out["ext_purity"] = 100.0 * eh / (el_ + eh)    # heavy element in extract
        out["rec_light"] = 100.0 * rl / out[light]["feed"]
        out["rec_heavy"] = 100.0 * eh / out[heavy]["feed"]
        out["balance_error"] = abs(rl + rh + el_ + eh - F * cF) / (F * cF)
        out["peak_loading"] = float(np.max(out[light]["y"] + out[heavy]["y"]))
        out["loading_ok"] = out["peak_loading"] <= Q   # validity check (dilute model)
        return out

    def cascade_operating_lines(cas, el, S, W, F=1.0):
        """McCabe-Thiele construction for one element of a solved cascade.

        Extraction section (balance around stages 1..i, i = 0..n-1):
            S y_i = (W + F) (x_{i+1} - x_1)        ->  y = ((W+F)/S) (x - x_1)
        Scrub section (balance around stages i..n+m, i = n+1..n+m+1):
            S y_{i-1} = W x_i + S y_{n+m}          ->  y = (W/S) x + y_{n+m}
        The lines cross at x = c_F (the feed line). Returns the line parameters,
        the staircase through the stage points, and the largest balance residual."""
        x, y, D = cas[el]["x"], cas[el]["y"], cas[el]["D0"]   # D0: dilute-limit equilibrium lines
        n, N = cas["n_ext"], cas["N"]
        x1, yP, cF = x[0], y[-1], cas[el]["feed"] / F
        ext_slope, scr_slope = (W + F) / S, W / S
        # residuals of both operating-line equations at every stage pair
        res_e = [S * y[i - 1] - (W + F) * (x[i] - x1) for i in range(1, n)]
        res_s = [S * y[i - 2] - (W * x[i - 1] + S * yP) for i in range(n + 1, N + 1)]
        # staircase: (x_1, 0) -> (x_1, y_1) -> (x_2, y_1) -> (x_2, y_2) -> ... -> (0, y_{n+m})
        sx, sy = [x1, x1], [0.0, y[0]]
        for i in range(1, N):
            sx += [x[i], x[i]]
            sy += [y[i - 1], y[i]]
        sx.append(0.0)
        sy.append(yP)
        return dict(x1=x1, yP=yP, cF=cF, ext_slope=ext_slope, scr_slope=scr_slope,
                    x_cross=((W + F) * x1 + S * yP) / F, D_ext=D[0], D_scr=D[-1],
                    stair_x=np.array(sx), stair_y=np.array(sy), x=x, y=y, n=n, N=N,
                    residual=float(max(abs(r) for r in res_e + res_s)))

    return (
        CF_DEFAULT,
        PAIR_DEFAULTS,
        cascade_flows,
        cascade_operating_lines,
        cascade_steady,
        thomas_solve,
    )


@app.cell
def _(np):
    # ------------------------------------------------------ banded linear solver
    # Matrices are stored as ab[batch, i, KL + j - i] = A[i, j], i.e. one row per
    # equation and one column per diagonal. The dynamic model has its non-zeros
    # within 6 diagonals of the main one, so a half-bandwidth of 6 is used.
    # LU without pivoting is safe here: the matrices are diagonally dominant
    # M-matrices (outflow + transfer >= inflow terms in every column).
    KL = KU = 6

    def band_lu(ab, kl=KL, ku=KU):
        """In-place-style banded LU (Doolittle), batched over the first axis."""
        ab = ab.copy()
        n = ab.shape[1]
        for k in range(n):
            pivot = ab[:, k, kl]
            rows = np.arange(k + 1, min(n, k + kl + 1))
            if rows.size == 0:
                break
            lcol = kl + k - rows                       # column of A[r, k] in band storage
            mult = ab[:, rows, lcol] / pivot[:, None]
            ab[:, rows, lcol] = mult                   # store L below the diagonal
            width = min(ku, n - 1 - k)
            if width > 0:
                urow = ab[:, k, kl + 1: kl + 1 + width]   # U[k, k+1 .. k+width]
                cols = (kl + k - rows + 1)[:, None] + np.arange(width)[None, :]
                ab[:, rows[:, None], cols] -= mult[:, :, None] * urow[:, None, :]
        return ab

    def band_solve(lu, rhs, kl=KL, ku=KU):
        """Forward then back substitution with the factors from band_lu."""
        n = lu.shape[1]
        x = np.array(rhs, float, copy=True)
        for i in range(1, n):
            k0 = max(0, i - kl)
            x[:, i] -= np.einsum("bj,bj->b", lu[:, i, kl + k0 - i: kl], x[:, k0:i])
        for i in range(n - 1, -1, -1):
            k1 = min(n, i + ku + 1)
            if k1 > i + 1:
                x[:, i] -= np.einsum("bj,bj->b", lu[:, i, kl + 1: kl + k1 - i], x[:, i + 1:k1])
            x[:, i] /= lu[:, i, kl]
        return x

    def band_to_dense(ab, kl=KL, ku=KU):
        """Expand band storage to dense matrices (used only by the tests)."""
        B, n, _ = ab.shape
        A = np.zeros((B, n, n))
        for i in range(n):
            for j in range(max(0, i - kl), min(n, i + ku + 1)):
                A[:, i, j] = ab[:, i, kl + j - i]
        return A

    return KL, KU, band_lu, band_solve, band_to_dense


@app.cell
def _(CF_DEFAULT, C_REF, KL, KU, band_lu, band_solve, distribution_ratio, np):
    # ---------------------------------------------- mixer-settler dynamics
    # Each stage = perfectly mixed mixer (states xm, ym) followed by a lumped
    # settler (states xs, ys). Unknowns per element are ordered
    # [xm1, ym1, xs1, ys1, xm2, ...] (xm, ym = mixer; xs, ys = settler), so mixer i
    # couples to settler i+1 (offset +6) and settler i-1 (offset -2): half-width 6.
    # Stage count N = n + m (n_ext extraction + n_scr scrub stages).
    # Units: flows L/min, volumes L, concentrations mmol/L, time min.

    def make_plant(pair, n_ext, n_scr, S, W, pH_ext, pH_scr, F=1.0, V_mix=8.0,
                   V_set=40.0, tau_mt=0.2, cF=CF_DEFAULT, frac_heavy=0.5, C=C_REF):
        """Collect plant data; phase volumes split by the NOMINAL flow ratio."""
        light, heavy = pair.split("|")
        N = n_ext + n_scr
        L = np.array([W + F if n <= n_ext else W for n in range(1, N + 1)], float)
        return dict(
            pair=pair, light=light, heavy=heavy, N=N, n_ext=n_ext, n_scr=n_scr,
            S=S, W=W, F=F, pH_ext=pH_ext, pH_scr=pH_scr, V_mix=V_mix, V_set=V_set,
            tau_mt=tau_mt, cF=cF, frac_heavy=frac_heavy, C=C,
            phi_o=S / (S + L),                         # organic volume fraction
            tau_mix=V_mix / (S + L),                   # tau = V / (S + L_n)
            tau_set=V_set / (S + L),
            eta=(V_mix / (S + L)) / (V_mix / (S + L) + tau_mt),  # approach to equilibrium
            holdup=N * (V_mix + V_set),
        )

    def assemble(plant, S=None, W=None, F=None, frac_heavy=None, dpH_ext=0.0):
        """Build  M du/dt = -A u + b  for both elements (batch axis 0).
        Optional arguments override the nominal flows/feed/pH (disturbances)."""
        p = plant
        S = p["S"] if S is None else S
        W = p["W"] if W is None else W
        F = p["F"] if F is None else F
        fh = p["frac_heavy"] if frac_heavy is None else frac_heavy
        N, n_ext = p["N"], p["n_ext"]
        L = np.array([W + F if n <= n_ext else W for n in range(1, N + 1)], float)
        pH = np.array([p["pH_ext"] + dpH_ext if n <= n_ext else p["pH_scr"]
                       for n in range(1, N + 1)])
        n = 4 * N
        ab = np.zeros((2, n, KL + KU + 1))
        b = np.zeros((2, n))
        m = np.zeros(n)

        def put(e, i, j, v):
            ab[e, i, KL + j - i] += v

        for e, (el, frac) in enumerate(((p["light"], 1 - fh), (p["heavy"], fh))):
            D = distribution_ratio(el, pH, p["C"])
            for s in range(N):
                xm, ym, xs, ys = 4 * s, 4 * s + 1, 4 * s + 2, 4 * s + 3
                Vmo = p["V_mix"] * p["phi_o"][s]          # organic volume in mixer
                k = Vmo / p["tau_mt"]                       # transfer: k (D xm - ym)
                # mixer aqueous: in from settler s+1 (+ feed), out L_s, transfer out
                put(e, xm, xm, L[s] + k * D[s])
                put(e, xm, ym, -k)
                if s < N - 1:
                    put(e, xm, 4 * (s + 1) + 2, -L[s + 1])
                if s == n_ext - 1:
                    b[e, xm] = F * p["cF"] * frac
                # mixer organic: in from settler s-1, out S, transfer in
                put(e, ym, ym, S + k)
                put(e, ym, xm, -k * D[s])
                if s > 0:
                    put(e, ym, 4 * (s - 1) + 3, -S)
                # settler phases: plug-free lumped holdups, no further transfer
                put(e, xs, xs, L[s])
                put(e, xs, xm, -L[s])
                put(e, ys, ys, S)
                put(e, ys, ym, -S)
                m[xm] = p["V_mix"] * (1 - p["phi_o"][s])
                m[ym] = Vmo
                m[xs] = p["V_set"] * (1 - p["phi_o"][s])
                m[ys] = p["V_set"] * p["phi_o"][s]
        return ab, b, m, L, S

    def implicit_euler_step(ab, b, m, u, dt):
        """(M/dt + A) u_new = M/dt u + b.  A huge dt returns the steady state."""
        A = ab.copy()
        A[:, :, KL] += m / dt
        return band_solve(band_lu(A), b + (m / dt) * u)

    def product_flows(u, L1, S):
        """Metal flows (mmol/min) of raffinate (settler 1 aqueous) and extract
        (settler N organic), per element."""
        return L1 * u[:, 2], S * u[:, -1]

    def steady_state(plant, **overrides):
        ab, b, m, L, S = assemble(plant, **overrides)
        return implicit_euler_step(ab, b, m, np.zeros_like(b), 1e12)

    def efficiency_sweep(plant, tau_mt_values):
        """Steady product purities (raffinate light %, extract heavy %) for a range
        of mass-transfer times: slower transfer -> lower stage efficiency."""
        _, _, _, L, S = assemble(plant)
        rows = []
        for tmt in tau_mt_values:
            u = steady_state(dict(plant, tau_mt=float(tmt)))
            r, e = product_flows(u, L[0], S)
            rows.append((100 * r[0] / r.sum(), 100 * e[1] / e.sum()))
        return np.array(rows)

    def simulate_startup(plant, t_end=None, nsteps=1440, snap_hours=(2, 6, 12, 24), frame_every=15):
        """Start from metal-free phases; feed switched on at t = 0.
        Purities are masked until each product carries 5 % of its steady flow.
        Settling time: last time either purity is outside +/-1 point of steady.
        Stage profiles are stored at the times in `snap_hours`, and the full state
        every `frame_every` steps (for the P&ID animation)."""
        if t_end is None:
            t_end = float(np.clip(3.0 * plant["holdup"] / plant["F"], 48 * 60.0, 240 * 60.0))
        dt = t_end / nsteps
        ab, b, m, L, S = assemble(plant)
        A = ab.copy()
        A[:, :, KL] += m / dt
        lu = band_lu(A)                       # constant matrix: factor once
        u_ss = steady_state(plant)
        r_ss, e_ss = product_flows(u_ss, L[0], S)
        pr_ss, pe_ss = 100 * r_ss[0] / r_ss.sum(), 100 * e_ss[1] / e_ss.sum()
        t = np.arange(nsteps + 1) * dt
        pr = np.full(nsteps + 1, np.nan)
        pe = np.full(nsteps + 1, np.nan)
        snap_steps = {int(round(h * 60 / dt)): h for h in snap_hours if h * 60 <= t_end}
        snaps = {}
        u = np.zeros_like(b)
        frames, frame_k = [u.copy()], [0]
        for k in range(1, nsteps + 1):
            u = band_solve(lu, b + (m / dt) * u)
            if k % frame_every == 0:
                frames.append(u.copy())
                frame_k.append(k)
            if k in snap_steps:
                snaps[snap_steps[k]] = u.copy()
            r, e = product_flows(u, L[0], S)
            if r.sum() >= 0.05 * r_ss.sum():
                pr[k] = 100 * r[0] / r.sum()
            if e.sum() >= 0.05 * e_ss.sum():
                pe[k] = 100 * e[1] / e.sum()
        bad = ~np.isfinite(pr) | ~np.isfinite(pe) | (np.abs(pr - pr_ss) > 1) | (np.abs(pe - pe_ss) > 1)
        idx = np.nonzero(bad)[0]
        if idx.size == 0:
            t_settle = 0.0
        elif idx[-1] == nsteps:
            t_settle = float("nan")           # not settled within the horizon
        else:
            t_settle = float(t[idx[-1] + 1])
        return dict(t=t, pr=pr, pe=pe, pr_ss=pr_ss, pe_ss=pe_ss, t_settle=t_settle,
                    u_ss=u_ss, snaps=snaps, frames=np.array(frames), frame_k=np.array(frame_k))

    return (
        assemble,
        efficiency_sweep,
        implicit_euler_step,
        make_plant,
        product_flows,
        simulate_startup,
        steady_state,
    )


@app.cell
def _(
    H_FEED,
    KL,
    PH_D_RANGE,
    assemble,
    band_lu,
    band_solve,
    inner_advance,
    inner_init,
    np,
    steady_state,
):
    # --------------------------------------------------------------- PI control
    # Controlled variable: heavy-element share (%) in the raffinate, seen through
    # an analyzer dead time. Manipulated variable: solvent flow S, limited to
    # +/-50 % of nominal. Direct-acting PI (output rises when the CV rises, because the
    # process gain is negative) with conditional-integration anti-windup.

    DISTURBANCES = {
        "Feed flow +20%": dict(F=1.2),
        "Feed composition 50:50 → 60:40 heavy:light": dict(frac_heavy=0.6),
        "Extraction pH −0.05": dict(dpH_ext=-0.05),
        "Scrub flow −20%": dict(W=0.8),
        "Solvent supply pressure −15% (inner-loop upset)": dict(supply=0.85),
        "Feed acidity +50%": dict(acid_factor=1.5),
        "Feed acidity −80% (needs acid: crosses the split)": dict(acid_factor=0.2),
    }

    def heavy_share_raffinate(u, L1):
        r = L1 * u[:, 2]
        return 100.0 * r[1] / r.sum()

    def process_gain(plant, rel=0.05):
        """Kp = d(CV)/dS from a +/-5 % steady-state perturbation of S
        (percentage points per L/min)."""
        cv = []
        for f in (1 + rel, 1 - rel):
            ab, b, m, L, S = assemble(plant, S=plant["S"] * f)
            cv.append(heavy_share_raffinate(steady_state(plant, S=plant["S"] * f), L[0]))
        return (cv[0] - cv[1]) / (2 * rel * plant["S"])

    def disturbance_overrides(plant, name):
        """Assemble() overrides for a disturbance (supply and acidity are handled
        by the inner loops, not by assemble)."""
        d = DISTURBANCES[name]
        kw = {}
        if "F" in d:
            kw["F"] = plant["F"] * d["F"]
        if "W" in d:
            kw["W"] = plant["W"] * d["W"]
        if "frac_heavy" in d:
            kw["frac_heavy"] = d["frac_heavy"]
        if "dpH_ext" in d:
            kw["dpH_ext"] = d["dpH_ext"]
        return kw

    def step_test(plant, rel=0.05, t_end=None, nsteps=None):
        """Open-loop step of the solvent flow S by `rel` (fraction) at t = 0,
        starting from the nominal steady state. Returns the CV response."""
        if t_end is None:
            t_end = float(np.clip(2.25 * plant["holdup"] / plant["F"], 36 * 60.0, 200 * 60.0))
        if nsteps is None:
            nsteps = int(round(t_end / 2.0))
        dt = t_end / nsteps
        L1 = assemble(plant)[3][0]
        u = steady_state(plant)
        y0 = heavy_share_raffinate(u, L1)
        S1 = plant["S"] * (1 + rel)
        ab, b, m, L, _ = assemble(plant, S=S1)
        A = ab.copy()
        A[:, :, KL] += m / dt
        lu = band_lu(A)
        t = np.arange(nsteps + 1) * dt
        y = np.zeros(nsteps + 1)
        y[0] = y0
        for k in range(1, nsteps + 1):
            u = band_solve(lu, b + (m / dt) * u)
            y[k] = heavy_share_raffinate(u, L[0])
        y_inf = heavy_share_raffinate(steady_state(plant, S=S1), L[0])
        return dict(t=t, y=y, y0=y0, y_inf=y_inf, dS=S1 - plant["S"])

    def fopdt_smith(t, y, y0, y_inf):
        """Smith's two-point method: fit y = y0 + K du (1 - exp(-(t - theta)/tau))
        from the times at which 28.3 % and 63.2 % of the final change is reached:
        tau = 1.5 (t63 - t28), theta = t63 - tau."""
        frac = (np.asarray(y) - y0) / (y_inf - y0)

        def first_crossing(level):
            i = int(np.argmax(frac >= level))
            if i == 0:
                return float("nan")       # never reached within the horizon
            return float(t[i - 1] + (level - frac[i - 1]) * (t[i] - t[i - 1]) / (frac[i] - frac[i - 1]))

        t28, t63 = first_crossing(0.283), first_crossing(0.632)
        tau = 1.5 * (t63 - t28)
        return dict(t28=t28, t63=t63, tau=tau, theta=max(t63 - tau, 0.0))

    def fopdt_response(t, y0, K, du, tau, theta):
        """First-order-plus-dead-time step response."""
        t = np.asarray(t, float)
        return y0 + K * du * np.where(t > theta, 1.0 - np.exp(-(t - theta) / tau), 0.0)

    def simc_tuning(tau, theta_total, tau_c=None):
        """SIMC PI rule (Skogestad, 2003) for an FOPDT process, written as a loop
        gain: LG = Kc |Kp| = tau / (tau_c + theta), Ti = min(tau, 4 (tau_c + theta)).
        The default closed-loop time constant is tau_c = theta (the 'tight' choice)."""
        tau_c = theta_total if tau_c is None else tau_c
        return dict(LG=tau / (tau_c + theta_total), Ti=min(tau, 4.0 * (tau_c + theta_total)), tau_c=tau_c)

    CONTROL_MODES = ["PI", "P only", "PI + feedforward ratio (S/F)"]

    def simulate_disturbance(plant, name, closed_loop, LG=2.0, Ti=120.0, delay=10.0,
                             t_end=None, nsteps=None, limit=0.5, mode="PI", frame_every=15,
                             flow_mode="ideal", ph_mode="ideal", ph_LG=4.0, noise_sd=0.0, seed=1):
        """Step disturbance at t = 0 from the nominal steady state.
        noise_sd adds Gaussian analyzer noise (percentage points, fixed seed) to the
        measurement the controller sees; the plant output itself is noise-free.

        mode = "PI": feedback PI on the delayed analyzer signal.
        mode = "P only": proportional feedback, no integral (leaves an offset).
        mode = "PI + feedforward ratio (S/F)": the solvent flow follows the measured
               feed flow (S = S0 F/F0, a static feedforward / ratio controller)
               and PI feedback trims it.
        flow_mode = "ideal" (S equals the AIC output), "cascade" (AIC-101 sets the
               setpoint of the FIC-101 flow loop) or "single" (AIC-101 drives the
               valve directly).
        ph_mode = "ideal" (fixed extraction pH), "split" (split-range PI pHIC-201 on
               acid/alkali dosing) or "manual" (dosing valves frozen).
        Also records the (uncontrolled) extract purity, IAE, ISE, the fraction of
        time the AIC output sits on a limit, and the inner-loop variables."""
        if t_end is None:
            t_end = float(np.clip(2.25 * plant["holdup"] / plant["F"], 36 * 60.0, 200 * 60.0))
        if nsteps is None:
            nsteps = int(round(t_end / 2.0))      # dt = 2 min at the default size
        dt = t_end / nsteps
        kw = disturbance_overrides(plant, name)
        d = DISTURBANCES[name]
        supply = d.get("supply", 1.0)
        acid_factor = d.get("acid_factor", 1.0)
        if ph_mode != "ideal" and "dpH_ext" in kw:
            # with a dynamic pH, the "pH -0.05" upset is caused by extra feed acid: the
            # increase that would lower the extraction pH by 0.05 with the valves fixed
            h0 = 10.0 ** (-plant["pH_ext"])
            dh = h0 * (10.0 ** (-kw.pop("dpH_ext")) - 1.0)
            acid_factor = 1.0 + (plant["W"] + plant["F"]) * dh / (plant["F"] * H_FEED)
        F_run, W_run = kw.get("F", plant["F"]), kw.get("W", plant["W"])
        dpH_fixed = kw.pop("dpH_ext", 0.0)
        S0 = plant["S"]
        u = steady_state(plant)
        L1_nominal = assemble(plant)[3][0]
        sp = heavy_share_raffinate(u, L1_nominal)  # setpoint = nominal steady value
        Kp = process_gain(plant)
        Kc = LG / abs(Kp)                          # loop gain LG = Kc |Kp|
        nd = int(round(delay / dt))
        t = np.arange(nsteps + 1) * dt
        cv = np.zeros(nsteps + 1)
        s_hist = np.zeros(nsteps + 1)              # actual solvent flow
        ssp_hist = np.full(nsteps + 1, S0)         # AIC-101 output (flow setpoint)
        ph_hist = np.full(nsteps + 1, plant["pH_ext"])
        v_hist = np.full(nsteps + 1, 50.0)         # solvent valve %
        upH_hist, acid_hist, alk_hist = (np.zeros(nsteps + 1) for _ in range(3))
        ext = np.zeros(nsteps + 1)
        cv[0], s_hist[0] = sp, S0
        inner = inner_init(plant)
        upH_hist[0], acid_hist[0], alk_hist[0] = inner["u"], inner["acid"], inner["alk"]
        noise = (np.random.default_rng(seed).normal(0.0, noise_sd, nsteps + 1) if noise_sd > 0
                 else np.zeros(nsteps + 1))
        use_inner = flow_mode != "ideal" or ph_mode != "ideal"
        e_flow = S0 * u[:, -1]
        ext[0] = 100.0 * e_flow[1] / e_flow.sum()
        integral, S = 0.0, S0
        lo, hi = (1 - limit) * S0, (1 + limit) * S0
        use_i = mode != "P only"
        # feedforward: the feed flow is measured without delay; S/F held at its nominal ratio
        S_base = S0 * kw.get("F", plant["F"]) / plant["F"] if mode.startswith("PI +") else S0
        cached, lu = None, None
        frames, frame_k = [u.copy()], [0]           # full states for the P&ID animation
        for k in range(1, nsteps + 1):
            S_sp = S                                 # AIC-101 output held over this step
            if use_inner:                            # fast loops between AIC output and the plant
                S, ph_now = inner_advance(inner, plant, S_sp, dt, flow_mode, ph_mode, F_run, W_run,
                                          acid_factor, supply, ph_LG)
                # the D model is clamped to +/-1 pH around setpoint (flagged in the output)
                dpH = (float(np.clip(ph_now - plant["pH_ext"], -PH_D_RANGE, PH_D_RANGE))
                       if ph_mode != "ideal" else dpH_fixed)
            else:
                ph_now, dpH = plant["pH_ext"] + dpH_fixed, dpH_fixed
            key = (round(S, 10), round(dpH, 10))
            if key != cached:                        # refactor only when S or pH moves
                ab, b, m, L, _ = assemble(plant, S=S, dpH_ext=dpH, **kw)
                A = ab.copy()
                A[:, :, KL] += m / dt
                lu, cached = band_lu(A), key
            u = band_solve(lu, b + (m / dt) * u)
            if k % frame_every == 0:
                frames.append(u.copy())
                frame_k.append(k)
            cv[k] = heavy_share_raffinate(u, L[0])
            s_hist[k], ssp_hist[k], ph_hist[k] = S, S_sp, ph_now
            v_hist[k] = inner["v"] if flow_mode != "ideal" else 50.0 * S / S0
            upH_hist[k], acid_hist[k], alk_hist[k] = inner["u"], inner["acid"], inner["alk"]
            e_flow = S * u[:, -1]
            ext[k] = 100.0 * e_flow[1] / e_flow.sum()   # heavy purity of the extract
            if closed_loop:
                measured = cv[max(0, k - nd)] + noise[k]   # analyzer dead time + noise
                e = measured - sp                   # too much heavy -> more solvent
                if use_i:
                    trial = S_base + Kc * (e + (integral + e * dt) / Ti)
                    if lo < trial < hi or (trial >= hi and e < 0) or (trial <= lo and e > 0):
                        integral += e * dt          # conditional integration
                S = float(np.clip(S_base + Kc * (e + (integral / Ti if use_i else 0.0)), lo, hi))
            else:
                S = S_sp
        dev = np.abs(cv - sp)
        on_limit = (np.abs(ssp_hist - lo) < 1e-9) | (np.abs(ssp_hist - hi) < 1e-9)
        return dict(t=t, cv=cv, S=s_hist, ext=ext, sp=sp, Kp=Kp, Kc=Kc,
                    peak=float(np.max(dev)), t_peak=float(t[int(np.argmax(dev))]),
                    final=float(cv[-1]),
                    iae=float(np.sum(0.5 * (dev[1:] + dev[:-1])) * dt / 60.0),  # point-hours
                    ise=float(np.sum(0.5 * (dev[1:] ** 2 + dev[:-1] ** 2)) * dt / 60.0),
                    sat_frac=float(np.mean(on_limit)), frames=np.array(frames),
                    frame_k=np.array(frame_k), nd=nd, dt=dt, F_run=F_run, W_run=W_run,
                    mode=mode, closed_loop=closed_loop, flow_mode=flow_mode, ph_mode=ph_mode,
                    S_sp=ssp_hist, valve=v_hist, pH=ph_hist, u_ph=upH_hist, acid=acid_hist,
                    alk=alk_hist, supply=supply, acid_factor=acid_factor,
                    ph_peak=float(np.max(np.abs(ph_hist - plant["pH_ext"]))),
                    ph_out_of_range=bool(np.any(np.abs(ph_hist - plant["pH_ext"]) > PH_D_RANGE)),
                    mv_travel=float(np.sum(np.abs(np.diff(ssp_hist)))), noise_sd=noise_sd,
                    late_swing=float(np.ptp(cv[t >= t[-1] - 360.0] - sp)))

    def robustness_check(plant, name, LG, Ti, assumed_delay, noise_sd=0.2,
                         factors=(0.5, 1.0, 1.5), t_end=24 * 60.0, nsteps=288):
        """Run one PI tuning against plants whose analyzer dead time is a multiple of the
        delay assumed when tuning, with analyzer noise. A case 'settles' when the CV
        swings by less than 1 point over the last 6 h."""
        rows = []
        for fac in factors:
            r = simulate_disturbance(plant, name, True, LG=LG, Ti=Ti, delay=assumed_delay * fac,
                                     t_end=t_end, nsteps=nsteps, noise_sd=noise_sd, frame_every=10 ** 6)
            rows.append(dict(factor=fac, delay=assumed_delay * fac, peak=r["peak"], iae=r["iae"],
                             mv_travel=r["mv_travel"], late_swing=r["late_swing"],
                             settles=r["late_swing"] < 1.0))
        return rows

    return (
        CONTROL_MODES,
        DISTURBANCES,
        fopdt_response,
        fopdt_smith,
        heavy_share_raffinate,
        process_gain,
        robustness_check,
        simc_tuning,
        simulate_disturbance,
        step_test,
    )


@app.cell
def _(np):
    # ------------------- inner loops: cascade flow control and split-range pH control
    # Fast loops that sit under the composition controller AIC-101:
    #   * FIC-101 (slave of a cascade): PI on solvent flow, driving a valve whose
    #     capacity depends on the solvent supply pressure.
    #   * pHIC-201 (split range): PI on extraction-section pH whose single output
    #     drives an acid valve (0-50 %) and an alkali valve (50-100 %).
    # They are integrated with small sub-steps inside each plant time step.
    TAU_VALVE = 0.1      # min, valve / pump-speed response
    TAU_PROBE = 0.5      # min, pH electrode lag
    LAMBDA_FLOW = 0.2    # min, desired closed-loop time constant of FIC-101 (IMC tuning)
    H_FEED = 0.025       # mol/L free acid in the feed (pH 1.6)
    C_REAGENT = 1.0      # mol/L, strength of the HCl and NaOH dosing solutions
    Q_DOSE_MAX = 0.05    # L/min per dosing valve at 100 % open, per L/min of nominal feed
    DT_SUB = 0.05        # min, sub-step for the inner loops
    KW = 1e-14           # water ion product (25 °C)
    PH_D_RANGE = 1.0     # the distribution-ratio model is only trusted within ±1 pH of setpoint

    FLOW_MODES = {"Cascade: AIC-101 → FIC-101 → valve": "cascade",
                  "Single loop: AIC-101 → valve (no FIC)": "single",
                  "Ideal flow (S = setpoint)": "ideal"}
    PH_MODES = {"Ideal pH (fixed, as in sections 5–9)": "ideal",
                "Split-range PI: pHIC-201 → acid / alkali valves": "split",
                "Manual: dosing valves fixed": "manual"}

    def split_range(u):
        """Controller output u (0-100 %) -> (acid valve %, alkali valve %).
        0-50 %: the acid valve closes from 100 % to 0; 50-100 %: the alkali valve
        opens from 0 to 100 %. At exactly 50 % both are shut (no overlap, no gap)."""
        u = min(max(float(u), 0.0), 100.0)
        return max(0.0, 2.0 * (50.0 - u)), max(0.0, 2.0 * (u - 50.0))

    def inlet_acidity(plant, F, W, acid_factor=1.0):
        """Free acid (mol/L) of the aqueous entering the extraction section:
        scrub liquor at the scrub pH mixed with the feed."""
        return (W * 10.0 ** (-plant["pH_scr"]) + F * H_FEED * acid_factor) / (W + F)

    def ph_from_net_acid(a):
        """pH of a strong-acid / strong-base solution with net acid a (mol/L;
        negative = excess base), from the charge balance [H+] - Kw/[H+] = a.
        This is the titration curve: pH changes slowly while a >> 1e-7 and
        jumps by several units as a passes through zero."""
        h = 0.5 * (a + np.sqrt(a * a + 4.0 * KW))
        return float(-np.log10(h))

    def ph_volume(plant):
        """Aqueous hold-up of the extraction section (L), lumped into one pH."""
        return plant["n_ext"] * (plant["V_mix"] + plant["V_set"]) * (1.0 - plant["phi_o"][0])

    def ph_output_for(plant, F, W, acid_factor=1.0):
        """Split-range output (%) that holds the extraction pH at its setpoint at
        steady state: alkali dose = L (h_in - h_sp), negative means acid."""
        need = (W + F) * (inlet_acidity(plant, F, W, acid_factor) - 10.0 ** (-plant["pH_ext"]))
        qmax = Q_DOSE_MAX * plant["F"] * C_REAGENT
        return float(50.0 + 50.0 * np.clip(need / qmax, -1.0, 1.0))

    def ph_process_model(plant):
        """Linearised pH process seen by pHIC-201 at the nominal point:
        Kp (pH units per % output) and time constant tau = V/L (min)."""
        L = plant["W"] + plant["F"]
        h = 10.0 ** (-plant["pH_ext"])
        dq_du = 2.0 * Q_DOSE_MAX * plant["F"] * C_REAGENT / 100.0     # mol/min per %
        return dq_du / (L * h * np.log(10.0)), ph_volume(plant) / L

    def inner_init(plant):
        """Inner-loop state at the nominal steady state."""
        u0 = ph_output_for(plant, plant["F"], plant["W"])
        a0, b0 = split_range(u0)
        a0 = 10.0 ** (-plant["pH_ext"]) - KW * 10.0 ** plant["pH_ext"]   # net acid at the setpoint
        return dict(v=50.0, I_f=0.0, a=a0, ph=plant["pH_ext"], ph_meas=plant["pH_ext"],
                    u=u0, u0=u0, I_p=0.0, acid=a0, alk=b0)

    def inner_advance(st, plant, S_sp, dt, flow_mode, ph_mode, F, W, acid_factor=1.0,
                      supply=1.0, ph_LG=4.0, trace=None):
        """Advance the inner loops over one plant step `dt` (min) in sub-steps.
        Returns the time-averaged solvent flow and extraction pH over the step.
        If `trace` is a list, (S, valve %) is appended after every sub-step."""
        S0 = plant["S"]
        Kv = S0 / 50.0                                   # L/min per % valve at nominal supply
        n = max(1, int(round(dt / DT_SUB)))
        ds = dt / n
        kc_f, ti_f = TAU_VALVE / (Kv * LAMBDA_FLOW), TAU_VALVE        # IMC PI for FIC-101
        kp_ph, tau_ph = ph_process_model(plant)
        kc_p, ti_p = ph_LG / kp_ph, tau_ph                            # lambda PI for pHIC-201
        L = W + F
        h_in = inlet_acidity(plant, F, W, acid_factor)
        V = ph_volume(plant)
        qmax = Q_DOSE_MAX * plant["F"] * C_REAGENT
        sp_ph = plant["pH_ext"]
        a_v, a_p = np.exp(-ds / TAU_VALVE), np.exp(-ds / TAU_PROBE)
        s_sum = ph_sum = 0.0
        for _ in range(n):
            # ---- solvent flow
            if flow_mode == "ideal":
                S = S_sp
            else:
                if flow_mode == "cascade":               # slave PI on measured flow
                    e = S_sp - Kv * st["v"] * supply
                    trial = 50.0 + kc_f * (e + (st["I_f"] + e * ds) / ti_f)
                    if 0.0 < trial < 100.0 or (trial >= 100.0 and e < 0) or (trial <= 0.0 and e > 0):
                        st["I_f"] += e * ds              # conditional integration
                    c = min(max(50.0 + kc_f * (e + st["I_f"] / ti_f), 0.0), 100.0)
                else:                                    # single loop: master output read as valve %
                    c = min(max(50.0 * S_sp / S0, 0.0), 100.0)
                st["v"] = c + (st["v"] - c) * a_v
                S = Kv * st["v"] * supply
            # ---- extraction-section acidity
            if ph_mode != "ideal":
                if ph_mode == "split":                   # pH too low -> raise the output (more alkali)
                    e = sp_ph - st["ph_meas"]
                    trial = st["u0"] + kc_p * (e + (st["I_p"] + e * ds) / ti_p)
                    if 0.0 < trial < 100.0 or (trial >= 100.0 and e < 0) or (trial <= 0.0 and e > 0):
                        st["I_p"] += e * ds
                    st["u"] = min(max(st["u0"] + kc_p * (e + st["I_p"] / ti_p), 0.0), 100.0)
                acid_cmd, alk_cmd = split_range(st["u"])
                st["acid"] = acid_cmd + (st["acid"] - acid_cmd) * a_v
                st["alk"] = alk_cmd + (st["alk"] - alk_cmd) * a_v
                q_net = (st["alk"] - st["acid"]) / 100.0 * qmax          # mol/min of alkali
                # net-acid balance on the lumped extraction-section aqueous
                st["a"] = st["a"] + ds / V * (L * (h_in - st["a"]) - q_net)
                st["ph"] = ph_from_net_acid(st["a"])
                st["ph_meas"] = st["ph"] + (st["ph_meas"] - st["ph"]) * a_p
            s_sum += S
            ph_sum += st["ph"]
            if trace is not None:
                trace.append((S, st["v"]))
        return s_sum / n, ph_sum / n

    def flow_loop_trace(plant, flow_mode, supply=0.85, t_end=5.0):
        """Fast view of the solvent flow alone after a supply-pressure step at
        t = 0, with the master output frozen: (t, S, valve %) at every sub-step."""
        st = inner_init(plant)
        tr = [(plant["S"], 50.0)]
        inner_advance(st, plant, plant["S"], t_end, flow_mode, "ideal", plant["F"], plant["W"],
                      supply=supply, trace=tr)
        arr = np.array(tr)
        return np.arange(len(arr)) * DT_SUB, arr[:, 0], arr[:, 1]

    return (
        DT_SUB,
        FLOW_MODES,
        H_FEED,
        LAMBDA_FLOW,
        PH_D_RANGE,
        PH_MODES,
        TAU_VALVE,
        flow_loop_trace,
        inlet_acidity,
        inner_advance,
        inner_init,
        ph_from_net_acid,
        ph_output_for,
        ph_process_model,
        ph_volume,
        split_range,
    )


@app.cell
def _(np):
    # ------------------------------------------- frequency response and tuning rules
    # The loop is modelled as FOPDT process x PI controller (x analyzer dead time):
    #     L(s) = LG (1 + 1/(Ti s)) exp(-theta s) / (tau s + 1),   LG = Kc |Kp|
    # (the controller's direct action cancels the negative process gain, so the
    # loop is an ordinary negative-feedback loop). theta = process + analyzer dead time.

    def loop_frequency_response(w, LG, Ti, tau, theta, integral=True):
        """Magnitude |L(jw)| and phase (degrees, continuous) of the open loop."""
        w = np.asarray(w, float)
        mag = LG / np.sqrt(1.0 + (w * tau) ** 2)
        phase = -w * theta - np.arctan(w * tau)
        if integral:
            mag = mag * np.sqrt(1.0 + 1.0 / (w * Ti) ** 2)
            phase = phase - np.arctan(1.0 / (w * Ti))
        return mag, np.degrees(phase)

    def _bisect(f, lo, hi, iters=200):
        flo = f(lo)
        for _ in range(iters):
            mid = np.sqrt(lo * hi)                 # bisection on a log scale
            fm = f(mid)
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
        return np.sqrt(lo * hi)

    def ultimate_point(tau, theta):
        """P-only stability limit of an FOPDT loop: the frequency where the phase
        is -180 deg (w_u theta + atan(w_u tau) = pi) and the loop gain that puts
        |L| = 1 there. Returns (w_u, LG_u, P_u)."""
        if theta <= 0:
            return float("inf"), float("inf"), 0.0
        wu = _bisect(lambda w: w * theta + np.arctan(w * tau) - np.pi, 1e-9, 1e3 / theta)
        return float(wu), float(np.sqrt(1.0 + (wu * tau) ** 2)), float(2 * np.pi / wu)

    def stability_margins(LG, Ti, tau, theta, integral=True):
        """Gain margin (factor), phase margin (deg), gain-crossover and
        phase-crossover frequencies (rad/min) of the FOPDT + PI loop."""
        mag = lambda w: loop_frequency_response(w, LG, Ti, tau, theta, integral)[0]
        ph = lambda w: loop_frequency_response(w, LG, Ti, tau, theta, integral)[1]
        w_lo, w_hi = 1e-7, 1e3 / max(theta, 1e-3)
        # gain crossover: |L| = 1 (|L| falls monotonically with w)
        wc = _bisect(lambda w: mag(w) - 1.0, w_lo, w_hi) if mag(w_lo) > 1 > mag(w_hi) else float("nan")
        pm = 180.0 + ph(wc) if np.isfinite(wc) else float("inf")
        # phase crossover: first w where the phase reaches -180 deg
        grid = np.logspace(np.log10(w_lo), np.log10(w_hi), 4000)
        below = np.nonzero(ph(grid) <= -180.0)[0]
        if below.size == 0 or below[0] == 0:
            w180, gm = float("nan"), float("inf")
        else:
            i = below[0]
            w180 = _bisect(lambda w: ph(w) + 180.0, grid[i - 1], grid[i])
            gm = 1.0 / mag(w180)
        return dict(GM=float(gm), PM=float(pm), wc=float(wc), w180=float(w180))

    def tuning_rules(tau, theta, tau_c=None):
        """Classic PI rules for an FOPDT model, written as loop gain LG = Kc|Kp|
        and integral time Ti (both independent of the sign and size of Kp)."""
        r = theta / tau
        wu, LGu, Pu = ultimate_point(tau, theta)
        lam = theta if tau_c is None else tau_c
        return {
            "Ziegler–Nichols (ultimate gain)": (0.45 * LGu, Pu / 1.2),
            "Ziegler–Nichols (reaction curve)": (0.9 / r, 3.33 * theta),
            "Cohen–Coon": ((1 / r) * (0.9 + r / 12.0), theta * (30 + 3 * r) / (9 + 20 * r)),
            "Lambda / IMC (λ = θ)": (tau / (lam + theta), tau),
            "SIMC (τc = θ)": (tau / (lam + theta), min(tau, 4 * (lam + theta))),
        }

    return loop_frequency_response, stability_margins, tuning_rules, ultimate_point


@app.cell
def _(
    ELEMENTS,
    PAIR_DEFAULTS,
    band_lu,
    band_solve,
    band_to_dense,
    cascade_operating_lines,
    cascade_steady,
    distribution_ratio,
    efficiency_sweep,
    fenske_nmin,
    fopdt_response,
    fopdt_smith,
    implicit_euler_step,
    assemble,
    kremser_raffinate_fraction,
    make_plant,
    mccabe_thiele,
    np,
    pH50,
    process_gain,
    robustness_check,
    separation_factor,
    simc_tuning,
    simulate_disturbance,
    cascade_overview_svg,
    inner_advance,
    inner_init,
    mixer_settler_detail_svg,
    ph_from_net_acid,
    pid_svg,
    simulate_startup,
    split_range,
    stability_margins,
    stage_trend,
    step_test,
    steady_state,
    tuning_rules,
    ultimate_point,
):
    # -------------------------------------------------------------------- tests
    def run_tests():
        """Return a list of (name, expected, got, tolerance, passed)."""
        results = []

        def check(name, expected, got, tol):
            results.append((name, expected, float(got), tol, bool(abs(got - expected) <= tol)))

        # chemistry reference values
        for el, v in zip(ELEMENTS, [2.360, 2.159, 2.059, 2.000, 1.718, 1.184]):
            check(f"pH50 {el} (C = 0.5 M)", v, pH50(el), 0.0005)
        for el, v in zip(ELEMENTS, [0.6619, 2.648, 5.295, 7.943, 55.60, 2224]):
            check(f"D {el} at pH 2.3", v, distribution_ratio(el, 2.3), 6e-4 * v)
        for pair, v in (("Ce/La", 4.0), ("Pr/Ce", 2.0), ("Nd/Pr", 1.5), ("Sm/Nd", 7.0), ("Y/Sm", 40.0)):
            h, l = pair.split("/")
            check(f"separation factor {pair}", v, separation_factor(h, l), 0.002 * v)
        check("Fenske N_min, beta = 1.5", np.log(999**2) / np.log(1.5), fenske_nmin(1.5), 1e-9)

        # Kremser limits
        check("Kremser E = 1, N = 4 -> 1/5", 0.2, float(kremser_raffinate_fraction(1.0, 4)), 1e-12)
        check("Kremser E = 0.5, N = 200 -> 1 - E", 0.5, float(kremser_raffinate_fraction(0.5, 200)), 1e-9)

        # McCabe-Thiele, Nd, 40 mmol/L, O/A 1, pH 2.3, Q = 500/6 mmol/L
        D_nd = float(distribution_ratio("Nd", 2.3))
        for N, v in zip(range(1, 5), [6.910, 1.122, 0.152, 0.019]):
            check(f"McCabe-Thiele Nd raffinate x_1, n = {N} stages (mmol/L)", v,
                  mccabe_thiele(40.0, D_nd, 1.0, N, 500.0 / 6.0)[0], 0.0005)

        # banded solver against numpy dense solve
        plant = make_plant("Pr|Nd", **PAIR_DEFAULTS["Pr|Nd"])
        ab, b, m, L, S = assemble(plant)
        A = ab.copy()
        A[:, :, 6] += m / 1.0
        x_band = band_solve(band_lu(A), b)
        x_dense = np.linalg.solve(band_to_dense(A), b[..., None])[..., 0]
        check("banded LU vs dense solve (max abs error)", 0.0, np.max(np.abs(x_band - x_dense)), 1e-9)

        # equilibrium cascade
        cas = cascade_steady("Pr|Nd", **PAIR_DEFAULTS["Pr|Nd"])
        check("Pr|Nd cascade raffinate purity (%)", 79.6, cas["raff_purity"], 0.1)
        check("Pr|Nd cascade extract purity (%)", 79.6, cas["ext_purity"], 0.1)
        check("cascade mass balance closure", 0.0, cas["balance_error"], 1e-10)
        # competitive loading (response to the AI critique)
        dPN = PAIR_DEFAULTS["Pr|Nd"]
        comp = cascade_steady("Pr|Nd", **dPN, loading="competitive")
        check("competitive cascade: mass balance closure", 0.0, comp["balance_error"], 1e-10)
        check("competitive cascade: loading never exceeds Q (excess, mmol/L)", 0.0,
              max(0.0, comp["peak_loading"] - comp["Q"]), 1e-9)
        lo_c = cascade_steady("Pr|Nd", **dPN, cF=0.01, loading="competitive")
        check("competitive -> dilute purity at a very dilute feed (points)", cas["raff_purity"], lo_c["raff_purity"], 0.05)
        hi_c = cascade_steady("Pr|Nd", **dPN, cF=300.0, loading="competitive")
        check("competitive: raffinate purity falls as the feed concentration rises (1 = yes)", 1.0,
              float(hi_c["raff_purity"] < comp["raff_purity"] < lo_c["raff_purity"]), 0.0)
        hi_d = cascade_steady("Pr|Nd", **dPN, cF=300.0)
        check("dilute model flags loading above Q at 300 mmol/L (1 = flagged)", 1.0, float(not hi_d["loading_ok"]), 0.0)
        b2 = cascade_steady("Pr|Nd", **dPN, beta_scale=2.0)
        check("β multiplier 2 raises both purities (1 = yes)", 1.0,
              float(b2["raff_purity"] > cas["raff_purity"] and b2["ext_purity"] > cas["ext_purity"]), 0.0)
        check("McCabe-Thiele with unlimited capacity equals Kremser (Nd, 3 stages)",
              40.0 * float(kremser_raffinate_fraction(D_nd, 3)), mccabe_thiele(40.0, D_nd, 1.0, 3, 1e12)[0], 1e-6)
        # McCabe-Thiele operating lines of the cascade: every stage on its line, lines cross at x = c_F
        for _pair in ("Pr|Nd", "La|Ce"):
            _c = cascade_steady(_pair, **PAIR_DEFAULTS[_pair])
            for _el in (_c["light"], _c["heavy"]):
                _o = cascade_operating_lines(_c, _el, PAIR_DEFAULTS[_pair]["S"], PAIR_DEFAULTS[_pair]["W"])
                check(f"{_pair} {_el}: stages lie on the two operating lines (max residual)", 0.0, _o["residual"], 1e-9)
                check(f"{_pair} {_el}: operating lines cross at the feed line x = c_F", _o["cF"], _o["x_cross"], 1e-9)

        # dynamic model with very fast transfer reduces to the ideal cascade
        fast = make_plant("Pr|Nd", **PAIR_DEFAULTS["Pr|Nd"], tau_mt=1e-6)
        ab, b, m, L, S = assemble(fast)
        u = implicit_euler_step(ab, b, m, np.zeros_like(b), 1e12)
        r = L[0] * u[:, 2]
        check("dynamic steady state -> ideal cascade (tau_mt -> 0)", cas["raff_purity"],
              100 * r[0] / r.sum(), 1e-3)

        # mixer-settler reference case: F = 1 L/min, 8 L, 40 L, tau_mt = 12 s
        check("tau_mix extraction zone (min)", 1.84, plant["tau_mix"][0], 0.005)
        check("tau_set extraction zone (min)", 9.2, plant["tau_set"][0], 0.005)
        check("tau_mix scrub zone (min)", 2.39, plant["tau_mix"][-1], 0.005)
        check("tau_set scrub zone (min)", 11.94, plant["tau_set"][-1], 0.005)
        check("hold-up (L)", 960.0, plant["holdup"], 1e-9)
        st = simulate_startup(plant)
        check("steady extract purity, Nd (%)", 78.8, st["pe_ss"], 0.1)
        check("steady raffinate purity, Pr (%)", 78.1, st["pr_ss"], 0.1)
        check("start-up settling time (h)", 23.0, st["t_settle"] / 60.0, 0.5)

        # disturbance and control
        ol = simulate_disturbance(plant, "Feed flow +20%", False)
        cl = simulate_disturbance(plant, "Feed flow +20%", True, LG=2.0, Ti=120.0, delay=10.0)
        check("raffinate heavy share before feed +20% (%)", 21.9, ol["sp"], 0.1)
        check("raffinate heavy share after feed +20%, open loop (%)", 28.9, ol["final"], 0.1)
        check("open-loop peak deviation (points)", 6.9, ol["peak"], 0.1)
        check("PI peak deviation, LG 2, Ti 120, delay 10 (points)", 1.8, cl["peak"], 0.1)
        check("PI removes the offset (final CV - setpoint, points)", 0.0, cl["final"] - cl["sp"], 0.05)
        check("PI integral of absolute error below open loop (IAE ratio < 1)", 0.0,
              max(0.0, cl["iae"] / ol["iae"] - 1.0), 1e-12)

        # stage efficiency: slower mass transfer must lower both purities
        sweep = efficiency_sweep(plant, [0.2, 0.5, 1.0])
        check("efficiency sweep at tau_mt = 12 s matches start-up steady state", st["pr_ss"], sweep[0, 0], 1e-9)
        check("purity falls as tau_mt grows (monotone)", 0.0,
              float(np.sum(np.diff(sweep, axis=0) > 0)), 0.0)

        # process identification and tuning
        up = step_test(plant, +0.05)
        down = step_test(plant, -0.05)
        k_up = (up["y_inf"] - up["y0"]) / up["dS"]
        k_down = (down["y_inf"] - down["y0"]) / down["dS"]
        check("mean of +/-5 % step gains = central-difference Kp", process_gain(plant),
              0.5 * (k_up + k_down), 1e-9)
        check("step test reaches its new steady state (points)", up["y_inf"], up["y"][-1], 0.05)
        tt = np.linspace(0, 600, 6001)
        fit = fopdt_smith(tt, fopdt_response(tt, 0.0, 2.0, 1.0, 100.0, 20.0), 0.0, 2.0)
        check("Smith two-point fit recovers tau = 100 min", 100.0, fit["tau"], 0.5)
        # robustness of SIMC tuning to dead-time error and analyzer noise (response to the AI critique)
        fit_up = fopdt_smith(up["t"], up["y"], up["y0"], up["y_inf"])
        simc_up = simc_tuning(fit_up["tau"], fit_up["theta"] + 10.0)
        rob = robustness_check(plant, "Feed flow +20%", simc_up["LG"], simc_up["Ti"], 10.0, noise_sd=0.2)
        check("SIMC settles with dead time ×0.5, ×1, ×1.5 and noise σ 0.2 (cases settled)", 3.0,
              float(sum(r["settles"] for r in rob)), 0.0)
        check("Smith two-point fit recovers theta = 20 min", 20.0, fit["theta"], 0.5)
        simc = simc_tuning(10.0, 2.0)
        check("SIMC loop gain, tau 10, theta 2", 2.5, simc["LG"], 1e-12)
        check("SIMC integral time, tau 10, theta 2", 10.0, simc["Ti"], 1e-12)

        # controller modes: P-only leaves an offset close to dy/(1 + LG); feedforward helps feed-flow steps
        p_only = simulate_disturbance(plant, "Feed flow +20%", True, LG=2.0, delay=10.0, mode="P only")
        check("P-only offset vs linear theory dy/(1+LG) (points)", (ol["final"] - ol["sp"]) / 3.0,
              p_only["final"] - p_only["sp"], 0.35)
        ff = simulate_disturbance(plant, "Feed flow +20%", True, LG=2.0, Ti=120.0, delay=10.0,
                                  mode="PI + feedforward ratio (S/F)")
        check("feedforward ratio lowers the feed-flow peak below PI alone (excess, points)", 0.0,
              max(0.0, ff["peak"] - cl["peak"]), 0.0)

        # frequency response: FOPDT with tau = theta = 1 has w_u = 2.0288 rad/time, K_u = 2.2618
        wu, LGu, Pu = ultimate_point(1.0, 1.0)
        check("FOPDT ultimate frequency, tau = theta = 1", 2.0288, wu, 1e-3)
        check("FOPDT ultimate loop gain, tau = theta = 1", 2.2618, LGu, 1e-3)
        gm_p = stability_margins(1.0, 1.0, 1.0, 1.0, integral=False)["GM"]
        check("gain margin of P-only loop with LG = 1 equals LG_u", LGu, gm_p, 1e-6)
        m_sel = stability_margins(2.5, 1e9, 1.0, 0.0, integral=False)
        check("phase margin of LG/(tau s + 1), LG 2.5, no dead time (deg)",
              180.0 - np.degrees(np.arctan(np.sqrt(2.5 ** 2 - 1))), m_sel["PM"], 1e-6)
        rules = tuning_rules(10.0, 2.0)
        check("Ziegler–Nichols reaction-curve PI: LG = 0.9 tau/theta", 4.5,
              rules["Ziegler–Nichols (reaction curve)"][0], 1e-12)
        check("Cohen–Coon PI integral time (tau 10, theta 2)", 2.0 * (30 + 0.6) / (9 + 4.0),
              rules["Cohen–Coon"][1], 1e-12)
        theta_tot = fopdt_smith(up["t"], up["y"], up["y0"], up["y_inf"])["theta"] + 10.0
        tau_fit = fopdt_smith(up["t"], up["y"], up["y0"], up["y_inf"])["tau"]
        lgu_model = ultimate_point(tau_fit, theta_tot)[1]
        at_ku = simulate_disturbance(plant, "Feed flow +20%", True, LG=lgu_model, Ti=1e9, delay=10.0,
                                     limit=0.95, mode="P only", t_end=24 * 60.0)
        tail = at_ku["cv"][at_ku["t"] > at_ku["t"][-1] - 360.0]
        check("plant P-only at the model's LG_u still settles (late swing, points)", 0.0, float(np.ptp(tail)), 0.01)

        # P&ID: one stage symbol per stage for any configuration; frames stored for the animation
        cols = {el: "#000000" for el in ELEMENTS}
        flows0 = dict(S=plant["S"], W=plant["W"], F=plant["F"])
        ctrl0 = dict(mode="AUTO", pv=21.9, meas=21.9, sp=21.9, delay=10.0)
        svg20 = pid_svg(plant, st["u_ss"], cols, 150.0, 40.0, flows0, ctrl0, "test")
        check("P&ID draws one stage per stage (Pr|Nd, 10 + 10)", 20.0, float(svg20.count('class="stage"')), 0.0)
        small = make_plant("Sm|Y", **PAIR_DEFAULTS["Sm|Y"])
        svg6 = pid_svg(small, steady_state(small), cols, 150.0, 40.0, flows0, ctrl0, "test")
        check("P&ID draws one stage per stage (Sm|Y, 3 + 3)", 6.0, float(svg6.count('class="stage"')), 0.0)
        check("start-up frames: last stored frame is the final time step", 1440.0, float(st["frame_k"][-1]), 0.0)
        check("start-up frames: first frame is the metal-free plant", 0.0, float(np.abs(st["frames"][0]).max()), 0.0)
        tr = stage_trend(st["frames"][4], st["frames"][3], 0.5)
        check("stage trend: every stage is filling 1.5–2 h into start-up (count of ▲)", 20.0,
              float(np.sum(tr == 1)), 0.0)

        # split-range map and pH chemistry
        check("split range: output 0 % -> acid valve 100 %", 100.0, split_range(0.0)[0], 1e-12)
        check("split range: output 50 % -> both valves shut", 0.0, sum(split_range(50.0)), 1e-12)
        check("split range: output 75 % -> alkali valve 50 %", 50.0, split_range(75.0)[1], 1e-12)
        check("titration curve: zero net acid gives pH 7", 7.0, ph_from_net_acid(0.0), 1e-9)
        check("titration curve: 0.0126 mol/L acid gives pH 1.90", 1.90, ph_from_net_acid(0.0126), 0.005)

        # inner loops hold the nominal steady state when nothing is disturbed
        st_in = inner_init(plant)
        S_avg, ph_avg = inner_advance(st_in, plant, plant["S"], 120.0, "cascade", "split",
                                      plant["F"], plant["W"])
        check("inner loops at nominal: solvent flow unchanged after 2 h (L/min)", plant["S"], S_avg, 1e-9)
        check("inner loops at nominal: extraction pH unchanged after 2 h", plant["pH_ext"], ph_avg, 1e-6)

        # cascade control rejects the inner-loop (supply-pressure) upset; a single loop does not
        sup = "Solvent supply pressure −15% (inner-loop upset)"
        r_cas = simulate_disturbance(plant, sup, True, flow_mode="cascade", t_end=24 * 60.0, nsteps=288)
        r_sgl = simulate_disturbance(plant, sup, True, flow_mode="single", t_end=24 * 60.0, nsteps=288)
        check("cascade: CV peak after supply −15 % (points)", 0.0, r_cas["peak"], 0.05)
        check("single loop: supply −15 % reaches the CV (peak > 1 point; 1 = yes)", 1.0,
              float(r_sgl["peak"] > 1.0), 0.0)
        check("cascade: FIC-101 opens the valve to 50/0.85 = 58.8 %", 50.0 / 0.85, r_cas["valve"][-1], 0.05)
        r_def = simulate_disturbance(plant, "Feed flow +20%", True, flow_mode="cascade")
        check("cascade flow loop reproduces the ideal-flow PI peak (feed +20 %)", cl["peak"], r_def["peak"], 0.01)

        # split-range pH control crosses from alkali to acid and holds the setpoint
        acd = "Feed acidity −80% (needs acid: crosses the split)"
        r_spl = simulate_disturbance(plant, acd, True, flow_mode="cascade", ph_mode="split",
                                     t_end=24 * 60.0, nsteps=288)
        r_man = simulate_disturbance(plant, acd, True, flow_mode="cascade", ph_mode="manual",
                                     t_end=24 * 60.0, nsteps=288)
        check("split range: output starts on the alkali side (> 50 %; 1 = yes)", 1.0, float(r_spl["u_ph"][0] > 50), 0.0)
        check("split range: output ends on the acid side, acid valve open (1 = yes)", 1.0,
              float(r_spl["u_ph"][-1] < 50 and r_spl["acid"][-1] > 1 and r_spl["alk"][-1] < 0.01), 0.0)
        check("split range: extraction pH back at setpoint after 24 h", plant["pH_ext"], r_spl["pH"][-1], 0.01)
        check("manual valves: pH runs out of the model range (1 = yes)", 1.0, float(r_man["ph_out_of_range"]), 0.0)

        # Figure A1 diagrams are well-formed SVG (XML)
        import xml.etree.ElementTree as _ET
        _ok = 1.0
        for _svg in (mixer_settler_detail_svg(), cascade_overview_svg(), svg20):
            try:
                _ET.fromstring(_svg)
            except _ET.ParseError:
                _ok = 0.0
        check("mixer-settler diagrams and P&ID parse as valid SVG (1 = yes)", 1.0, _ok, 0.0)

        # actuator limits and anti-windup: a +/-20 % limit forces saturation
        hard = simulate_disturbance(plant, "Extraction pH −0.05", True, LG=5.0, Ti=30.0,
                                    delay=10.0, limit=0.2)
        check("solvent flow never exceeds +20 % limit (excess, L/min)", 0.0,
              max(0.0, float(hard["S"].max()) - 1.2 * plant["S"]), 1e-12)
        check("solvent flow actually saturates in that case (1 = yes)", 1.0,
              float(hard["sat_frac"] > 0.1), 0.0)

        # cross-model comparison (page 6, 6.3): outputs of the Sonnet 5.5 prototype's own
        # JavaScript model, run in Node.js on the same cases (raffinate purity, % light element)
        for _pair, _v in (("Pr|Nd", 79.574449), ("La|Ce", 96.616763), ("Ce|Pr", 91.358939),
                          ("La|Nd", 99.910899), ("Nd|Sm", 98.004920), ("Sm|Y", 99.988698)):
            check(f"matches Sonnet 5.5 prototype: {_pair} raffinate purity (%)", _v,
                  cascade_steady(_pair, **PAIR_DEFAULTS[_pair])["raff_purity"], 1e-5)
        check("matches Sonnet 5.5 prototype: process gain Kp (points per L/min)", -21.5502,
              process_gain(plant), 1e-3)
        return results

    return (run_tests,)


@app.cell
def _():
    # ------------------------------------------- block diagrams: cascade and split range
    def control_blocks_svg():
        """Figure B1: block diagrams of (a) the cascade loop AIC-101 -> FIC-101 and
        (b) the split-range loop pHIC-201 -> FY-201 -> acid / alkali valves."""
        W, H = 1100, 470
        ink, ink2, blue, orange = "#0b0b0b", "#52514e", "#2a78d6", "#b4521f"
        o = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
             'aria-label="Block diagrams of cascade and split-range control" '
             'font-family="Inter, Helvetica, Arial, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#fcfcfb"/>',
             '<defs><marker id="bk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ink}"/></marker></defs>']

        def text(x, y, s, size=11, anchor="middle", col=ink, weight="normal"):
            o.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{col}" '
                     f'font-weight="{weight}">{s}</text>')

        def block(x, y, w, h, l1, l2="", fill="#ffffff", col=ink):
            o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{col}" stroke-width="1.5"/>')
            text(x + w / 2, y + h / 2 - (3 if l2 else -4), l1, 11, col=col, weight="600")
            if l2:
                text(x + w / 2, y + h / 2 + 12, l2, 9, col=ink2)

        def junction(x, y, signs):
            o.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#ffffff" stroke="{ink}" stroke-width="1.5"/>')
            for dx, dy, sg in signs:
                text(x + dx, y + dy, sg, 10)

        def arrow(pts, col=ink, dash=False, width=1.6):
            d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
            da = ' stroke-dasharray="5,3"' if dash else ""
            o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}"{da} marker-end="url(#bk)"/>')

        # ---------- (a) cascade
        text(20, 26, "(a) Cascade control: AIC-101 (master) sets the setpoint of FIC-101 (slave)", 13, "start", weight="600")
        y = 95
        text(30, y - 8, "SP", 10, col=ink2)
        arrow([(20, y), (61, y)])
        junction(70, y, [(-14, -6, "+"), (6, 22, "−")])
        arrow([(79, y), (110, y)])
        block(110, y - 25, 110, 50, "AIC-101", "master PI (slow)")
        arrow([(220, y), (281, y)])
        text(250, y - 8, "S_sp", 10, col=ink2)
        junction(290, y, [(-14, -6, "+"), (6, 22, "−")])
        arrow([(299, y), (330, y)])
        o.append(f'<rect x="275" y="{y - 50}" width="370" height="128" rx="8" fill="none" stroke="{blue}" '
                 'stroke-width="1.2" stroke-dasharray="6,4"/>')
        text(460, y - 56, "inner (slave) loop: λ ≈ 12 s", 10, col=blue)
        block(330, y - 25, 105, 50, "FIC-101", "slave PI (fast)")
        arrow([(435, y), (470, y)])
        block(470, y - 25, 90, 50, "Valve", "τ ≈ 6 s")
        arrow([(560, y), (600, y)])
        junction(609, y, [(-14, -6, "+"), (-4, -14, "+")])
        arrow([(609, y - 60), (609, y - 9)], col=orange)
        text(609, y - 66, "supply pressure (d₂)", 10, col=orange)
        arrow([(618, y), (690, y)])
        text(650, y - 8, "S", 10, col=ink2)
        block(690, y - 25, 160, 50, "Cascade plant", "τ ≈ 7 h, 80 states")
        arrow([(770, y - 60), (770, y - 25)], col=orange)
        text(770, y - 66, "feed, pH, scrub (d₁)", 10, col=orange)
        arrow([(850, y), (1060, y)])
        text(1000, y - 8, "raffinate heavy share", 10, col=ink2)
        # inner feedback: flow transmitter
        arrow([(650, y), (650, y + 55), (290, y + 55), (290, y + 9)], col=blue)
        text(470, y + 50, "FT-101 flow measurement (fast)", 10, col=blue)
        # outer feedback: analyzer with dead time
        block(820, y + 75, 150, 40, "AT-101", "analyzer, dead time θ")
        arrow([(1000, y), (1000, y + 95), (970, y + 95)])
        arrow([(820, y + 95), (70, y + 95), (70, y + 9)])
        text(450, y + 110, "composition feedback (slow, delayed)", 10, col=ink2)

        # ---------- (b) split range
        y2 = 335
        text(20, 256, "(b) Split-range control: one output of pHIC-201 drives two valves", 13, "start", weight="600")
        text(30, y2 - 8, "pH SP", 10, col=ink2)
        arrow([(20, y2), (61, y2)])
        junction(70, y2, [(-14, -6, "+"), (6, 22, "−")])
        arrow([(79, y2), (110, y2)])
        block(110, y2 - 25, 110, 50, "pHIC-201", "PI")
        arrow([(220, y2), (260, y2)])
        text(240, y2 - 8, "u", 10, col=ink2)
        block(260, y2 - 30, 120, 60, "FY-201", "split-range relay")
        arrow([(380, y2 - 15), (420, y2 - 15), (420, y2 - 45), (450, y2 - 45)])
        arrow([(380, y2 + 15), (420, y2 + 15), (420, y2 + 45), (450, y2 + 45)])
        block(450, y2 - 67, 150, 44, "FV-201A acid", "u 0→50 %: 100→0 %", col=orange)
        block(450, y2 + 23, 150, 44, "FV-201B alkali", "u 50→100 %: 0→100 %", col=blue)
        arrow([(600, y2 - 45), (650, y2 - 45), (650, y2 - 9)])
        arrow([(600, y2 + 45), (650, y2 + 45), (650, y2 + 9)])
        junction(650, y2, [(-16, -8, "+"), (-16, 22, "−"), (-4, -14, "")])
        arrow([(690, y2 - 60), (690, y2 - 30), (659, y2 - 3)], col=orange)
        text(690, y2 - 66, "feed acidity (d)", 10, col=orange)
        arrow([(659, y2), (700, y2)])
        text(680, y2 + 22, "net acid", 9, col=ink2)
        block(700, y2 - 25, 150, 50, "Acidity balance", "τ = V/L ≈ 110 min")
        arrow([(850, y2), (880, y2)])
        block(880, y2 - 25, 110, 50, "Titration", "pH = f(net acid)")
        arrow([(990, y2), (1060, y2)])
        text(1030, y2 - 8, "pH", 10, col=ink2)
        arrow([(1020, y2), (1020, y2 + 95), (70, y2 + 95), (70, y2 + 9)])
        text(560, y2 + 110, "pH electrode (lag ≈ 30 s)", 10, col=ink2)
        o.append("</svg>")
        return "".join(o)

    return (control_blocks_svg,)


@app.cell
def _():
    # ------------------------------------------- mixer-settler connection diagrams
    # Two static SVG figures for the Technical Background page:
    #   (a) three neighbouring mixer-settlers, showing how organic moves forward
    #       (to stage n+1) and aqueous moves back (to stage n-1);
    #   (b) the whole extraction/scrub cascade with stage and stream names.
    ORG_LINE, AQ_LINE = "#b4521f", "#2a78d6"      # organic / aqueous stream colours
    ORG_FILL, AQ_FILL = "#f4efe1", "#e7eff6"      # organic / aqueous phase fills
    INK_D, INK2_D = "#0b0b0b", "#52514e"

    def _svg_open(w, h, label):
        return [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
                f'aria-label="{label}" font-family="Inter, Helvetica, Arial, sans-serif">',
                f'<rect width="{w}" height="{h}" fill="#fcfcfb"/>',
                '<defs>'
                f'<marker id="ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ORG_LINE}"/></marker>'
                f'<marker id="aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{AQ_LINE}"/></marker>'
                f'<marker id="ak" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK_D}"/></marker>'
                '<pattern id="disp" width="6" height="6" patternUnits="userSpaceOnUse">'
                f'<rect width="6" height="6" fill="{AQ_FILL}"/><circle cx="3" cy="3" r="1.6" fill="{ORG_FILL}" stroke="{INK2_D}" stroke-width="0.3"/></pattern>'
                '</defs>']

    def _t(x, y, txt, size=11, anchor="middle", col=INK_D, weight="normal"):
        """Text; '_{...}' becomes a subscript."""
        import re as _re
        parts = _re.split(r"_\{([^}]*)\}", txt)
        body = "".join(p if i % 2 == 0 else f'<tspan baseline-shift="sub" font-size="{size * 0.75:.1f}">{p}</tspan>'
                       for i, p in enumerate(parts))
        return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{col}" '
                f'font-weight="{weight}">{body}</text>')

    def _path(d, col, marker, width=2.2, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}"{da} marker-end="url(#{marker})"/>'

    def mixer_settler_detail_svg():
        """Panel (a): stages n-1, n, n+1 as mixer + settler units with all connections."""
        W, H = 1100, 410
        o = _svg_open(W, H, "Three neighbouring mixer-settler stages and their connections")
        o.append(_t(20, 26, "(a) How neighbouring mixer-settlers are connected", 14, "start", weight="600"))
        top, bot = 130, 230                        # vertical extent of units
        mid = (top + bot) / 2                      # nominal interface in the settler
        units = [(60, "i−1", "i−2", "i"), (420, "i", "i−1", "i+1"), (780, "i+1", "i", "i+2")]
        mw, sw = 70, 230                           # mixer width, settler width
        for x, name, prev, nxt in units:
            mx, sx = x, x + mw + 10                # mixer, settler left edges
            # mixer with impeller
            o.append(f'<rect x="{mx}" y="{top}" width="{mw}" height="{bot - top}" fill="url(#disp)" stroke="{INK_D}" stroke-width="1.5"/>')
            o.append(f'<line x1="{mx + mw / 2}" y1="{top - 25}" x2="{mx + mw / 2}" y2="{bot - 30}" stroke="{INK_D}" stroke-width="2"/>')
            o.append(f'<path d="M{mx + 15},{bot - 30} L{mx + mw - 15},{bot - 30} M{mx + 15},{bot - 38} L{mx + 15},{bot - 22} '
                     f'M{mx + mw - 15},{bot - 38} L{mx + mw - 15},{bot - 22}" stroke="{INK_D}" stroke-width="2.5" fill="none"/>')
            o.append(f'<rect x="{mx + mw / 2 - 12}" y="{top - 40}" width="24" height="15" fill="#ffffff" stroke="{INK_D}"/>')
            o.append(_t(mx + mw / 2, top - 29, "M", 9))
            o.append(_t(mx + mw / 2, bot + 18, f"Mixer {name}", 11, weight="600"))
            # dispersion flows from mixer into settler
            o.append(f'<rect x="{mx + mw}" y="{mid - 10}" width="10" height="20" fill="url(#disp)" stroke="{INK_D}" stroke-width="1"/>')
            # settler: dispersion band near the inlet, organic layer on top, aqueous below
            o.append(f'<rect x="{sx}" y="{top}" width="{sw}" height="{mid - top}" fill="{ORG_FILL}" stroke="none"/>')
            o.append(f'<rect x="{sx}" y="{mid}" width="{sw}" height="{bot - mid}" fill="{AQ_FILL}" stroke="none"/>')
            o.append(f'<path d="M{sx},{mid - 22} L{sx + 90},{mid - 4} L{sx + 90},{mid + 4} L{sx},{mid + 22} Z" fill="url(#disp)" stroke="{INK2_D}" stroke-width="0.6"/>')
            o.append(f'<line x1="{sx + 90}" y1="{mid}" x2="{sx + sw - 30}" y2="{mid}" stroke="{INK2_D}" stroke-width="1" stroke-dasharray="4,3"/>')
            o.append(f'<rect x="{sx}" y="{top}" width="{sw}" height="{bot - top}" fill="none" stroke="{INK_D}" stroke-width="1.5"/>')
            # organic overflow weir (top right) and aqueous underflow weir (bottom right)
            o.append(f'<line x1="{sx + sw - 30}" y1="{top}" x2="{sx + sw - 30}" y2="{mid - 18}" stroke="{INK_D}" stroke-width="1.5"/>')
            o.append(f'<line x1="{sx + sw - 30}" y1="{mid + 8}" x2="{sx + sw - 30}" y2="{bot}" stroke="{INK_D}" stroke-width="1.5"/>')
            o.append(f'<line x1="{sx + sw - 15}" y1="{mid - 2}" x2="{sx + sw - 15}" y2="{bot - 12}" stroke="{INK_D}" stroke-width="1.5"/>')
            o.append(_t(sx + 120, top + 18, f"organic  y_{{{name}}}", 10, col=INK2_D))
            o.append(_t(sx + 150, bot - 10, f"aqueous  x_{{{name}}}", 10, col=INK2_D))
            o.append(_t(sx + sw / 2, bot + 18, f"Settler {name}", 11, weight="600"))
            # organic leaves over the weir -> mixer of the NEXT stage (forward, above the units)
            ox_out = sx + sw
            nx_mixer = x + 360 + mw / 2 - 18      # inlet point on the next mixer's top
            o.append(_path(f"M{ox_out},{top + 14} L{ox_out + 18},{top + 14} L{ox_out + 18},{top - 55} "
                           f"L{nx_mixer},{top - 55} L{nx_mixer},{top}", ORG_LINE, "ao"))
            # aqueous leaves under the weir -> mixer of the PREVIOUS stage (backward, below the units)
            lane = bot + 50 if name != "i" else bot + 75
            px = x - 360 - 16                      # just left of the previous mixer
            o.append(_path(f"M{ox_out},{bot - 8} L{ox_out + 8},{bot - 8} L{ox_out + 8},{lane} "
                           f"L{px},{lane} L{px},{bot - 18} L{px + 14},{bot - 18}", AQ_LINE, "aa"))
        # clip the off-panel ends and label them
        o.append(f'<rect x="0" y="40" width="40" height="{H - 40}" fill="#fcfcfb"/>')
        o.append(f'<rect x="{W - 30}" y="40" width="30" height="{H - 40}" fill="#fcfcfb"/>')
        o.append(_path(f"M8,{top - 55} L{60 + mw / 2 - 18},{top - 55} L{60 + mw / 2 - 18},{top}", ORG_LINE, "ao"))
        o.append(_t(8, top - 62, "organic y_{i−2} from settler i−2", 10, "start", ORG_LINE))
        o.append(_t(W - 8, top - 62, "to mixer i+2", 10, "end", ORG_LINE))
        o.append(_path(f"M{W - 8},{bot + 75} L{780 - 16},{bot + 75} L{780 - 16},{bot - 18} L{780 - 2},{bot - 18}", AQ_LINE, "aa"))
        o.append(_t(W - 8, bot + 92, "aqueous x_{i+2} from settler i+2", 10, "end", AQ_LINE))
        o.append(_t(44, bot + 40, "to mixer i−2", 10, "start", AQ_LINE))
        # one label per stream, on its own line
        o.append(_t(455, 64, "organic y_{i−1}: settler i−1 → mixer i", 10, "middle", ORG_LINE))
        o.append(_t(815, 64, "organic y_{i}: settler i → mixer i+1", 10, "middle", ORG_LINE))
        o.append(_t(250, bot + 92, "← aqueous x_{i}: settler i → mixer i−1 (underflow)", 10, "middle", AQ_LINE))
        o.append(_t(930, bot + 40, "← aqueous x_{i+1}: settler i+1 → mixer i", 10, "middle", AQ_LINE))
        # legend
        ly = H - 22
        o.append(f'<rect x="20" y="{ly - 10}" width="14" height="12" fill="url(#disp)" stroke="{INK2_D}" stroke-width="0.5"/>')
        o.append(_t(40, ly, "dispersion (droplets)", 10, "start", INK2_D))
        o.append(f'<line x1="190" y1="{ly - 4}" x2="220" y2="{ly - 4}" stroke="{ORG_LINE}" stroke-width="2.2"/>')
        o.append(_t(226, ly, "organic stream (moves to higher stage numbers)", 10, "start", INK2_D))
        o.append(f'<line x1="520" y1="{ly - 4}" x2="550" y2="{ly - 4}" stroke="{AQ_LINE}" stroke-width="2.2"/>')
        o.append(_t(556, ly, "aqueous stream (moves to lower stage numbers)", 10, "start", INK2_D))
        o.append(_t(1080, ly, "M = agitator motor · vertical bars = weirs", 10, "end", INK2_D))
        o.append("</svg>")
        return "".join(o)

    def cascade_overview_svg(example=""):
        """Panel (b): the whole cascade with stage numbers, sections and every stream."""
        W, H = 1100, 490
        o = _svg_open(W, H, "Extraction and scrub cascade with stage and stream names")
        o.append(_t(20, 26, "(b) The extraction / scrub cascade: stages and streams", 14, "start", weight="600"))
        labels = ["1", "2", "…", "n (feed)", "n + 1", "…", "n + m"]
        sect = ["E", "E", "E", "E", "S", "S", "S"]
        x0, pitch, bw = 170, 115, 84
        top, bot = 175, 285
        mid = (top + bot) / 2
        yo, ya = top + 28, bot - 28
        xs = [x0 + i * pitch for i in range(len(labels))]
        for x, lab, sc in zip(xs, labels, sect):
            if lab == "…":
                o.append(_t(x + bw / 2, mid + 5, "· · ·", 18, col=INK2_D))
                continue
            o.append(f'<rect x="{x}" y="{top}" width="{bw}" height="{mid - top}" fill="{ORG_FILL}" stroke="{INK_D}" stroke-width="1.3"/>')
            o.append(f'<rect x="{x}" y="{mid}" width="{bw}" height="{bot - mid}" fill="{AQ_FILL}" stroke="{INK_D}" stroke-width="1.3"/>')
            o.append(_t(x + bw / 2, bot + 18, f"Stage {lab}", 11, weight="600"))
            o.append(_t(x + bw / 2, top + 16, "organic", 9, col=INK2_D))
            o.append(_t(x + bw / 2, bot - 8, "aqueous", 9, col=INK2_D))
        # inter-stage arrows: organic forward on top, aqueous backward below
        for i in range(len(xs) - 1):
            a, b = xs[i] + bw, xs[i + 1]
            o.append(_path(f"M{a},{yo} L{b - 2},{yo}", ORG_LINE, "ao", 2))
            o.append(_path(f"M{b},{ya} L{a + 2},{ya}", AQ_LINE, "aa", 2))
        # section brackets
        for i0, i1, t1, t2, shift in ((0, 3, "Extraction section: n stages, i = 1 … n (pH_{ext})", "aqueous flow L = W + F", -40),
                                      (4, 6, "Scrub section: m stages, i = n+1 … n+m (pH_{scr})", "aqueous flow L = W", 0)):
            xa, xb = xs[i0], xs[i1] + bw
            o.append(f'<path d="M{xa},{top - 40} L{xa},{top - 48} L{xb},{top - 48} L{xb},{top - 40}" fill="none" stroke="{INK2_D}"/>')
            o.append(_t((xa + xb) / 2 + shift, top - 70, t1, 11))
            o.append(_t((xa + xb) / 2 + shift, top - 55, t2, 10, col=INK2_D))
        # feed into stage f
        xf = xs[3] + bw / 2
        o.append(_path(f"M{xf},{top - 120} L{xf},{top - 2}", INK_D, "ak", 2.4))
        o.append(_t(xf + 8, top - 112, "Feed F, c_{F} (light + heavy rare earths, aqueous)", 11, "start", weight="600"))
        # left end: fresh solvent in (organic), raffinate out (aqueous)
        o.append(_path(f"M20,{yo} L{xs[0] - 2},{yo}", ORG_LINE, "ao", 2.6))
        o.append(_t(20, yo - 10, "Fresh (barren) organic S", 11, "start", ORG_LINE, "600"))
        o.append(_path(f"M{xs[0]},{ya} L20,{ya}", AQ_LINE, "aa", 2.6))
        o.append(_t(20, ya + 20, "Raffinate", 11, "start", AQ_LINE, "600"))
        o.append(_t(20, ya + 34, "light product, flow W + F", 10, "start", INK2_D))
        # right end: loaded organic out, scrub liquor in
        xr = xs[-1] + bw
        o.append(_path(f"M{xr},{yo} L{W - 20},{yo}", ORG_LINE, "ao", 2.6))
        o.append(_t(W - 20, yo - 10, "Loaded organic (extract)", 11, "end", ORG_LINE, "600"))
        o.append(_t(W - 20, yo + 18, "heavy product, flow S", 10, "end", INK2_D))
        o.append(_path(f"M{W - 20},{ya} L{xr + 2},{ya}", AQ_LINE, "aa", 2.6))
        o.append(_t(W - 20, ya + 20, "Scrub liquor W", 11, "end", AQ_LINE, "600"))
        o.append(_t(W - 20, ya + 34, "dilute acid", 10, "end", INK2_D))
        # solvent loop through stripping (not modelled), dashed
        ys_ = bot + 95
        o.append(_path(f"M{xr + 22},{yo} L{xr + 22},{ys_} L{W - 230},{ys_}", ORG_LINE, "ao", 1.6, "6,4"))
        o.append(f'<rect x="{W - 400}" y="{ys_ - 22}" width="170" height="44" fill="#ffffff" stroke="{INK2_D}" stroke-dasharray="6,4"/>')
        o.append(_t(W - 315, ys_ - 4, "Stripping (strong acid)", 11))
        o.append(_t(W - 315, ys_ + 12, "not modelled", 9, col=INK2_D))
        o.append(_path(f"M{W - 400},{ys_} L150,{ys_} L150,{yo + 4}", ORG_LINE, "ao", 1.6, "6,4"))
        o.append(_t(240, ys_ - 8, "regenerated organic recycled to stage 1 (solvent loop, not modelled)", 10, "start", ORG_LINE))
        o.append(_path(f"M{W - 370},{ys_ + 60} L{W - 370},{ys_ + 24}", INK2_D, "ak", 1.4, "4,3"))
        o.append(_t(W - 378, ys_ + 56, "strip acid in", 9, "end", INK2_D))
        o.append(_path(f"M{W - 260},{ys_ + 24} L{W - 260},{ys_ + 60}", INK2_D, "ak", 1.4, "4,3"))
        o.append(_t(W - 252, ys_ + 56, "heavy-element strip liquor → precipitation", 9, "start", INK2_D))
        if example:
            o.append(_t(20, H - 10, example, 10, "start", INK2_D))
        o.append("</svg>")
        return "".join(o)

    return cascade_overview_svg, mixer_settler_detail_svg


@app.cell
def _(np):
    # --------------------------------------------------------------- P&ID drawing
    # Builds an SVG piping & instrumentation diagram of the cascade: one
    # mixer-settler box per stage (organic layer on top, aqueous below) with bars
    # for the light and heavy element, the process streams, and ISA-style
    # instrument bubbles for every control loop. Hover a stage for exact values.
    from html import escape as _esc

    def stage_trend(u_now, u_prev, dt_h, threshold=0.02):
        """+1 / -1 / 0 per stage: total metal held in the stage's settler rising,
        falling, or steady (relative change above `threshold` per hour)."""
        if u_prev is None or dt_h <= 0:
            return np.zeros(u_now.shape[1] // 4, int)
        tot_now = (u_now[:, 2::4] + u_now[:, 3::4]).sum(axis=0)
        tot_prev = (u_prev[:, 2::4] + u_prev[:, 3::4]).sum(axis=0)
        rate = (tot_now - tot_prev) / dt_h / np.maximum(np.maximum(tot_now, tot_prev), 1e-9)
        return np.where(rate > threshold, 1, np.where(rate < -threshold, -1, 0))

    def _bubble(x, y, tag, sub="", active=True, r=19, sub_at=None, anchor="middle"):
        """ISA instrument bubble; the horizontal line means 'control-room (DCS) mounted'.
        `sub` is an optional reading, drawn below the bubble or at `sub_at` = (x, y)."""
        sx, sy = sub_at if sub_at else (x, y + r + 12)
        col = "#0b0b0b" if active else "#b5b3ad"
        a, b_ = (tag.split("-") + [""])[:2]
        return (f'<g><circle cx="{x}" cy="{y}" r="{r}" fill="#ffffff" stroke="{col}" stroke-width="1.5"/>'
                f'<line x1="{x - r}" y1="{y}" x2="{x + r}" y2="{y}" stroke="{col}" stroke-width="1"/>'
                f'<text x="{x}" y="{y - 5}" font-size="10" text-anchor="middle" fill="{col}" font-weight="600">{_esc(a)}</text>'
                f'<text x="{x}" y="{y + 12}" font-size="9" text-anchor="middle" fill="{col}">{_esc(b_)}</text>'
                + (f'<text x="{sx}" y="{sy}" font-size="9" text-anchor="{anchor}" fill="#52514e">{_esc(sub)}</text>' if sub else "")
                + "</g>")

    def _valve(x, y, active=True):
        """Control-valve bow-tie on a horizontal line."""
        col = "#0b0b0b" if active else "#b5b3ad"
        return (f'<path d="M{x - 7},{y - 6} L{x + 7},{y + 6} L{x + 7},{y - 6} L{x - 7},{y + 6} Z" '
                f'fill="#ffffff" stroke="{col}" stroke-width="1.3"/>')

    def _signal(points, active=True):
        """Dashed instrument signal line."""
        col = "#52514e" if active else "#cfcdc6"
        pts = " ".join(f"{x},{y}" for x, y in points)
        return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="5,3"/>'

    def pid_svg(plant, u, colors, scale_aq, scale_org, flows, ctrl, time_label="", trend=None):
        """Return the P&ID as an SVG string.

        plant  : dict from make_plant (N, n_ext, light, heavy, pH values)
        u      : (2, 4N) state [xm, ym, xs, ys per stage] for light (0) and heavy (1)
        scale_*: concentration (mmol/L) that fills a layer's full bar height
        flows  : dict S, W, F (actual flows at this instant, L/min)
        ctrl   : dict mode ('MAN', 'AUTO', 'AUTO+FF'), pv, meas, sp, delay (min)
        trend  : optional +1/-1/0 per stage from stage_trend()"""
        N, f = plant["N"], plant["n_ext"]
        light, heavy = plant["light"], plant["heavy"]
        W_svg, H_svg = 1100, 560
        x0, x1 = 190, W_svg - 190                    # stage area
        pitch = (x1 - x0) / N
        bw = pitch * 0.78                            # box width
        top, mid, bot = 200, 285, 370                # organic layer top..mid, aqueous mid..bot
        yo, ya = (top + mid) / 2, (mid + bot) / 2    # organic / aqueous stream levels
        cx = lambda n: x0 + (n - 0.5) * pitch        # centre of stage n (1-based)
        out = [f'<svg viewBox="0 0 {W_svg} {H_svg}" width="100%" xmlns="http://www.w3.org/2000/svg" '
               f'font-family="Inter, Helvetica, Arial, sans-serif" role="img" '
               f'aria-label="P&amp;ID of a {N}-stage extraction/scrub cascade">',
               f'<rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#fcfcfb"/>',
               '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#0b0b0b"/></marker></defs>']
        mode = ctrl.get("mode", "MAN")
        auto, ff = mode != "MAN", mode == "AUTO+FF"

        # ---- section brackets and pH controllers
        flow_mode = ctrl.get("flow_mode", "ideal")
        ph_mode = ctrl.get("ph_mode", "ideal")
        ph_live = ph_mode != "ideal"
        for lo_n, hi_n, name, ph, tag in ((1, f, "Extraction", plant["pH_ext"], "pHIC-201"),
                                          (f + 1, N, "Scrub", plant["pH_scr"], "pHIC-202")):
            if hi_n < lo_n:
                continue
            xa, xb = cx(lo_n) - bw / 2, cx(hi_n) + bw / 2
            out.append(f'<path d="M{xa},{top - 22} L{xa},{top - 30} L{xb},{top - 30} L{xb},{top - 22}" '
                       f'fill="none" stroke="#52514e" stroke-width="1"/>')
            if name == "Extraction":
                ph_txt = (f"pH {ctrl.get('ph', ph):.2f} (SP {ph:.2f})" if ph_live else f"pH {ph:.2f}")
                # left-aligned title; the dosing lines enter just left of the feed line
                out.append(f'<text x="{xa + 4}" y="{top - 36}" font-size="11" text-anchor="start" fill="#0b0b0b">'
                           f'Extraction · stages {lo_n}–{hi_n} · {_esc(ph_txt)}</text>')
                bx = xa + 22
                out.append(_bubble(bx, top - 80, tag, "", active=ph_mode == "split"))
                # split-range relay FY-201 and the two dosing valves
                fx = bx + 50
                x_ac = max(cx(f) - 58, bx + 96)
                x_al = x_ac + 34
                out.append(_bubble(fx, top - 80, "FY-201", "", active=ph_mode == "split", r=16))
                out.append(_signal([(bx + 19, top - 80), (fx - 16, top - 80)], active=ph_mode == "split"))
                acid, alk = ctrl.get("acid", 0.0), ctrl.get("alk", 0.0)
                for xv, reag, pct, side in ((x_ac, "HCl", acid, "A"), (x_al, "NaOH", alk, "B")):
                    on = ph_live and pct > 0.05
                    col = "#0b0b0b" if ph_live else "#b5b3ad"
                    # start below FT-102 (whose bubble ends at y = 81)
                    out.append(f'<line x1="{xv}" y1="100" x2="{xv}" y2="{top - 31}" stroke="{col}" '
                               f'stroke-width="{2 if on else 1.2}" marker-end="url(#ah)"/>')
                    out.append(f'<text x="{xv}" y="96" font-size="9" text-anchor="middle" fill="{col}">{reag}</text>')
                    out.append(f'<path d="M{xv - 6},{top - 87} L{xv + 6},{top - 73} L{xv - 6},{top - 73} L{xv + 6},{top - 87} Z" '
                               f'fill="#ffffff" stroke="{col}" stroke-width="1.3"/>')
                    if ph_live:   # acid label left of its line, alkali label right of its line
                        out.append(f'<text x="{xv - 6 if side == "A" else xv + 6}" y="{top - 89}" font-size="8" '
                                   f'text-anchor="{"end" if side == "A" else "start"}" fill="{col}">'
                                   f'FV-201{side} {pct:.0f} %</text>')
                out.append(_signal([(fx + 16, top - 80), (x_ac - 6, top - 80)], active=ph_mode == "split"))
                out.append(_signal([(fx, top - 64), (fx, top - 58), (x_al + 12, top - 58), (x_al + 12, top - 80),
                                    (x_al + 6, top - 80)], active=ph_mode == "split"))
                if ph_mode == "split":
                    lab = [f"pH {ctrl.get('ph', ph):.2f} · SP {ph:.2f}",
                           f"out {ctrl.get('u_ph', 50):.0f} % → {'acid' if ctrl.get('u_ph', 50) < 50 else 'alkali'}",
                           "split range: 0–50 % acid, 50–100 % alkali"]
                elif ph_mode == "manual":
                    lab = [f"pH {ctrl.get('ph', ph):.2f} · SP {ph:.2f}", "MANUAL: valves fixed"]
                else:
                    lab = ["pH ideal (fixed)", "split-range loop not simulated"]
                for i_, t_ in enumerate(lab):
                    out.append(f'<text x="{bx - 24}" y="{top - 96 + 11 * i_}" font-size="8.5" text-anchor="end" '
                               f'fill="#52514e">{_esc(t_)}</text>')
            else:
                out.append(f'<text x="{(xa + xb) / 2}" y="{top - 36}" font-size="11" text-anchor="middle" fill="#0b0b0b">'
                           f'{name} section · stages {lo_n}–{hi_n} · pH {ph:.2f}</text>')
                bx = xb - 22
                out.append(_bubble(bx, top - 80, tag, ""))
                out.append(f'<text x="{bx - 24}" y="{top - 84}" font-size="9" text-anchor="end" '
                           f'fill="#52514e">acid/alkali dosing (ideal)</text>')
                out.append(_signal([(bx, top - 61), (bx, top - 30)]))

        # ---- stages
        tr = trend if trend is not None else np.zeros(N, int)
        hl = (mid - top) - 8                          # max bar height in a layer
        for n in range(1, N + 1):
            s = n - 1
            xs_ = u[:, 4 * s + 2]                      # settler aqueous (light, heavy)
            ys_ = u[:, 4 * s + 3]                      # settler organic
            xm_, ym_ = u[:, 4 * s], u[:, 4 * s + 1]
            share = 100 * xs_[1] / max(xs_.sum(), 1e-12)
            tip = (f"Stage {n} ({'extraction' if n <= f else 'scrub'}{', feed stage' if n == f else ''})\n"
                   f"Settler organic: {light} {ys_[0]:.2f}, {heavy} {ys_[1]:.2f} mmol/L\n"
                   f"Settler aqueous: {light} {xs_[0]:.2f}, {heavy} {xs_[1]:.2f} mmol/L\n"
                   f"Mixer aqueous:   {light} {xm_[0]:.2f}, {heavy} {xm_[1]:.2f} mmol/L\n"
                   f"Mixer organic:   {light} {ym_[0]:.2f}, {heavy} {ym_[1]:.2f} mmol/L\n"
                   f"Heavy share of aqueous metal: {share:.1f} %")
            xl = cx(n) - bw / 2
            out.append(f'<g class="stage"><title>{_esc(tip)}</title>')
            out.append(f'<rect x="{xl}" y="{top}" width="{bw}" height="{mid - top}" fill="#f4efe1" stroke="#52514e" stroke-width="1"/>')
            out.append(f'<rect x="{xl}" y="{mid}" width="{bw}" height="{bot - mid}" fill="#e7eff6" stroke="#52514e" stroke-width="1"/>')
            barw = bw * 0.36
            for j, (vals, y_base, sc) in enumerate(((ys_, mid - 4, scale_org), (xs_, bot - 4, scale_aq))):
                for e in range(2):
                    h = min(hl, hl * vals[e] / max(sc, 1e-12))
                    bx_ = xl + bw * (0.1 + 0.44 * e)
                    out.append(f'<rect x="{bx_:.2f}" y="{y_base - h:.2f}" width="{barw:.2f}" height="{h:.2f}" '
                               f'fill="{colors[light if e == 0 else heavy]}" rx="1"/>')
            out.append("</g>")
            if N <= 30 or n % max(1, N // 15) == 0 or n in (1, f, N):
                out.append(f'<text x="{cx(n)}" y="{bot + 14}" font-size="9" text-anchor="middle" fill="#52514e">{n}</text>')
            if tr[n - 1] != 0:
                sym, col = ("▲", "#b4521f") if tr[n - 1] > 0 else ("▼", "#2a78d6")
                out.append(f'<text x="{cx(n)}" y="{top - 6}" font-size="10" text-anchor="middle" fill="{col}">{sym}</text>')
            # inter-stage streams: organic to the right, aqueous to the left
            if n < N:
                gx0, gx1 = cx(n) + bw / 2, cx(n + 1) - bw / 2
                out.append(f'<line x1="{gx0}" y1="{yo}" x2="{gx1}" y2="{yo}" stroke="#0b0b0b" stroke-width="1.2"/>')
                out.append(f'<line x1="{gx1}" y1="{ya}" x2="{gx0}" y2="{ya}" stroke="#0b0b0b" stroke-width="1.2"/>')

        # ---- feed line with FT-102 (and ratio relay FY-102)
        xf = cx(f)
        out.append(f'<line x1="{xf}" y1="40" x2="{xf}" y2="{top}" stroke="#0b0b0b" stroke-width="2" marker-end="url(#ah)"/>')
        out.append(f'<text x="{xf + 8}" y="40" font-size="11" fill="#0b0b0b">Feed F = {flows["F"]:.2f} L/min '
                   f'({light}+{heavy}, {plant["cF"]:.0f} mmol/L)</text>')
        out.append(f'<line x1="{xf}" y1="62" x2="{xf - 30}" y2="62" stroke="#52514e" stroke-width="1"/>')
        out.append(_bubble(xf - 50, 62, "FT-102", ""))

        # ---- solvent inlet (left, organic level) with FIC-101 and valve
        out.append(f'<line x1="20" y1="{yo}" x2="{cx(1) - bw / 2}" y2="{yo}" stroke="#0b0b0b" stroke-width="2" marker-end="url(#ah)"/>')
        out.append(f'<text x="20" y="{yo - 8}" font-size="11" fill="#0b0b0b">Fresh solvent S</text>')
        out.append(_valve(120, yo))
        fic_on = flow_mode != "single"
        out.append(_bubble(120, yo - 62, "FIC-101", "", active=fic_on))
        out.append(_signal([(120, yo - 43), (120, yo - 26 if not fic_on else yo - 6)], active=fic_on))
        s_sp = ctrl.get("S_sp", flows["S"])
        fl1 = f"S = {flows['S']:.2f} L/min · SP {s_sp:.2f}"
        fl2 = {"cascade": "CASCADE: AIC-101 sets FIC-101 SP",
               "single": "SINGLE LOOP: AIC-101 drives valve",
               "ideal": "flow loop ideal (S = SP)"}[flow_mode]
        fl3 = f"valve {ctrl.get('valve', 50.0):.1f} %" + (f" · supply {100 * ctrl['supply']:.0f} %"
                                                          if ctrl.get("supply", 1.0) != 1.0 else "")
        for i_, t_ in enumerate((fl1, fl3, fl2)):
            out.append(f'<text x="24" y="{yo + 20 + 11 * i_}" font-size="8.5" fill="#52514e">{_esc(t_)}</text>')
        # ratio feedforward FT-102 -> FY-102 (x) -> FIC-101 setpoint
        out.append(_bubble(45, 62, "FY-102", "S/F ratio", active=ff, sub_at=(68, 94), anchor="start"))
        out.append(_signal([(xf - 69, 62), (64, 62)], active=ff))
        out.append(_signal([(45, 81), (45, yo - 62), (101, yo - 62)], active=ff))

        # ---- raffinate outlet (left, aqueous level) with AT-101 -> AIC-101 -> FIC-101
        out.append(f'<line x1="{cx(1) - bw / 2}" y1="{ya}" x2="20" y2="{ya}" stroke="#0b0b0b" stroke-width="2" marker-end="url(#ah)"/>')
        out.append(f'<text x="20" y="{ya + 18}" font-size="11" fill="#0b0b0b">Raffinate ({light} product)</text>')
        out.append(f'<line x1="140" y1="{ya}" x2="140" y2="{ya + 50}" stroke="#52514e" stroke-width="1"/>')
        out.append(_bubble(140, ya + 69, "AT-101", f"delay {ctrl.get('delay', 0):.0f} min",
                           sub_at=(115, ya + 73), anchor="end"))
        aic_txt = (f"PV {ctrl['pv']:.2f} % · meas {ctrl['meas']:.2f} % · SP {ctrl['sp']:.2f} %"
                   if ctrl.get("pv") is not None else "")
        out.append(_bubble(70, ya + 150, "AIC-101", "", active=auto))
        out.append(f'<text x="20" y="{ya + 186}" font-size="9" fill="#52514e">{_esc(aic_txt)}</text>')
        out.append(f'<text x="20" y="{ya + 198}" font-size="9" fill="{"#0b0b0b" if auto else "#b4521f"}" '
                   f'font-weight="600">{_esc({"MAN": "MANUAL (loop open)", "AUTO": "AUTO (PI)", "AUTO-P": "AUTO (P only)", "AUTO+FF": "AUTO (PI) + ratio FF"}.get(mode, mode))}</text>')
        out.append(_signal([(140, ya + 88), (140, ya + 150), (89, ya + 150)]))
        if flow_mode == "single":   # master output bypasses FIC-101 and goes straight to the valve
            out.append(_signal([(51, ya + 150), (12, ya + 150), (12, yo - 24), (120, yo - 24), (120, yo - 7)],
                               active=auto))
        else:                       # cascade: master output is the slave's setpoint
            out.append(_signal([(51, ya + 150), (12, ya + 150), (12, yo - 85), (101, yo - 70)], active=auto))

        # ---- extract outlet (right, organic level) and scrub inlet with FIC-103
        xr = cx(N) + bw / 2
        out.append(f'<line x1="{xr}" y1="{yo}" x2="{W_svg - 20}" y2="{yo}" stroke="#0b0b0b" stroke-width="2" marker-end="url(#ah)"/>')
        out.append(f'<text x="{W_svg - 20}" y="{yo - 8}" font-size="11" text-anchor="end" fill="#0b0b0b">Loaded organic → extract ({heavy})</text>')
        out.append(f'<line x1="{W_svg - 20}" y1="{ya}" x2="{xr}" y2="{ya}" stroke="#0b0b0b" stroke-width="2" marker-end="url(#ah)"/>')
        out.append(f'<text x="{W_svg - 20}" y="{ya + 18}" font-size="11" text-anchor="end" fill="#0b0b0b">Scrub liquor W</text>')
        out.append(_valve(W_svg - 110, ya))
        out.append(_bubble(W_svg - 110, ya + 69, "FIC-103", f"W = {flows['W']:.2f} L/min"))
        out.append(_signal([(W_svg - 110, ya + 50), (W_svg - 110, ya + 6)]))
        # interface level control, drawn once on the last settler (one per settler in practice)
        out.append(_bubble(xr + 40, mid - 2, "LIC-1xx", "", r=15))
        out.append(f'<text x="{xr + 40}" y="{mid + 26}" font-size="8" text-anchor="middle" fill="#52514e">each settler</text>')

        # ---- legend
        ly = H_svg - 52
        out.append(f'<text x="200" y="{ly}" font-size="11" fill="#0b0b0b" font-weight="600">{_esc(time_label)}</text>')
        items = [(colors[light], f"{light} (light)"), (colors[heavy], f"{heavy} (heavy)"),
                 ("#f4efe1", f"organic layer, full bar = {scale_org:.0f} mmol/L"),
                 ("#e7eff6", f"aqueous layer, full bar = {scale_aq:.0f} mmol/L")]
        lx = 200
        for colr, txt in items:
            out.append(f'<rect x="{lx}" y="{ly + 12}" width="12" height="12" fill="{colr}" stroke="#52514e" stroke-width="0.5"/>'
                       f'<text x="{lx + 17}" y="{ly + 22}" font-size="10" fill="#52514e">{_esc(txt)}</text>')
            lx += 40 + 6.2 * len(txt)
        out.append(f'<text x="200" y="{ly + 42}" font-size="10" fill="#52514e">○ instrument (line = control room) · '
                   '– – – signal · ⋈ control valve · ▲/▼ stage metal rising/falling &gt; 2 %/h · greyed = not active · '
                   'hover a stage for values</text>')
        out.append("</svg>")
        return "".join(out)

    return pid_svg, stage_trend


@app.cell
def _(Figure):
    # ---------------------------------------------------------- plotting helpers
    # Fixed categorical colour per element (never re-ordered); every line also
    # carries a direct label, so identity never depends on colour alone.
    COLORS = {"La": "#2a78d6", "Ce": "#eb6834", "Pr": "#1baf7a",
              "Nd": "#eda100", "Sm": "#e87ba4", "Y": "#008300"}
    INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    ACCENT1, ACCENT2 = "#2a78d6", "#eb6834"

    def new_figure(ncols=1, width=7.5, height=3.6):
        fig = Figure(figsize=(width, height), dpi=110, facecolor=SURFACE, layout="constrained")
        axes = fig.subplots(1, ncols, squeeze=False)[0]
        for ax in axes:
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
        return fig, axes

    def label_axes(ax, title, xlabel, ylabel):
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(xlabel, fontsize=9, color=INK2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)

    return ACCENT1, ACCENT2, COLORS, INK, INK2, label_axes, new_figure


# ============================================================================
# PAGE 1: Project Background
# ============================================================================
@app.cell(hide_code=True)
def _():
    # The process flow diagram (Figure P1) is generated by figures/make_pfd.py in the
    # repository (figures/ree_process_flow.svg and .png). A gzip + base64 copy of the
    # SVG is embedded here so the page works in molab and in the WebAssembly export
    # without any extra files.
    import base64 as _b64
    import gzip as _gz

    _PFD_SVG_GZ_B64 = (
        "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"
    )
    pfd_svg = _gz.decompress(_b64.b64decode(_PFD_SVG_GZ_B64)).decode("utf-8")
    return (pfd_svg,)


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[0])
    mo.md(
        r"""
## 1 · Project Background

This page explains what this project is, how it was planned and built with AI, why rare earths matter, what the
notebook covers, and what was learned. The technical material is on page 2 (Technical Background), the simulations on
page 3 (Interactive lab), all the code on page 4, full attribution and references on page 5, the AI critique on page 6,
and the video presentation with its transcript on page 7.

**How this page covers the assignment**

| Assignment item | Where it is covered |
|---|---|
| Overview | 1.1, 1.6 Why rare earths matter, 1.7 Scope and Figure P1 |
| Demo what you/AI created | Page 3 (Interactive lab), including the Lab 11 P&ID; Figure P1; route in 1.10 |
| Clearly an AI project exploring AI capabilities | 1.1 and 1.5 |
| Process: AI models, local/cloud services, prompts | 1.3, with the full prompt log |
| Planning and iteration steps: your guidance and reasoning | 1.2 and 1.4 |
| Key technical details related to the course | Page 2 (full detail) and 1.8 (summary) |
| What you learned and want to learn next | 1.9 |
| Attribution and references | Page 5 |
| YouTube video of the presentation, linked on the website | Page 7 (Video Presentation), 7.1 |
| Verbatim YouTube auto-generated transcript | Page 7 (Video Presentation), 7.2 |
| Critique by a different AI model; accept/reject decisions | Page 6 (AI critique), 6.1–6.2 |
| Implement with at least two AI models and compare | 1.2 (Sonnet 5.5 prototype, Opus 5.5 notebook) and 6.3 (numeric comparison of outcomes) |


### 1.1 · An AI-generated project
**This project was generated by artificial intelligence.** The notebook's text, equations, simulations, tests, figures
and web export were written by **Anthropic's Claude**, a large language model, working through **Claude Code** in a
cloud session. The author directed the work through a series of written prompts: they set the scope and the
reference values to reproduce, asked for changes and reviewed the results.

> **Models:** Claude Sonnet 5.5 (planning and prototype) and Claude Opus 5.5 (build, in Claude Code).

**How it was produced.** The project was built iteratively in conversation. Each request (for example "make the background
textbook-level", "add cascade and split-range control", "use n and m for the stages") was turned into code and text by
the AI. The AI then ran the automated test suite (page 4; currently over 90 checks against reference values and
physical laws), opened every page in a browser to check that it rendered, and committed the result to GitHub.

**What that means for the reader.**
* The models are **teaching models**. Values that are estimates rather than literature data are flagged where they are
  used, and the assumptions are listed in chapters A9 and B17 on page 2.
* The literature was consulted only through **search-engine excerpts**, because direct page access was blocked in the
  AI's working environment. Background theory was written from the model's training knowledge. Page 5 lists every source
  and how it was used.
* Everything that can be computed is tested, but the text should still be checked against course material before it is
  relied on.
* The author's own contribution is recorded on page 5.

"""
    )
    return


@app.cell(hide_code=True)
def _():
    # The original prototype (prototype/Rare_Earth_Separation_Lab.html in the repository),
    # embedded as gzip + base64 so it can be downloaded from the page in molab and on the
    # exported website. It is the author's file, unchanged.
    import base64 as _base64
    import gzip as _gzip

    _PROTO_GZ_B64 = (
        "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"
        "gCixELt2BXnI4ht7rsQ6iSmNcVNaP8XpkeC+jf5G9YgLTMhXMowvpsm/ARjzLp8QkYZqT2JeKM+cR3L7FJ6gXab1i+i9+gBe"
        "SQgwvCxFAMyE4Uugx8sGndDBEw4N+Ic9oDUA/9ADHWNo5JOcP+KQwD/0gGcWGvAP+xLgl4A/4KJHPuYPXfwCI6geAAqG5q2/"
        "uK7sbfPDe88v+aHFbhkcLq6wNr7whsNz5LQ3oCYx3bXeoFviGrR+v+QF8chc5tPZSF0AMXpreqB0TIuODJVWjMN7ZB21N4h5"
        "pqBImpverOPIkllLJKmoKyuvI8Lz9bnV/9P++XXNS3ms7Qs3GIIjfw9JecGf3OUbz9l7bp76zt6B+S519g7Ni6Gz3zEvJ85+"
        "1/zR2TlcyXzH376h8ty9yGwws6GieOzC4zvpfGQ78AigxOMuPAJM8bgHjz/Kp32jIVs5fyOid2hongNrg+Oji+xNFE3w3WN2"
        "pMr0rw3ZmXcnr7+/dJGvGu/SzxfDhrO8dLrWofnB6Vi7e3g8yYanJIM/B2bk4xG+CB5Y7unGG+/zqV+qs0d1ulYX6+BFVlBn"
        "F6vsshqn/ud3aW2NDmvlEGscYI0D2UYFr+dqG7yG2sbF8PPlRKlhW7uljjzHCjtYYYdVuJx8/rHUwiHv+T6rYCsVnkmiAxsu"
        "Tx0Lir6CijvmtyeOTafFaEYy8QbViA4aw5S+NhY0FIZhXjh75gRYjeX7nuQv8TzlJL9wunTAzuHDYlJmI6fh/dwwb521SC0N"
        "4xUve21IFNk5O5faC4bzps4Osn31la8kSH4hE3RRigtW8/Kf37mNX//8v/z1P//1X/76n3798//265//91///H/8+ue//Prn"
        "//PXP//nhqTCNHEj9/gyx4mqCNRHhiEOBfIzgQMo9M/vrpqDa4OfcGjI1pL4zu4gmIbdAb8qOgI769c//9/Mp4IW9EgWHdlu"
        "1WHWRl234mX2Skmd9Zmx1GYuukks89Hs+PDQOjzck9mSG+zFlw2Z4VmJ4Ry7h4cvug5bMy8lsK5G0GTQO/XuXH0ctMLYaEcm"
        "DzPyrNjKHgklkzXUMIAfRi78aCeVKKU+OrKtvRe2MzraAUxGR89f7IEQGtuJmasJB2dKPDOM21i3Rcsl2/izBw70OGjiz230"
        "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"
        "9Ks0AQA="
    )
    prototype_html = _gzip.decompress(_base64.b64decode(_PROTO_GZ_B64))
    return (prototype_html,)


@app.cell(hide_code=True)
def _(PAGES, mo, nav, prototype_html):
    mo.stop(nav.value != PAGES[0])
    mo.vstack([
        mo.md(
            r"""
### 1.2 · Planning
The project was planned and built in three stages, all with Anthropic's Claude models. The author's prompts set the direction
at every stage.

**Stage 1: a prototype lab.** Initial planning was carried out in a separate conversation with Claude
(Claude Sonnet 5.5). It produced a **prototype lab**: a single self-contained web page (HTML and JavaScript,
no external libraries), and also the same lab as a marimo notebook in Python. Both have six interactive sections:
1. extraction vs pH, with a Ce(IV) switch;
2. separation factors between neighbours;
3. counter-current staging (Kremser);
4. a McCabe–Thiele diagram with a loading limit;
5. an extraction/scrub cascade for a chosen pair, with purity as stages are added;
6. residence time, start-up and disturbance response under a PI loop.

The prototype fixed the **core model** that the notebook still uses: the slope-3 distribution-ratio law and its idx
values, the loading capacity Q = C/6, the extraction/scrub stage balance, the mixer-plus-settler dynamic model, the four
disturbances and PI control of the solvent flow within ±50 %. It also listed its own model assumptions and sources.

**Stage 2: troubleshooting and a written plan.** The author tested the prototype, fixed problems and added detail. The
result was combined into one detailed written plan (the first prompt of stage 3). It covered:
* the platform: a marimo notebook with inline dependencies, running in molab and exported to GitHub Pages;
* the page structure;
* every governing equation;
* default cascade settings for each pair;
* a list of **reference values** the code had to reproduce (pH50 values, distribution ratios, McCabe–Thiele raffinates,
  the Pr|Nd cascade purity, mixer-settler residence times, settling time and the PI disturbance result);
* the attribution requirements;
* an instruction to run the tests before committing.

**Stage 3: build and extension in Claude Code.** The plan was carried out by Claude (Claude Opus 5.5)
working in Claude Code, which can write files, run code, use a browser and push to GitHub. The notebook was then extended
through a series of requests, listed with Brett's guidance and reasoning in 1.4.

At every step the AI ran the full test suite (106 checks at present) and opened each page in a browser before pushing.
Problems it found along the way were fixed and recorded in the commit history. Examples include pH clipping in the first
split-range model, a test tolerance on a valve that closes through a lag, and a distillation analogy that does not hold
for concentration-based McCabe–Thiele diagrams.

**From prototype to final notebook.**

| | Prototype (stage 1) | This notebook (stage 3) |
|---|---|---|
| Format | One HTML page with JavaScript | marimo notebook in Python; runs in molab and as a website |
| Lab | 6 sections | 12 sections plus an interactive P&ID |
| Background | Short explanations on each section | Two textbook-style parts (A1–A9, B1–B17) and this project page |
| Control | PI on solvent flow | P, PI, feedforward, cascade and split-range control; step test, tuning rules, stability margins |
| Code and tests | Code embedded in the page | All code shown on page 4, with an automated test suite |

You can download the original prototype below. Both versions are kept unchanged in the repository at
`prototype/Rare_Earth_Separation_Lab.html` and `prototype/prototype_notebook.py`. Their numerical results are compared
with this notebook in 6.3.
"""
        ),
        mo.download(data=prototype_html, filename="Rare_Earth_Separation_Lab_prototype.html", mimetype="text/html",
                    label="Download the stage 1 prototype lab (HTML)"),
    ])
    return


@app.cell(hide_code=True)
def _():
    # The author's prompts to Claude Code, verbatim except that model names are
    # replaced by "[model name]". Short follow-up questions about editing files
    # are omitted. Shown on page 1, section 1.3.
    PROMPT_LOG = [
        ('1 · The written plan (first prompt to Claude Code)',
         'Build a Python notebook as a single marimo file, notebook.py, with PEP 723 inline dependency metadata (marimo, numpy and one Pyodide-compatible plotting library only) so it runs unchanged in molab and exports with marimo export html-wasm; call it “Rare Earth Separation Lab”, with exactly four pages in this order. Page 1, “Concepts and governing equations”: explain in plain language and LaTeX how La, Ce, Pr, Nd, Sm and Y are separated by solvent extraction with PC88A/D2EHPA, using M³⁺ + 3(HA)₂ ⇌ M(HA₂)₃ + 3H⁺, log10 D = idx + 3(pH − 2.0) + 3·log10(C/0.5) with idx (relative to Nd) La −1.0792, Ce −0.4771, Pr −0.1761, Nd 0, Sm +0.8451, Y +2.4472 (adjacent factors Ce/La 4, Pr/Ce 2, Nd/Pr 1.5 from patent US 10,227,676; Sm/Nd = 7 and Y/Sm = 40 are teaching estimates, so research and cite real values and flag any you change), pH50 = 2 − idx/3 − log10(C/0.5), one-stage extraction 100E/(1+E) with E = D·O/A, a Ce(IV) switch adding +4 to log D for Ce (illustrative), Fenske N_min = ln(999²)/ln β, Kremser raffinate fraction (E−1)/(E^(N+1)−1) with the E < 1 ceiling, the McCabe–Thiele isotherm y = Dx/(1+Dx/Q) with Q = C/6 solved by bisection on the raffinate concentration, the steady extraction/scrub cascade (stages 1..N, fresh solvent S into stage 1, scrub W into stage N, feed F at stage nExt, aqueous flow W+F up to the feed stage and W after, D at extraction pH then scrub pH, balance S·D(n−1)x(n−1) − (S·D(n)+L(n))x(n) + L(n+1)x(n+1) = −F·cF·[n=f], tridiagonal per element, with a validity check that flags peak loading above Q), mixer-settler residence time τ = V/(S+L_n) with first-order transfer and approach η = τ_mix/(τ_mix+τ_mt), the dynamic model (each stage a perfectly mixed mixer with states xm, ym and transfer Vo·(D·xm − ym)/τ_mt, followed by a lumped settler with states xs, ys, phase volumes split by nominal flow ratio, solved by implicit Euler on a banded matrix with half-bandwidth 6, steady state from one huge-dt step, start-up purities masked until each product reaches 5% of its steady flow, ±1-point settling time), and the PI control loop (controlled variable heavy-element share in the raffinate through an analyzer dead time, manipulated variable solvent flow limited to ±50%, conditional-integration anti-windup, Kc = LG/|Kp| from a ±5% steady-state perturbation, four step disturbances: feed +20%, feed composition 50:50 → 60:40 heavy:light, extraction pH −0.05, scrub flow −20%), and state the assumptions (fixed pH per stage, constant D, ideal stages, no reflux, teaching-estimate τ_mt, volumes and controller limits). Page 2, “Interactive lab”: sliders and dropdowns driving live charts for six sections: % extracted vs pH; separation factors on a log axis with N_min; Kremser recovery vs stages; McCabe–Thiele with stair steps; the extraction/scrub cascade with pair selector, nExt, nScr, S, W and both pH values (defaults per pair: Pr|Nd 2.9, 0.45, 1.9, 1.8, 10+10 stages; La|Ce 2.9, 0.55, 2.2, 2.0, 4+4; Ce|Pr 2.9, 0.55, 2.0, 1.9, 8+8; La|Nd 2.9, 0.75, 2.2, 1.9, 4+4; Nd|Sm 2.9, 1.4, 1.9, 1.7, 3+3; Sm|Y 2.9, 0.95, 1.6, 1.1, 3+3) showing purities, recoveries and concentration profiles; and a dynamics-and-control section with feed flow, mixer volume, settler volume, τ_mt, residence-time bars per stage, start-up purity curves, disturbance selection, loop gain, integral time and analyzer delay, with open- versus closed-loop charts. Page 3, “Python code”: every function used on pages 1 and 2 (chemistry, Kremser, Fenske, McCabe–Thiele, cascade, banded solver, dynamics, control, tests), shown in full as readable, commented code blocks, with the tests runnable inside the notebook and a pass/fail table. Check these reference values: pH50 at C = 0.5 is La 2.360, Ce 2.159, Pr 2.059, Nd 2.000, Sm 1.718, Y 1.184; D at pH 2.3 is La 0.6619, Ce 2.648, Pr 5.295, Nd 7.943, Sm 55.60, Y 2224; Nd McCabe–Thiele (40 mmol/L, O/A 1, pH 2.3) gives raffinate 6.910, 1.122, 0.152, 0.019 mmol/L for N = 1 to 4; the default Pr|Nd cascade gives about 79.6% purity at equilibrium; and with F = 1 L/min, mixer 8 L, settler 40 L and τ_mt 12 s, the extraction-zone τ_mix is 1.84 min and τ_set 9.2 min, the scrub-zone values are 2.39 and 11.94 min, the hold-up is 960 L, steady purities are about 78.8%/78.1%, settling takes about 23 h, and a feed +20% disturbance moves the raffinate heavy-element share from 21.9% to 28.9% open loop while PI (LG 2, Ti 120 min, delay 10 min) cuts the peak deviation from 6.9 to about 1.8 points. Page 4, “Attribution”: state clearly that this is an AI-generated project, list the models and services used, list every reference with a link and whether it was read in full or only as a search excerpt, and leave a clearly marked placeholder for the author’s name and contribution. Also write a short README with the molab link template (https://molab.marimo.io/github/<username>/<repo>/blob/main/notebook.py), the export command marimo export html-wasm notebook.py -o docs --mode run and the GitHub Pages steps. Do not ask questions; make reasonable choices and note them on the attribution page. Run the tests and show me the pass/fail results before you commit, then commit notebook.py, the README and the docs/ export to this repo and push to main, and report what passed, what failed and the three weakest parts of the model.'),
        ('2 · Balance and coverage',
         'Everything that is in the interactive page needs to have its concepts discussed in the concepts and governing equations page. Also the goal of this project is to be 50/50 separations focused and process dynamics/control. I also want more background on liquid-liquid extraction and how it works'),
        ('3 · Textbook depth',
         'On the background I want there to be enough detail to explain it as if it was textbook, there is hardly any process controls aspects'),
        ('4 · Interactive P&ID',
         'can you add an interactive P&ID, that shows the controls, the number of stages that are changing and the concentration of REE in each stage'),
        ('5 · Rename and mixer-settler diagram',
         'Can you rename the concepts and governing equation page to bakcground, and can you add a diagram that shows how the mixer settlers are connected and the names of the stages and streams'),
        ('6 · Cascade and split-range control',
         'can you add cascade and split range control to the interactive P&ID and the interactive page. Also discuss how it works on the background page'),
        ('7 · Notation and operating lines',
         'Why is the numbering of stages not in n and m, and where is the equations for the operating line for McCabe-Thiele'),
        ('8 · Presentation length',
         'How long should this take to present in class'),
        ('9 · Process flow diagram',
         'Can you make a process flow diagram going from raw ore to then end of purification, dont put it in the code/website. And put the attribute in the bottom corner as I am going to put the diagram in a powerpoint bkaground presentation'),
        ('10 · Precipitation reagents',
         'cant your precipitate RE Oxides with ammonia and ammonium bicarbonate'),
        ('11 · Cracking and leaching',
         'is the cracking and leaching just acid digestion'),
        ('12 · Equipment sketches',
         'below each box can you have a small diagram of the unit operations'),
        ('13 · Equipment choices',
         'for product finishing cant it just be a filter belt instead of filter press and a normal calciner instead of a rotary calciner'),
        ('14 · Project Background page',
         'on the website change the background page to Technical Background, and add a new page before that called Project Background. On the project background, talk about how this is an AI generated project using Anthropic [model name], Add a section for planning which we can talk about next, then add a section on the importance of rare earth specifically the REEs used in the project, and then lastly the scope of the project including the process flow diagram that you created'),
        ('15 · Purification after separation',
         'on the process flow diagram shouldnt there be a step for purifying after the individual separations, where you would separate out the organic solvent and make for example Lanthanum nitrate?'),
        ('16 · Prototype and planning history',
         'The initial planning was conducted using Claude [model name] producing a prototype lab. After troubleshooting and adding more details a plan was synthesized and carried out by [model name] in Claude Code. This is the initial lab: [prototype HTML file attached]'),
        ('17 · Checking against the assignment',
         'This is what the assignment asks for, does it cover everything: Overview.  Demo what you/AI created.  Make it clear that it is an AI project exploring AI capabilities.  Explain the process, i.e., AI models, local/cloud services, prompts, etc., used to create it.  Focus on the planning, iteration steps where you provided guidance and your reasoning.  Explain key technical details of content related to this course and what you learned and what you want to learn more of in the future.  Attribution/references.'),
        ('18 · This page',
         'The prototype and intiital planning was done using the chat with [model name], My name is Brett Deyhle. Can you create another page for now with those 6 subsets so I can see them for now'),
        ('19 · Merge into Project Background',
         'I like most of the new page except under 6.2 there isnt going to be any slides. This can be added to the project background sheet, I still want the scope and why it matters though'),
        ('20 · Reasoning confirmed; conclusion and learning text',
         'The reasoning in 1.4 is spot on what I was looking for and is better written than I would have written it. Conclusion box 1.5: The AI was very productive at structuring technical work, when the direction was set. The AI always ran checks and if an issue persisted, pointed questions were asked. When I encountered a result that seemed incomplete or partially correct I reviewed it and pointed out the error. The learning section 1.9: What surprised me about rare earth separations was its general similarity to distillation with the use of the McCabe-Thiele, the Fenske equation, and the general flow. This topic has interested me for the past two years while completing my co-ops in alumina production which usually contains rare earth solutions. Different rare earth solutions would be utilized for different grades and I found it interesting how Lanthanum and Cerium can impact final product so alike and so different.  Through the project I was able to understand the process of how the separation is done for the REEs and better understand how to use AI as a tool for learning and troubleshooting. Section 1.3 I didnt use any local tools'),
        ('21 · What I want to learn next',
         'What I want to learn next 1.9: I would like to learn more about the stages before and after the liquid liquid extraction. The cracking and the leaching sounds very interesting and reminds me of acid digestion for ICP-OES/MS. The purification and the organic removal also seems interesting as I know the purification drives the cost of the final product.'),
        ('22 · AI critique page',
         'Could you add a new page at the end called AI critique. I used muse to ask for critiques and this is the critiques it gave: [the critique, reproduced on page 6] Just add this two the page and then lets talk abotu whether we should make the changes to the website. Also this is what the assignment called for and I decided to do it at the end bc I knew I was going to be knit picky: Projects should compare the outcomes using different AI models. After generating a plan from one model, have a different AI model critique and suggest improvements.  Justify your decisions on what to accept/reject.  Implement the plan using at least 2 different AI models and compare.'),
        ('23 · Accept/reject decisions',
         'I agree with your accept and deny and make sure to add that table to page. Muse is developed by Meta and it does not have specific model names it is a general model'),
        ('24 · Compare the outcomes of the two models',
         'yes  [in reply to the offer: "I can run your Sonnet 5.5 prototype\'s own code on the same reference cases (pH50, distribution ratios, cascade purity, start-up and the disturbance response) and add a numeric comparison table to page 6. Want me to do it?"]  Then: \'Here was the code from the intial prototype html: [the marimo/Python version of the prototype, kept as prototype/prototype_notebook.py]\''),
    ]
    return (PROMPT_LOG,)


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[0])
    mo.md(
        r"""
### 1.3 · Process: models, services and prompts
| Stage | Tool or service | Where it ran | Used for |
|---|---|---|---|
| Planning and prototype | Claude chat (claude.ai), Claude Sonnet 5.5 | Cloud (Anthropic) | Brainstorming, the prototype lab (an HTML page and a marimo notebook), troubleshooting, the written plan |
| Build and iteration | Claude Code, Claude Opus 5.5 | Cloud container managed by Anthropic, connected to GitHub | Writing code and text, running Python and the tests, browser checks, git commits |
| Literature search | Web search tool inside Claude Code | Cloud | Search excerpts for separation factors and IEA supply data |
| Critique | Muse, Meta's general AI model (no published version name) | Cloud (Meta) | Independent critique of the finished notebook (page 6) |
| Code hosting | GitHub, repository `BDCHE/RareEarthSeparations` | Cloud | Full version history (from 13 November 2026), files, editing model names |
| Running the notebook | molab | Cloud | Opens `notebook.py` directly from GitHub |
| Website | GitHub Pages + Pyodide | Cloud + the viewer's browser | Static WebAssembly export; Python runs in the browser |
| Inside the notebook | Python 3, marimo, NumPy, Matplotlib | Container, molab or browser | All models and charts |

**No local software or tools were used.** Everything ran in cloud services or in the browser.

**How the prompts were used.** Brett first used the chat to plan and prototype, then condensed everything into **one
detailed written plan** (prompt 1). The plan included equations, default settings, reference values to reproduce, and
rules (do not ask questions, note your choices, test before committing). After that, the prompts became **short and
targeted**. Several were **questions rather than instructions** ("Why is the numbering…", "can't you precipitate…",
"is the cracking… just acid digestion"). These led the AI to find and fix gaps itself. The full prompt log is below.
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, PROMPT_LOG, mo, nav):
    mo.stop(nav.value != PAGES[0])
    from html import escape as _escape
    mo.vstack([
        mo.md("**Prompt log** (Brett's prompts to Claude Code, verbatim. Model names are replaced by [model name], and "
              "short questions about editing the file are left out). Click a prompt to expand it."),
        mo.accordion({_t: mo.Html(f'<div style="white-space:pre-wrap;font-size:0.92em;line-height:1.45">'
                                  f'{_escape(_p)}</div>') for _t, _p in PROMPT_LOG}),
    ])
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[0])
    mo.md(
        r"""
### 1.4 · Iterations: Brett's guidance and reasoning
Prompt numbers match the log above. The reasoning column was drafted from Brett's prompts and confirmed by Brett.

| # | Brett's guidance | What changed | Brett's reasoning |
|---|---|---|---|
| 1 | Detailed written plan from the prototype | First build: four pages, 41/41 reference checks, website | I wanted a reproducible, testable version of the prototype that runs in molab and as a website, with known reference values so I could trust the numbers. |
| 2 | Cover every lab item in the background; 50/50 separations vs dynamics/control; more extraction background | Dynamics split into four lab sections; a background chapter for every lab section | The first version leaned towards separations, but the course weights dynamics and control equally, and some lab items were never explained. |
| 3 | Textbook depth; much more process control | Derivations and worked examples; Bode plot and margins; tuning rules; P/PI/feedforward modes | The background read like notes. To present it I needed the theory behind each chart, especially the control theory. |
| 4 | Interactive P&ID with controls, stages and concentrations | Animated P&ID (Lab 11) | To see the plant the way an engineer does: equipment, instruments and the state of every stage at once. |
| 5 | Rename the page; show how mixer-settlers connect | Figure A1 with stage and stream names | Stream directions and names were hard to follow from text alone. |
| 6 | Cascade and split-range control | Simulated inner loops in Labs 10–12, the P&ID and B13 | These are standard control structures in the course and they fit SX naturally (flow under composition; acid and alkali for pH). |
| 7 | Why not n/m notation? Where are the operating lines? | n/m notation everywhere; derived operating lines; cascade McCabe–Thiele diagram | The course uses n extraction and m scrub stages, and a McCabe–Thiele construction is incomplete without its operating lines. The AI then also found and fixed a wrong distillation analogy. |
| 8 | How long to present? | A timed presentation outline | Planning the class presentation. |
| 9 | Process flow diagram, ore to purification | Figure P1 | To place the SX step in the whole process for the audience. |
| 10 | Can't you precipitate with ammonia and ammonium bicarbonate? | Reagents corrected; carbonate route added | The diagram showed only oxalic acid, but I knew carbonate precipitation is widely used. |
| 11 | Is cracking and leaching just acid digestion? | Explanation of cracking routes vs leaching | Checking my own understanding of the front end of the process. |
| 12 | A small unit-operation sketch under each box | Equipment sketches in Figure P1 | To make every step concrete for the audience. |
| 13 | Belt filter and a normal calciner instead | Sketches changed | These are more typical choices for this product. |
| 14 | Project Background page with AI statement, planning, importance, scope | Page 1 | The assignment asks for an overview and the AI process, not only the technical content. |
| 15 | A purification step after separation (remove organic, make e.g. La nitrate) | Stripping & regeneration, organic removal and a salt-product branch added | The diagram skipped how the product gets out of the organic phase and into a saleable form. |
| 16 | Prototype file and planning history | Planning section 1.2, prototype kept and downloadable | So that the full process, including the planning stage, is documented. |
| 17–18 | Check against the assignment; draft the missing parts | A temporary draft page with the missing items | To make sure every assessed item is covered. |
| 19 | No slides; move the draft into Project Background, keeping why rare earths matter and the scope | Sections 1.3–1.5 and 1.8–1.10 of this page | The presentation will run from the website itself, so everything belongs on one project page. |
| 20 | Confirmed the reasoning; supplied the conclusion and learning text; no local tools | 1.4 confirmed; 1.5 and 1.9 in Brett's own words; 1.3 updated | Sections about my judgement and learning had to be written by me, not drafted by the AI. |
| 21 | Supplied "what I want to learn next" | 1.9 complete in Brett's own words | The last section that had to come from me. |
| 22 | Added a critique of the finished notebook from a second AI tool (Muse) | Page 6 (AI critique), decisions pending | The assignment asks for a different model to critique the work, and I wanted to be nit-picky at the end. |
| 23 | Agreed the accept/reject decisions; Muse identified as Meta's general model | Loading-consistent cascade, Kremser reconciliation, β sensitivity, robustness check and gain asymmetry implemented; decisions table on page 6 | Fix what can be checked and corrected in the model, and be open about what needs real data. |
| 24 | Agreed to a numeric comparison of the two implementations; supplied the prototype's Python version | Both Sonnet 5.5 prototype versions (JavaScript and Python) run on the same cases as the notebook; comparison in 6.3; 7 cross-model tests | The assignment asks to compare the *outcomes* of the two models, not just their features. |

### 1.5 · What this project shows about AI capabilities
The project tested how far a current AI model can take a technical teaching project, from a written plan to a
tested, published website, when a student directs it.

**What the AI did well (with evidence from this project)**
* **Turned a written plan into working software in one step.** The roughly 900-word plan became a four-page notebook
  that reproduced every reference value on the first build (41 of 41 checks).
* **Checked its own work.** It wrote and ran an automated test suite, now 106 checks, opened every page in a headless
  browser, and looked at screenshots to fix overlapping labels before each push.
* **Used computation to test theory.** It confirmed that every cascade stage lies on its operating line to about
  $10^{-13}$, that each staircase step grows by the factor $E$, and, by simulation, that the fitted plant model's
  stability limit is conservative (ultimate loop gain about 28 on the model against 60–65 on the plant).
* **Covered the whole workflow:** chemistry and control models in Python, SVG drawings, a marimo app, git, GitHub and
  a WebAssembly website.
* **Iterated quickly.** Each request was usually built, tested and pushed in a single turn.

**Where the AI fell short or needed help**
* **No direct web access in its environment.** It could not open papers or patents, so it relied on search-engine
  excerpts and its training knowledge (marked on page 5).
* **It made technical mistakes that had to be caught:**
  * a distillation-style rule for the feed stage that does not hold for concentration-based McCabe–Thiele diagrams;
  * an unphysical pH clip in the first split-range model;
  * a "reverse acting" label that should have been "direct acting";
  * several layout overlaps.

  Its own checks caught these, sometimes only after Brett's questions pointed at the area.
* **It needed the student's domain knowledge** to add:
  * the course's n/m stage notation;
  * explicit operating-line equations;
  * ammonium bicarbonate or ammonia as precipitants;
  * stripping and organic removal after separation;
  * equipment choices (belt filter, static calciner).
* **Policy limits.** It will not write model names into files pushed to the repository, so the author adds them.
* **No plant realism check.** It flags teaching estimates but cannot validate them against plant data.

> **Brett's conclusion:** The AI was very productive at structuring technical work, when the direction was set. The AI
> always ran checks and if an issue persisted, pointed questions were asked. When I encountered a result that seemed
> incomplete or partially correct I reviewed it and pointed out the error.
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[0])
    mo.md(
        r"""

### 1.6 · Why rare earths matter
The **rare-earth elements** are the 15 lanthanides plus scandium and yttrium. Despite the name, most are not
geologically scarce. They are hard to obtain because they rarely occur in concentrated deposits, they always occur
together, and they are chemically so alike that separating them takes hundreds of solvent-extraction stages. The
United States, the European Union and others list them as **critical minerals**.

The six elements in this project, and what they are used for:

| Element | Main uses | Why it matters |
|---|---|---|
| **Lanthanum (La)** | Fluid catalytic cracking (FCC) catalysts in oil refining; nickel–metal-hydride battery alloys; high-refractive-index optical glass | Large volume, low price; a major part of most ores |
| **Cerium (Ce)** | Glass polishing powder (CeO₂); automotive catalytic converters; glass decolourising | The most abundant rare earth; often produced in surplus, which affects the economics of the whole flowsheet |
| **Praseodymium (Pr)** | NdFeB permanent magnets, alongside Nd (often sold together as "PrNd"); yellow ceramic pigments; didymium glass | A **magnet rare earth**: high value, and the hardest neighbour to separate from Nd |
| **Neodymium (Nd)** | **NdFeB permanent magnets**, the strongest commercial magnets: electric-vehicle traction motors, wind-turbine generators, industrial motors, speakers, phones; Nd:YAG lasers | The main driver of rare-earth demand and value |
| **Samarium (Sm)** | **SmCo permanent magnets** for high-temperature and aerospace or defence uses; ¹⁵³Sm radiopharmaceutical for bone-pain relief | Small market, but strategically important where NdFeB magnets lose strength at high temperature |
| **Yttrium (Y)** | Yttria-stabilised zirconia (thermal-barrier coatings, oxygen sensors, solid-oxide fuel cells); YAG lasers and phosphors (Ce:YAG in white LEDs); YBCO superconductors | Behaves like a heavy rare earth; essential to many high-temperature and optical technologies |

**The magnet connection.** Most of the value of a rare-earth deposit lies in the **magnet elements** Pr and Nd (with Dy and Tb
for high-temperature magnets). Pr and Nd are next to each other in the series, with a separation factor of only about 1.5. The
Pr|Nd cut therefore needs the most stages of any separation in this project (Fenske minimum about 34 at total reflux), and that is
why it is the cascade studied in detail on page 3.

**A concentrated supply chain.** According to the International Energy Agency, in 2024 China accounted for about
**60 % of mined** magnet rare earths, about **91 % of separation and refining**, and about **94 % of sintered permanent-magnet
production**. The gap between mining and refining shares shows that **separation**, the solvent-extraction step this
notebook models, is the main bottleneck. New plants elsewhere need engineers who understand both the separation chemistry
and how to design and control the cascades.

*Sources for the supply-chain figures: IEA (search excerpts; links on page 5). The uses listed above are general
background knowledge.*

### 1.7 · Scope of the project
**Figure P1** shows the whole route from ore to high-purity oxides. This project models **one part of it**: the
solvent-extraction separation of individual rare earths (phase 3, the highlighted box).
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav, pfd_svg):
    mo.stop(nav.value != PAGES[0])
    _svg = pfd_svg.replace('width="1920" height="1080"', 'width="100%"', 1)
    mo.vstack([
        mo.Html(_svg),
        mo.md("*Figure P1. Generalised process flow diagram, from ore to high-purity rare-earth oxides, with a typical "
              "unit operation sketched under each step. After the individual separations, each element is stripped from "
              "the organic, the product liquor is cleaned of entrained solvent, and the pure solution is either sold as a "
              "salt (for example lanthanum nitrate) or precipitated and calcined to oxide. The highlighted box (phase 3, "
              "individual separations) is the part this notebook models.*"),
        mo.download(data=pfd_svg.encode("utf-8"), filename="ree_process_flow.svg", mimetype="image/svg+xml",
                    label="Download Figure P1 (SVG)"),
        mo.md(
            r"""
**In scope (modelled and simulated):**
* **Elements and chemistry:** La, Ce, Pr, Nd, Sm and Y extracted from chloride solution by the acidic organophosphorus
  extractants PC88A and D2EHPA, using a slope-3 pH model with separation factors from a patent and teaching estimates
  (page 2, A3–A5; Labs 1–2).
* **Staging and cascade design:** single-stage extraction, Kremser and McCabe–Thiele staging, and extraction/scrub
  cascades with $n$ extraction and $m$ scrub stages for six adjacent pairs (A6–A8; Labs 3–5).
* **Process dynamics:** a mixer-settler plant for the Pr|Nd cascade: hydraulics, stage efficiency, start-up and the
  response to disturbances (B3–B8; Labs 6–7).
* **Process control:** step-test identification, PI tuning, frequency response and stability margins, P/PI/feedforward
  control, and cascade and split-range control. These are shown on an interactive P&ID (B9–B16; Labs 8–12).
* **Software:** a single marimo notebook with its full Python source and an automated test suite (page 4), exported as
  a static website.

**Out of scope (described in Figure P1 and the Technical Background, but not modelled):**
* mining, beneficiation, cracking, leaching and solution purification (phases 1–2);
* stripping, solvent regeneration and organic removal from the product liquors (the solvent is assumed to arrive
  metal-free), and reflux of product;
* precipitation, calcination, metal production and magnet making (phase 4 and beyond);
* equipment sizing, costs, energy use, waste treatment, radioactive residues and environmental impact;
* validation against real plant data.

**Key simplifications** (complete lists in A9 and B17): constant distribution ratios with fixed separation
factors (two of them teaching estimates); fixed pH in each stage unless the split-range pH loop is switched on;
perfectly mixed mixers and settlers; teaching-estimate volumes, mass-transfer time and controller limits.
"""
        ),
    ])
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[0])
    mo.md(
        r"""
### 1.8 · Key technical takeaways (course connections)
1. **Extraction chemistry.** For PC88A or D2EHPA, $\log D$ rises by **3 per pH unit** (three H⁺ released). pH is therefore
   the main handle: extraction runs at higher pH, scrubbing and stripping use acid (page 2, A3; Lab 1).
2. **Separation factor sets the stage count.** By Fenske, 99.9 % purity needs at least **34 stages for Pr/Nd (β = 1.5)**
   but about 10 for Ce/La (β = 4) (A5; Lab 2).
3. **Kremser and the E < 1 ceiling.** With $E = D\cdot O/A$ below 1, extra stages cannot help: La at E = 0.083 never
   exceeds 8.3 % extracted (A6; Lab 3).
4. **McCabe–Thiele and operating lines.** Single section: $y = (A/O)(x - x_1)$. In the cascade, the extraction line
   has slope $(W+F)/S$, the scrub line slope $W/S$, and they cross at $x = c_F$. Nearly parallel operating and
   equilibrium lines explain why the default Pr|Nd cascade stops at **79.6 %** purity (A7–A8; Labs 4–5).
5. **Process dynamics.** The 20-stage plant holds **960 L**. Its slowest mode is about 7–8 h, start-up takes about **23 h**,
   and the model is stiff (about 5,200:1), which is why implicit integration is used (B3–B8; Labs 6–7).
6. **Identification and tuning.** A step test gives an FOPDT model with τ ≈ 7 h and dead time ≈ 24 min including the
   analyzer. SIMC suggests loop gain ≈ 8.7, and margins on the model are conservative compared with the real plant
   (B9–B12; Labs 8–9).
7. **Feedback structures.** P-only leaves an offset of $\Delta y/(1+LG)$, PI removes it, and S/F ratio feedforward cut the
   feed-step peak from 1.83 to 0.63 points (B10, B13; Lab 10).
8. **Cascade control.** A fast flow loop under the composition loop rejects a 15 % supply-pressure drop completely
   (0.004 vs 2.08 points without cascade) (B13.1; Lab 12a).
9. **Split-range control and pH nonlinearity.** One pH controller switches from alkali to acid (output 64 % → 44 %) when
   feed acidity drops. With the valves in manual the pH runs up the titration curve to about 11 (B13.2; Lab 12b).
10. **The whole flowsheet.** SX separation is the bottleneck of the rare-earth supply chain (China holds about 91 % of
    refining). Stripping, organic removal, precipitation and calcination complete the route to oxides or salts (page 1;
    Figure P1).

### 1.9 · What I learned and what I want to learn next
**What surprised me**

What surprised me about rare earth separations was its general similarity to distillation with the use of the
McCabe-Thiele, the Fenske equation, and the general flow. This topic has interested me for the past two years while
completing my co-ops in alumina production which usually contains rare earth solutions. Different rare earth solutions
would be utilized for different grades and I found it interesting how Lanthanum and Cerium can impact final product so
alike and so different.

**What I learned**

Through the project I was able to understand the process of how the separation is done for the REEs and better
understand how to use AI as a tool for learning and troubleshooting.

**What I want to learn next**

I would like to learn more about the stages before and after the liquid liquid extraction. The cracking and the leaching
sounds very interesting and reminds me of acid digestion for ICP-OES/MS. The purification and the organic removal also
seems interesting as I know the purification drives the cost of the final product.

### 1.10 · Demo route (about 13 minutes)
| Time | Show | Assignment item |
|---|---|---|
| 0:00–1:30 | Page 1: 1.1 (AI project), 1.6 why rare earths matter, 1.7 Scope and Figure P1 | Overview; AI project |
| 1:30–4:00 | Page 1: 1.2 Planning, 1.3 services and prompt log, 1.4 guidance and reasoning | Process; planning and iterations |
| 4:00–6:00 | Page 3 Labs 1, 2 and 4: pH curves, separation factors, McCabe–Thiele | Demo; technical details |
| 6:00–8:00 | Lab 5: change *n* and *m*, show the cascade McCabe–Thiele diagram and the near-parallel lines | Demo; technical details |
| 8:00–10:30 | Lab 11: P&ID, closed-loop disturbance, **Play**; Lab 12: cascade vs single loop, split range crossing to acid | Demo; technical details (control) |
| 10:30–12:00 | Page 1: 1.5 AI capabilities, 1.9 learned and next | AI capabilities; learning |
| 12:00–13:00 | Page 5: attribution and references | Attribution |

**Tips:** open the lab page before starting, because it takes several seconds to compute. Rehearse each slider change
(the simulations re-run when sliders move), and keep screenshots as a backup.
"""
    )
    return


# ============================================================================
# PAGE 2: Technical Background
# ============================================================================
@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
## 2 · Technical Background

This page is written as a short textbook in two parts of equal weight.

* **Part A, Separations (chapters A1–A9)** starts from first principles of liquid–liquid extraction and works up to
  the design of a counter-current extraction/scrub cascade for separating neighbouring rare earths.
* **Part B, Process dynamics and control (chapters B1–B17)** covers process-control theory: modelling, transfer
  functions, identification, P/PI/PID control, stability and frequency response, tuning, feedforward and
  multivariable strategies. It then applies them to a mixer-settler plant.

Each chapter ends in the lab section where you can try it. **Worked examples** use the lab's default numbers, so you
can reproduce every figure on page 3.

| Lab section (page 3) | Chapters on this page |
|---|---|
| 1 · % extracted vs pH | A1–A4 |
| 2 · Separation factors and Fenske | A5 |
| 3 · Kremser recovery vs stages | A6 |
| 4 · McCabe–Thiele with stair steps | A7 |
| 5 · Extraction / scrub cascade | A8 |
| 6 · Mixer-settler hydraulics and stage efficiency | B5, B6 |
| 7 · Start-up dynamics | B3, B4, B7, B8 |
| 8 · Step test, process model and tuning rules | B4, B9, B12 |
| 9 · Frequency response and stability margins | B11 |
| 10 · Disturbance rejection: P, PI and feedforward | B10, B13, B13.1, B13.2, B15, B16 |
| 11 · Interactive P&ID | B2, B13, B14 (reading the P&ID), B8, B15 |
| 12 · Cascade and split-range control | B13.1, B13.2 |
| (background for all of Part B) | B1, B2, B14, B17 |
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
---
## Part A · Separations

### A1 · Fundamentals of liquid–liquid extraction

#### A1.1 What it is and where it is used
**Liquid–liquid extraction** (LLE), or **solvent extraction** (SX), transfers a solute from one liquid phase to a
second liquid phase that is immiscible with the first. The separation rests on the solute having a different
affinity for the two phases, and on different solutes having *different* affinities. In hydrometallurgy, SX is the
standard way to purify and concentrate metals from leach solutions. Examples include copper (hydroxyoxime extractants),
uranium, nickel/cobalt, the PUREX process for spent nuclear fuel (TBP in nitric acid) and, above all, the rare earths. For the
rare earths it is the only practical route to individual high-purity elements at industrial scale, because their
chemistry is so similar that precipitation or crystallisation can only enrich them a little per step.

#### A1.2 The aqueous phase
The **feed** is an acidic aqueous solution of the metals, usually a chloride liquor from leaching the ore
(nitrate and sulfate media are also used). Its important properties are:

* **acidity (pH)**, which controls cation-exchange extraction (A3);
* **total metal concentration** and **composition**, which set the loading and the separation duty;
* **anions and ionic strength**, which change metal activity and can form weak complexes such as $\mathrm{MCl^{2+}}$.

#### A1.3 The organic phase
The **solvent** is a mixture:

| Component | Role | Examples |
|---|---|---|
| Extractant | Reacts with or solvates the metal and carries it into the organic phase | PC88A (P507, HEH/EHP), D2EHPA (P204), Cyanex 272, TBP, Aliquat 336 |
| Diluent | Dissolves the extractant and sets density, viscosity and flash point; must be almost insoluble in water | Aliphatic kerosene |
| Modifier (optional) | Prevents a **third phase** (a heavy, extractant-rich layer) and improves phase separation | Long-chain alcohols (e.g. isodecanol), TBP |

The extractant concentration $C$ (here 0.5 mol/L as monomer HA) sets the solvent's capacity (A7). The diluent
makes the organic lighter than water (density about 0.8 against about 1.0–1.2 for the aqueous), so the organic
floats in the settler.

#### A1.4 Distribution ratio and the single batch contact
At equilibrium a metal M divides between the phases in the **distribution ratio**

$$D = \frac{y}{x} = \frac{[\mathrm{M}]_{org}}{[\mathrm{M}]_{aq}}$$

summing all chemical forms of M in each phase. (The *partition coefficient* is the same idea for one defined species.)
Contact an aqueous volume $V_a$ at concentration $x_0$ with metal-free organic $V_o$. A metal balance and
equilibrium give

$$V_a x_0 = V_a x + V_o y,\qquad y = D x \;\Rightarrow\; x = \frac{x_0}{1+E},\qquad E = D\,\frac{V_o}{V_a}$$

$E$ is the **extraction factor**: the ratio of metal carried in the organic to metal left in the aqueous. The fraction
extracted is $E/(1+E)$. Doubling either $D$ or the phase ratio O/A has the same effect on one contact.

#### A1.5 Extraction mechanisms
* **Cation exchange (acidic extractants).** The extractant's proton is exchanged for the metal ion:
  $\mathrm{M^{3+}} + 3\,\overline{(\mathrm{HA})_2} \rightleftharpoons \overline{\mathrm{M(HA_2)_3}} + 3\mathrm{H^+}$
  (the overbar means the organic phase). Extraction is strongly **pH dependent**. D2EHPA, PC88A and Cyanex 272 work
  this way, and they are the workhorses for rare earths in chloride media. **This lab uses this mechanism.**
* **Solvation (neutral extractants).** A neutral salt is carried by donor molecules, for example
  $\mathrm{M^{3+}} + 3\mathrm{NO_3^-} + 3\,\overline{\mathrm{TBP}} \rightleftharpoons \overline{\mathrm{M(NO_3)_3(TBP)_3}}$.
  Extraction depends on the anion concentration (salting-out), not on pH.
* **Anion exchange (amines, quaternary ammonium).** Anionic complexes such as $\mathrm{M(NO_3)_4^-}$ swap with the
  extractant's anion.
* **Chelation**, in which a ring-forming ligand (for example hydroxyoximes for copper) binds the metal, is a special case of cation exchange.

#### A1.6 Mass transfer between the phases
Equilibrium is the destination. **Mass transfer** sets how fast the system gets there. In the **two-film model**, each phase
has a thin, stagnant film at the interface, and the flux of metal through the aqueous film is
$N = k_a\,(x - x_i)$, through the organic film $N = k_o\,(y_i - y)$, with $y_i = D x_i$ at the interface. Eliminating
the interface values gives one overall coefficient:

$$N = K_a\,(x - y/D),\qquad \frac{1}{K_a} = \frac{1}{k_a} + \frac{1}{D\,k_o}$$

The rate per unit volume of dispersion is $N\,a$, where $a$ is the **interfacial area per unit volume**. For
droplets with volume fraction $\phi$ and Sauter mean diameter $d_{32}$,

$$a = \frac{6\,\phi}{d_{32}}$$

Mixing breaks the dispersed phase into fine droplets. A higher impeller speed gives a smaller $d_{32}$ (in dilute dispersions roughly $d_{32}\propto We^{-0.6}$,
where $We$ is the impeller Weber number) and a larger $a$. Writing the transfer rate as
$V_o(Dx - y)/\tau_{mt}$ lumps $K_a a$ into a single **mass-transfer time constant**
$\tau_{mt} \sim 1/(K_a a)$, which is the form used in the dynamic model (B6). With acidic extractants, the chemical
reaction at the interface can be slower than diffusion. The heavier lanthanides in particular can be slow, and that
also shows up as a longer $\tau_{mt}$.

> **Worked example.** With $\phi = 0.5$ and $d_{32} = 0.2$ mm, $a = 6(0.5)/(2\times10^{-4}) = 15\,000\ \mathrm{m^2/m^3}$.
> A $\tau_{mt}$ of 12 s then corresponds to an overall coefficient of about
> $1/(12 \times 15\,000) \approx 6\times10^{-6}$ m/s. Agitation that halved $d_{32}$ would roughly halve $\tau_{mt}$.

#### A1.7 Dispersion, phase separation and practical problems
After mixing, the dispersion must **disengage**. The droplets settle and then coalesce into a continuous layer. A
small droplet's settling velocity follows **Stokes' law**:

$$v = \frac{\Delta\rho\, g\, d^2}{18\,\mu_c}$$

Here $\mu_c$ is the viscosity of the continuous phase. For $\Delta\rho = 200$ kg/m³ in water, a 0.2 mm drop settles at about
4 mm/s, but a 0.05 mm drop settles 16 times slower. **Intense mixing helps mass transfer and hurts phase separation**,
which is the central design compromise of a mixer-settler. In the settler the dispersion forms a **dispersion band**
whose thickness grows with the flow per unit settler area, which is how settlers are sized.

* **Phase continuity.** Either phase can be continuous in the mixer. Organic-continuous operation is often chosen to
  limit losses of expensive organic in the raffinate. It is held by recycling one phase inside the mixer so the
  local O/A stays on the right side of **phase inversion**.
* **Entrainment** is droplets of one phase leaving with the other. It causes solvent loss and cross-contamination of streams.
* **Crud** is a stable emulsion stabilised by fine solids or degradation products. It collects at the interface.
* **Third phase** is a separate extractant-rich layer that can form at high loading. Modifiers suppress it.

The models in this lab assume perfect phase separation, so none of these effects appear.

#### A1.8 Contacting patterns and equipment
* **Single contact (batch).** Recovery is $E/(1+E)$ (Lab 1).
* **Cross-current.** The same aqueous meets fresh solvent repeatedly. Recovery is high, but the solvent use is large
  and the extract dilute.
* **Counter-current.** The phases move through a train of stages in opposite directions. The leanest aqueous meets the
  freshest solvent, so the driving force is kept in every stage. This gives the highest recovery for a given solvent
  flow (A6, A7, Labs 3–5) and is universal in industry.

| Equipment | Residence time | Inventory | Typical use |
|---|---|---|---|
| **Mixer-settler** (a pump-mixer plus a gravity settler per stage) | Minutes in the mixer, many minutes in the settler | Large | Rare earths, copper and most metals SX. It is robust, easy to stage (often tens to over a hundred stages for rare earths) and tolerant of flow upsets |
| Pulsed or agitated column | Minutes | Medium | Nuclear reprocessing, some metals; small floor area |
| Centrifugal contactor | Seconds | Very small | Nuclear and research; fast, low inventory, but costly |

"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, cascade_overview_svg, mixer_settler_detail_svg, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.vstack([
        mo.md(r"""
#### A1.9 How the mixer-settlers are connected: stage and stream names
**Figure A1** shows the plant in two views. **(a)** zooms in on three neighbouring stages. In each stage the agitated
**mixer** disperses the two phases and pumps the dispersion into the **settler**. There the droplets fall out in a
wedge-shaped **dispersion band**, and the light **organic** layer separates above the heavier **aqueous** layer. Organic
leaves over the **organic weir** and flows *forward* to the mixer of the next stage. Aqueous leaves under the
**aqueous (underflow) weir** and flows *back* to the mixer of the previous stage. Every mixer therefore receives organic
from stage i−1 and aqueous from stage i+1: this is **counter-current** flow, built from stages that are individually
co-current. **(b)** shows the whole cascade with the names used throughout this notebook.
"""),
        mo.Html(mixer_settler_detail_svg()),
        mo.Html(cascade_overview_svg(example="Default Pr|Nd example: n = 10 extraction stages, m = 10 scrub stages, "
                                             "n + m = 20; S = 2.9, W = 0.45 per unit feed; pH 1.9 / 1.8.")),
        mo.md(r"""
| Name | Symbol | Where | Meaning |
|---|---|---|---|
| Number of extraction stages | $n$ | Slider *n* in Lab 5 (`n_ext` in code) | Cascade-extraction notation |
| Number of scrub stages | $m$ | Slider *m* in Lab 5 (`n_scr` in code) | Total stages $n + m$ |
| Stage $i$ | $i = 1 \dots n+m$ | One mixer + one settler | Numbered from the raffinate end |
| Extraction section | stages $1 \dots n$ | Between the solvent inlet and the feed | Heavy element is pulled into the organic. Aqueous flow $W + F$, pH = extraction pH |
| Feed stage | stage $n$ | Last extraction stage | Where the feed joins the aqueous flow |
| Scrub section | stages $n+1 \dots n+m$ | Between the feed and the scrub inlet | Light element is washed back out of the organic. Aqueous flow $W$, pH = scrub pH |
| Feed | $F$, $c_F$ | Into stage $n$ (aqueous) | The mixed rare-earth solution to be separated |
| Fresh (barren) organic | $S$ | Into stage 1 (organic) | Metal-free solvent, regenerated by stripping in a real plant |
| Scrub liquor | $W$ | Into stage $n+m$ (aqueous) | Dilute acid that scrubs the loaded organic |
| Raffinate | $L_1 x_1$ | Out of stage 1 (aqueous) | **Light product** |
| Loaded organic (extract) | $S\,y_{n+m}$ | Out of stage $n+m$ (organic) | **Heavy product**. Goes to stripping in a real plant |
| Stage concentrations | $x_i$, $y_i$ | Settler $i$ outlets | Aqueous and organic concentrations leaving stage $i$ (mixer values $x_i^{mix}, y_i^{mix}$ in the dynamic model) |
| Organic between stages | $y_{i-1} \to$ mixer $i$ | Over the organic weirs | Flows towards higher $i$ |
| Aqueous between stages | $x_{i+1} \to$ mixer $i$ | Under the aqueous weirs | Flows towards lower $i$ |

The same layout, with live concentrations and the control instruments added, is the P&ID in **Lab 11**.
"""),
    ])
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
#### A1.10 A complete SX circuit
A working circuit is a closed loop for the solvent:

1. **Extraction.** The loaded organic takes up the more extractable metals, and the aqueous raffinate leaves with the less extractable ones.
2. **Scrubbing.** A small aqueous stream, often dilute acid or a portion of pure product solution, washes weakly held
   metals out of the loaded organic and back towards extraction. Scrubbing is what makes a sharp **two-product
   separation** possible (A8).
3. **Stripping.** Strong acid (for example several mol/L HCl) reverses the extraction reaction and recovers the
   extracted metals as a concentrated solution. That solution is then usually precipitated as oxalate or carbonate
   and calcined to oxide.
4. **Regeneration and saponification.** The stripped organic, now back in its acid form, is often partly
   **saponified**: pre-neutralised with NaOH or ammonia, $\overline{\mathrm{HA}} + \mathrm{Na^+} \rightarrow \overline{\mathrm{NaA}} + \mathrm{H^+}$.
   The metal then exchanges for $\mathrm{Na^+}$ instead of $\mathrm{H^+}$, so the aqueous does not acidify as metal loads,
   and both loading and $D$ stay high. Ammonia-based saponification produces ammonium effluent, an environmental
   issue that drives alternative schemes.

This lab models only **extraction + scrubbing at fixed pH**. Fixed pH is the idealisation of perfect saponification
or acid control, and the solvent is assumed to arrive metal-free from a perfect stripping section.

#### A1.11 How a rare-earth refinery is organised
A mixed rare-earth feed is separated by a sequence of **binary cuts**. Each cascade divides the feed between two
**key elements** that are neighbours in the extraction order. For example, a first cascade might split light rare earths
(La–Nd) from medium and heavy ones (Sm onwards) at the Nd|Sm cut, and later cascades take Pr|Nd, La|Ce and so on. The
lab's six pairs are such cuts. Each cut is designed with the tools in A5–A8.

### A2 · Rare-earth chemistry that matters for separation
* **Trivalent and alike.** La–Lu and Y all form $\mathrm{M^{3+}}$ in acid solution with very similar chemistry.
* **Lanthanide contraction.** From La to Lu the $4f$ shell fills while shielding the nucleus poorly, so the ionic radius
  shrinks steadily (about 1.03 Å for La³⁺ to about 0.86 Å for Lu³⁺ in six-fold coordination). A smaller ion has a
  higher charge density and binds the hard oxygen donor atoms of organophosphorus extractants more strongly. $D$ therefore
  rises along the series, La < Ce < Pr < Nd < (Pm) < Sm < …, by a factor of order 1.5–4 per neighbour pair.
* **Yttrium** is not a lanthanide, but its ionic radius is close to that of holmium. It therefore extracts among the heavy
  rare earths, far beyond Sm (the lab uses Y/Sm = 40).
* **Redox exceptions.** Cerium can be oxidised to $\mathrm{Ce^{4+}}$ and europium reduced to $\mathrm{Eu^{2+}}$. The
  changed charge alters their chemistry drastically and gives an easy separation route (A4).

### A3 · Extraction equilibrium of acidic organophosphorus extractants  → *Lab 1*
**Derivation.** For the cation-exchange reaction, the equilibrium constant (with activities taken as concentrations) is

$$K_{ex} = \frac{[\overline{\mathrm{M(HA_2)_3}}]\,[\mathrm{H^+}]^3}{[\mathrm{M^{3+}}]\,[\overline{(\mathrm{HA})_2}]^3}
\quad\Rightarrow\quad D = K_{ex}\,\frac{[\overline{(\mathrm{HA})_2}]^3}{[\mathrm{H^+}]^3}$$

$$\log_{10} D = \log_{10}K_{ex} + 3\log_{10}[\overline{(\mathrm{HA})_2}] + 3\,\mathrm{pH}$$

* **Slope 3 with pH.** One pH unit changes $D$ by $10^3$. Acid therefore drives the reaction backwards, which is why
  scrubbing uses a lower pH and stripping uses strong acid.
* **Slope 3 with extractant.** At low loading, $[\overline{(\mathrm{HA})_2}] \approx C/2$, so $\log_{10}D$ rises by 3 per decade of $C$.
* **Loading.** Each metal ion takes three dimers (six HA). Free dimer falls as metal loads,
  $[\overline{(\mathrm{HA})_2}] = (C - 6y)/2$, so $D = D_0\,(1 - 6y/C)^3$, and loading stops at $y = C/6 = Q$.
  The lab captures this limit with the simpler isotherm of A7.
* **Selectivity.** For two metals at the same pH and extractant level, all the terms except $K_{ex}$ cancel:
  $\beta = D_2/D_1 = K_{ex,2}/K_{ex,1}$. The separation factor is set by chemistry alone (A5).

**The lab's form.** Relative to a reference state (pH 2.0, $C$ = 0.5 mol/L):

$$\log_{10} D = \mathrm{idx} + 3\,(\mathrm{pH} - 2.0) + 3\,\log_{10}\!\left(\frac{C}{0.5}\right)$$

| Element | La | Ce | Pr | Nd | Sm | Y |
|---|---|---|---|---|---|---|
| idx = $\log_{10}D$ at reference, relative to Nd | −1.0792 | −0.4771 | −0.1761 | 0 | +0.8451 | +2.4472 |
| $D$ at pH 2.3 | 0.6619 | 2.648 | 5.295 | 7.943 | 55.60 | 2224 |

**What the model leaves out:** activity coefficients (high ionic strength), aqueous chloride complexation,
temperature (extraction is exothermic or endothermic depending on system), and the change of extractant aggregation at
high loading.

### A4 · Single-stage extraction, pH50 and the Ce(IV) switch  → *Lab 1*
From A1.4, one contact extracts $100\,E/(1+E)$ %, with $E = D\cdot O/A$. Plotted against pH, this is an S-curve that
rises from 10 % to 90 % over about 0.64 pH units (E goes from 1/9 to 9, a factor of 81, and $\log D$ has slope 3). Its midpoint, the **pH of half
extraction** at O/A = 1, is

$$\mathrm{pH}_{50} = 2 - \frac{\mathrm{idx}}{3} - \log_{10}\!\left(\frac{C}{0.5}\right)$$

At another phase ratio the midpoint moves by $-\log_{10}(O/A)/3$, because 50 % needs $D\cdot O/A = 1$. Neighbouring
curves are separated horizontally by $\Delta\mathrm{idx}/3$ pH units: about 0.06 pH for Pr/Nd but 0.53 pH for Sm/Y.

> **Worked example: why one stage is not enough.** Take a 50:50 Pr/Nd feed at pH 2.0 and O/A = 1. Then $D_{Nd} = 1$
> and $D_{Pr} = 0.667$, so 50 % of the Nd and 40 % of the Pr are extracted. The extract is only
> 50/(50 + 40) = **55.6 % Nd**, and the raffinate is 54.5 % Pr. Reaching 99.9 % needs many stages (A5–A8).

**Ce(IV) switch (illustrative).** Oxidised cerium is far more extractable. Adding +4 to $\log_{10}D_{Ce}$ moves the
Ce curve $4/3$ pH units to the left, past Pr and Nd. Ce can then be removed in a few stages, and the remaining
La/Pr/Nd separation becomes easier. Real oxidation chemistry and Ce(IV) stability are not modelled.

### A5 · Separation factor and the Fenske equation  → *Lab 2*
The **separation factor** $\beta = D_{heavy}/D_{light} = 10^{\Delta\mathrm{idx}}$ measures how much one ideal stage
enriches the heavy element relative to the light one.

| Pair | Ce/La | Pr/Ce | Nd/Pr | Sm/Nd | Y/Sm |
|---|---|---|---|---|---|
| β | 4 | 2 | 1.5 | 7 | 40 |
| Source | US 10,227,676 | US 10,227,676 | US 10,227,676 | teaching estimate | teaching estimate |

The literature search found PC‑88A Nd/Pr ≈ 1.4, consistent with 1.5, and showed that β depends on the medium,
pH and loading (Ce/La from about 4 to over 50). No usable PC88A Sm/Nd or Y/Sm was found, so those two are hatched in
Lab 2 and remain estimates. No idx value was changed.

**Derivation of the Fenske equation.** In an ideal stage the outgoing phases are in equilibrium, so their
heavy/light ratios differ by exactly β: $(y_h/y_l) = \beta\,(x_h/x_l)$. At **total reflux** (all product returned,
the limit of infinite internal flow), the stream leaving one stage has the same composition as the other phase
entering it. The ratio is therefore multiplied by β at every stage. Over $N$ stages in total (in an extraction/scrub
cascade, $N = n + m$),

$$\left(\frac{h}{l}\right)_{\text{heavy end}} = \beta^{N}\left(\frac{h}{l}\right)_{\text{light end}}$$

For purity $P$ in both products, the heavy end has $h/l = P/(1-P)$ and the light end $h/l = (1-P)/P$, so

$$N_{min} = \frac{\ln\!\big[(P/(1-P))^2\big]}{\ln \beta}\qquad\Big(P = 0.999:\ N_{min} = \frac{\ln 999^2}{\ln\beta}\Big)$$

This is the **fewest** stages possible. Any real flowsheet needs more.

> **Worked example.** At P = 99.9 %, Ce/La (β = 4) needs at least 9.96 stages, Nd/Pr (β = 1.5) 34.1 and Y/Sm (β = 40) 3.74.
> The cost of a separation scales with $1/\ln\beta$, which is why Pr/Nd is the most expensive cut in the lab.

With the Ce(IV) switch on, Pr/Ce falls below 1 because Ce now extracts first. Lab 2 then plots
$\max(\beta, 1/\beta)$ and labels the pair "inverted".

### A6 · Counter-current extraction: the Kremser equation  → *Lab 3*
**Set-up and numbering.** Take $n$ ideal stages in counter-current flow. As everywhere in this notebook, stages are
numbered $i = 1 \dots n$ **from the raffinate end**. Fresh solvent enters stage 1 ($y_0 = 0$) and leaves stage $n$ loaded.
The feed enters stage $n$ ($x_{n+1} \equiv x_F$), and the raffinate leaves stage 1 as $x_1$. The flows $A$ (aqueous) and $O$
(organic) and the distribution ratio $D$ are constant. This is the extraction section of A8 with no scrub stages ($m = 0$).

**Derivation.** On stage $i$, the aqueous arrives from stage $i+1$ and the organic from stage $i-1$:

$$A\,x_{i+1} + O\,y_{i-1} = A\,x_i + O\,y_i$$

With $y = Dx$ and $E = DO/A$ this becomes the linear difference equation

$$x_{i+1} - (1+E)\,x_i + E\,x_{i-1} = 0$$

Its characteristic roots are $r = 1$ and $r = E$, so $x_i = c_1 + c_2E^{i}$. Applying $x_0 = 0$ (fresh solvent, $y_0 = 0$)
and $x_{n+1} = x_F$ gives $c_1 = -c_2$ and $c_2 = x_F/(E^{n+1} - 1)$, and hence the **Kremser equation**:

$$\varphi = \frac{x_1}{x_F} = \frac{E-1}{E^{n+1}-1}\qquad\Big(\varphi = \tfrac{1}{n+1}\ \text{at}\ E = 1\Big),\qquad \text{recovery} = 1 - \varphi$$

* $E > 1$: recovery approaches 1 geometrically as stages are added.
* $E < 1$: as $n\to\infty$, $\varphi \to 1 - E$, so recovery can never exceed $E$. The solvent cannot carry more metal
  than its flow allows: $O\,y_n \le O\,D\,x_F = E\,A\,x_F$. This is the **ceiling** (dashed lines in Lab 3).
* **Separation by staging.** Two metals with $E_{heavy} > 1 > E_{light}$ are recovered completely and capped at $E$
  respectively. Adding stages sharpens that contrast.

> **Worked example.** Nd at pH 2.0 and O/A = 1 has $E = 1$, so 5 stages recover 5/6 = 83.3 %. At the same conditions
> La has $E = 0.083$ and can never exceed 8.3 % extracted, however many stages are used.

### A7 · Loading limits and the McCabe–Thiele method  → *Lab 4*
Kremser needs a constant $D$. When the solvent approaches saturation, $D$ falls, and a **graphical stage-by-stage**
method is needed. McCabe–Thiele draws two curves on a $y$ (organic) against $x$ (aqueous) diagram: the **equilibrium
line**, which every stage's outlet pair $(x_i, y_i)$ satisfies, and the **operating line**, which every pair of
streams *passing between* stages satisfies.

**Equilibrium line (isotherm).** The lab uses a Langmuir-type isotherm with the stoichiometric limit $Q = C/6$ (A3):

$$y_i = \frac{D\,x_i}{1 + D\,x_i/Q}$$

It is linear with slope $D$ at low $x$ and flattens to $Q$ (83.3 mmol/L at C = 0.5 M).

**Operating line: derivation.** Draw a control volume around stages $1 \dots i$ at the raffinate end. Metal enters with the fresh
solvent (none) and with the aqueous arriving from stage $i+1$ ($A\,x_{i+1}$). It leaves with the organic leaving stage $i$
($O\,y_i$) and with the raffinate ($A\,x_1$). At steady state:

$$O\,y_i = A\,(x_{i+1} - x_1)\qquad\Longrightarrow\qquad \boxed{\,y = \frac{A}{O}\,(x - x_1)\,}\qquad (i = 0 \dots n,\ x_{n+1} \equiv x_F)$$

* It is a **straight line** because the flows are constant, with **slope $A/O$**, the inverse of the phase ratio.
* It passes through $(x_1, 0)$, the raffinate end where fresh solvent enters, and through $(x_F, y_n)$, the feed end
  where the loaded organic leaves. The overall balance $O\,y_n = A\,(x_F - x_1)$ is the special case $i = n$.
* The points on it are the **passing-stream pairs** $(x_{i+1}, y_i)$: the aqueous entering stage $i$ and the organic
  leaving it.

**Stepping off stages.** Start at the raffinate end, $(x_1, 0)$. Go vertically to the equilibrium line at $(x_1, y_1)$: this
is stage 1. Go horizontally to the operating line at $(x_2, y_1)$, which is the balance. Then vertically to $(x_2, y_2)$ for
stage 2, and so on. The number of vertical steps needed to reach $x = x_F$ is the number of ideal stages.

* **Minimum solvent.** The operating line cannot cross the equilibrium line. As O/A falls, the line steepens about
  $(x_1, 0)$ until it touches the isotherm at the feed end, a **pinch** where infinitely many stages are needed:
  $(O/A)_{min} = (x_F - x_1)/y^*(x_F)$.
* **Solution for a given n.** Guess $x_1$, step up $n$ stages to get $x_{n+1}$, and **bisect** on $x_1$ until
  $x_{n+1} = x_F$. This works because $x_{n+1}$ rises monotonically with $x_1$.

> **Worked example.** Nd at 40 mmol/L, pH 2.3, O/A = 1 has $D = 7.943$. The raffinate $x_1$ is 6.910, 1.122, 0.152 and
> 0.019 mmol/L for $n$ = 1–4. With $n$ = 3 the operating line is $y = 1.0\,(x - 0.152)$. The isotherm gives
> $y^*(40) = 66.0$ mmol/L, so complete extraction needs $(O/A)_{min} = 40/66.0 = 0.61$. Below it, even 30 stages leave
> Nd in the raffinate (try O/A = 0.6).

**Why Kremser and McCabe–Thiele give different answers.** For the same case (Nd, 40 mmol/L, O/A = 1, pH 2.3, 3 stages),
Kremser gives $x_1$ = 0.070 mmol/L and McCabe–Thiele 0.152 mmol/L. Kremser is the **dilute limit**: it uses the straight
line $y = Dx$. The isotherm bends below that line as the organic fills (at $y$ = 40 mmol/L the solvent is about half
saturated), so the loaded stages near the feed extract less, and about twice as much Nd is left in the raffinate. As $Q \to \infty$ the
isotherm becomes the straight line and the two methods agree exactly (a test on page 4 checks this). Lab 4 now draws the
dilute line and lists both raffinates.

### A8 · The extraction / scrub cascade  → *Lab 5*
To split a binary feed into **two** pure products, the feed enters the **middle** of a cascade (Figure A1b in A1.9):

* **Numbering (cascade-extraction notation).** The cascade has **$n$ extraction stages and $m$ scrub stages**, $n + m$ in
  all. This is the notation of rare-earth cascade-extraction theory. The lab's sliders are labelled *n* and *m*; the code
  calls them `n_ext` and `n_scr`. Stages are indexed $i = 1 \dots n+m$ from the raffinate end. The **extraction section**
  is $i = 1 \dots n$, the **scrub section** is $i = n+1 \dots n+m$, and the feed enters stage $n$, the last extraction stage.
* **Flows.** Fresh solvent $S$ enters stage 1 and leaves stage $n+m$ as the **extract** (heavy product). Scrub liquor
  $W$ enters stage $n+m$, and the aqueous leaves stage 1 as the **raffinate** (light product). The aqueous flow is
  $L_i = W + F$ in extraction ($i \le n$) and $W$ in scrub ($i > n$). S and W are quoted **per unit feed flow**.
* **pH.** $D_i$ is evaluated at the extraction pH in stages $1 \dots n$ and at the lower scrub pH in stages $n+1 \dots n+m$.

**Stage balance.** What enters stage $i$ (organic from stage $i-1$, aqueous from stage $i+1$, plus the feed at $i = n$) equals what
leaves:

$$S\,D_{i-1}\,x_{i-1} - \big(S\,D_i+L_i\big)\,x_i + L_{i+1}\,x_{i+1} = -F\,c_F\,[i=n],\qquad x_0 = x_{n+m+1} = 0$$

$c_F$ is that element's feed concentration (**Feed total** × its fraction, set by **Feed heavy fraction**). Each element
gives a **tridiagonal** system of $n+m$ equations, solved by the Thomas algorithm (forward elimination, back
substitution, work proportional to $n+m$).
With constant $D$ the elements do not interact.

**The extraction-factor window.** In stage $i$, $E_i = S D_i/L_i$. Separation requires:

* in the **extraction section**, $E_{heavy} > 1$, so the heavy element is carried up into the organic, and
  $E_{light} < 1$, so the light element is left in the aqueous;
* in the **scrub section**, $E_{light} < 1$, so the scrub liquor can pull the light element out of the organic, and
  $E_{heavy} > 1$, so the heavy element stays in the organic.

Since $E_{light} = E_{heavy}/\beta$, the window between the two is a factor of exactly β wide. For Pr/Nd, β = 1.5 and
the window is narrow. The lower scrub pH and the smaller scrub flow move the scrub-section factors, so the two sections
can be tuned separately.

> **Worked example (Pr|Nd default).** Extraction section: $E_{Pr} = 0.668$, $E_{Nd} = 1.002$. Scrub section:
> $E_{Pr} = 1.079$, $E_{Nd} = 1.619$. Nd sits on the edge in extraction, and Pr is slightly above 1 in scrub. Both
> products are therefore only **79.6 %** pure with 20 stages. Fenske's minimum for 99.9 % is 34 stages at total reflux.

**Operating lines of the cascade (McCabe–Thiele for extraction + scrub)  → *Lab 5*.** A7's construction extends to the
two-section cascade. For each element there are now **two operating lines**, one per section, and **two equilibrium lines**,
because the two sections have different pH values.

* **Extraction-section operating line.** Use a control volume around stages $1 \dots i$ ($i = 0 \dots n-1$). Metal comes in
  with the aqueous from stage $i+1$; it leaves with the organic from stage $i$ and with the raffinate:
  $$S\,y_i = (W + F)\,(x_{i+1} - x_1)\qquad\Longrightarrow\qquad y = \frac{W + F}{S}\,(x - x_1)$$
  This has slope $(W+F)/S$ and passes through the raffinate point $(x_1, 0)$.
* **Scrub-section operating line.** Use a control volume around stages $i \dots n+m$ ($i = n+1 \dots n+m+1$). Metal comes in
  with the organic from stage $i-1$ (the scrub liquor carries none); it leaves with the loaded organic and with the
  aqueous going down from stage $i$:
  $$S\,y_{i-1} = W\,x_i + S\,y_{n+m}\qquad\Longrightarrow\qquad y = \frac{W}{S}\,x + y_{n+m}$$
  This has slope $W/S$ and meets the $y$-axis at the extract concentration $y_{n+m}$.
* **Feed line.** Setting the two lines equal gives $F\,x = (W+F)\,x_1 + S\,y_{n+m}$. The right-hand side is everything that
  leaves, which equals what the feed brings in, $F\,c_F$. So the lines always cross at
  $$x = c_F$$
  a vertical **feed line**. It is the SX counterpart of the *q*-line in distillation with an all-liquid feed, since the
  feed here is entirely aqueous.
* **Equilibrium lines.** $y = D_{ext}\,x$ for stages $1 \dots n$ and $y = D_{scr}\,x$ for stages $n+1 \dots n+m$.
* **Stepping.** Start at $(x_1, 0)$ and alternate vertical steps to the equilibrium line (one stage each) with horizontal
  steps to the operating line. Use the extraction line for stages $1 \dots n$; at the feed stage the horizontal step goes
  to the scrub line, because the pair $(x_{n+1}, y_n)$ lies on the scrub line (a balance around stages $1 \dots n$
  includes the feed). Then walk along the scrub line until the scrub inlet, where $x_{n+m+1} = 0$.
* **How this differs from distillation.** A distillation McCabe–Thiele plots mole *fractions*, which lie between the two
  product compositions, so the staircase switches lines where it crosses the feed (q-) line. Here *concentrations* are
  plotted, and the internal metal inventory (A8, profiles) pushes stage concentrations well **above $c_F$ on both sides of the
  feed**. The extraction staircase therefore runs past the crossing point, the feed-stage step jumps to the scrub line at
  a much higher $x$, and the scrub staircase walks back down to $x = 0$. The crossing at $x = c_F$ is still exact (it is the
  overall balance), but it does not mark the optimum feed stage. In this notebook $n$ and $m$ are chosen by trial in Lab 5.
* **Parallel lines and pinches.** With constant $D$ and flows, the difference equation of A6 gives
  $x_{i+1} - x_i = E\,(x_i - x_{i-1})$ with $E = S D_{ext}/(W+F)$: each step is $E$ times the previous one, which is
  Kremser's geometric series. When the operating and equilibrium lines are **parallel** ($E \approx 1$), every stage gains
  the same small, constant step and stages are used inefficiently. When they **converge** ($E < 1$ for the element that should move), they meet in a **pinch**, and further
  stages achieve nothing. The scrub section behaves the same way with $W/S$ and $D_{scr}$.

> **Worked example (Pr|Nd default, Lab 5's McCabe–Thiele chart).** The extraction operating line is
> $y = 0.500\,(x - 7.05)$ (slope $(W+F)/S$ = 1.45/2.9). For Nd, $D_{ext}$ = **0.501**, so the two lines are almost
> parallel: the gap stays at about $0.5 \times 7.05 \approx 3.5$ mmol/L, and each of the ten extraction stages gains the
> same small step instead of a growing one. As a result $x_1$(Nd) = 7.05 mmol/L of Nd escapes to the raffinate. The scrub
> operating line is $y = 0.155\,x + 13.7$; for Pr, $D_{scr}$ = 0.168, again nearly parallel, so $y_{n+m}$(Pr) = 3.51 mmol/L of Pr
> stays in the extract. Both lines cross at $x = c_F$ = 50 mmol/L, while the Nd staircase runs up to $x \approx$ 142 mmol/L at
> stage 11. These two near-parallel sections are the graphical reason the purities stop at 79.6 %, and the same fact as the
> extraction factors $E \approx 1$ above. Raising S slightly, or lowering the scrub pH, opens the gaps (try it in Lab 5).

**What Lab 5 reports.**
* **Purity**: light/(light + heavy) in the raffinate and heavy/(light + heavy) in the extract.
* **Recovery**: the fraction of each element's feed reaching its own product. Purity and recovery trade off. Moving S up
  raises heavy recovery but drags light element into the extract.
* **Profiles**: both elements peak near the feed stage, above the feed concentration. Metal recirculates: the scrub
  returns it down, extraction picks it up again, and an internal inventory builds up. This inventory is what makes
  start-up slow (B8).
* **Fenske $N_{min}$** as a benchmark for the total $n + m$, the **extraction-factor table**, and a
  **McCabe–Thiele diagram** for either element: the two operating lines, both equilibrium lines, the feed line and the
  staircase through the computed stages.
* **Loading check**: if the peak total organic loading $\sum_i D_i x_i$ exceeds $Q = C/6$, the constant‑D
  model is invalid and a red warning appears. A higher feed concentration raises loading proportionally.

**Reflux.** Industrial circuits return part of a product as scrub liquor (heavy-product reflux) or recycle loaded
organic (light-product reflux). This raises internal flows towards the Fenske limit and achieves high purity in fewer
stages. The lab has no reflux, so its purities are lower than a refluxed plant would reach with the same stages.

**Loading in the cascade: two models.** The stage balance above uses a constant $D$, the **dilute** model. It is exact
only while the organic is far from its capacity $Q = C/6$. Lab 5 also offers a **competitive loading** model, which extends
the McCabe–Thiele isotherm to two elements that share the same capacity:

$$y_k = \frac{D_k\,x_k}{1 + \sum_j D_j x_j / Q}\qquad\Longrightarrow\qquad D_{k,\text{eff}} = D_k\,\theta_i,\quad
\theta_i = \frac{1}{1 + \sum_j D_j x_{j,i}/Q}$$

It is solved by **damped successive substitution**: guess the stage loading factors $\theta_i$, solve the same tridiagonal
system with $D_{\text{eff}}$, update $\theta_i$, and repeat until nothing changes. Every pass conserves mass exactly, and
the organic can never exceed $Q$.

> **Worked example (Pr|Nd defaults, 100 mmol/L feed).** The dilute model gives 79.6 % / 79.6 %. With competitive
> loading the organic is up to 39 % saturated, the effective $D$ falls, more Nd escapes into the raffinate, and the purities
> become **56.3 % (raffinate) and 91.2 % (extract)**. At 300 mmol/L the dilute model predicts a loading of 189 mmol/L, which is
> impossible because $Q$ = 83.3 mmol/L. In that case Lab 5 **hides the dilute purities** and points to the competitive model.
> As the feed becomes very dilute, the two models agree (a test on page 4 checks this).

The dilute model stays the default because the reference values of the original plan use it. Lab 5 always shows the
competitive result next to it and warns when the two differ by more than 1 point. This answers a point raised in the AI
critique (page 6): the earlier "loading ≤ Q" check alone was too lenient.

**How much to trust the purities.** The Sm/Nd and Y/Sm separation factors are teaching estimates, so the Nd|Sm and Sm|Y
purities are illustrative. Lab 5 flags these pairs and has a **β multiplier** (0.5–2×) to show how sensitive any pair is to its
separation factor. All the cascade purities are also **best case** for three reasons: the feed holds only the two key
elements (a real feed carries all six, so La and Ce would contaminate the light side of a Pr|Nd cut, and Sm and Y the
heavy side), the solvent arrives perfectly stripped, and $\beta$ is held constant whatever the pH, loading or extractant.

### A9 · Assumptions of Part A
* $D$ follows the slope-3 law with constant separation factors (the same values are used for PC88A and D2EHPA). Activity,
  complexation and temperature effects are ignored. Loading is included only in the McCabe–Thiele isotherm and in the
  optional competitive-loading cascade; the default cascade is the dilute limit.
* The 3 H⁺ released per extracted metal ion are not balanced; the pH of each section is simply fixed.
* The pH is fixed in each stage (perfect saponification or acid control).
* Stages are ideal: equilibrium is reached and phase separation is perfect, with no entrainment, crud or third phase.
* There is no reflux and no stripping section (the solvent enters metal-free).
* The Sm/Nd and Y/Sm separation factors, the Ce(IV) shift and the 100 mmol/L feed are teaching estimates.
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
---
## Part B · Process dynamics and control

### B1 · Why processes need control
A process plant is designed for a **steady state**, but it never stays there. Feeds change, pumps drift, acid strength
varies and equipment fouls. **Process control** keeps the plant at its intended operating point despite these
**disturbances**, and moves it smoothly when the operating point itself changes. The objectives, roughly in order of
priority, are:

1. **Safety and environment:** keeping pressures, levels and temperatures within limits and avoiding releases. In SX
   this includes a flammable diluent.
2. **Equipment protection and operability:** no overflowing settlers, no pump cavitation, and stable phase continuity.
3. **Product quality:** each product meets its purity specification.
4. **Production rate and economics:** maximum throughput, minimum reagent and energy use, minimum off-spec product.

Control is organised as a **hierarchy**. *Measurement and actuation* sit at the bottom. **Regulatory control**
(single-loop PID on flows, levels, pH) responds in seconds to minutes. **Advanced or supervisory control** (composition
control, feedforward, model predictive control) responds in minutes to hours. **Optimisation** chooses setpoints over
hours to days, and **planning and scheduling** works over days to weeks. Each layer gives setpoints to the one below.

**Why an SX plant is a hard control problem.** The lab's Pr|Nd plant holds **960 L** (20 stages × 48 L), equal to 16 h of
feed. It responds over many hours, its main product measurement comes from an analyzer with a dead time, and its two
products cannot both be held by one manipulated variable. An upset that is not corrected can produce a day of off-spec
product, all of which must be reprocessed.

### B2 · Terminology, instrumentation and block diagrams
| Term | Meaning | In this lab |
|---|---|---|
| **Controlled variable (CV)**, process variable (PV) | The output to be held at a target | Heavy-element share (%) in the raffinate |
| **Setpoint (SP)** | The target for the CV | Its nominal steady value, 21.9 % for Pr|Nd |
| **Manipulated variable (MV)**, controller output (CO) | The input the controller adjusts | Solvent flow S |
| **Disturbance variable (DV)** | An input that upsets the CV and is not adjusted by the controller | Feed flow, feed composition, extraction pH, scrub flow |
| **Error** | $e = \text{PV} - \text{SP}$ here (sign conventions vary) | Positive means too much heavy in the raffinate |
| **Sensor / transmitter** | Measures the CV and sends a signal (4–20 mA or digital) | On-line analyzer (AT) with a dead time |
| **Final control element** | Physically changes the MV | Solvent pump with variable-speed drive, under flow control (FIC) |

On a **P&ID** (piping and instrumentation diagram), instruments carry ISA tags. The first letter is the measured
variable and the following letters are the functions: **FT/FIC** (flow transmitter / indicating controller), **LT/LIC**
(level), **AT/AIC** (analyzer, here composition), **pHT/pHIC**. The lab's loop would be drawn as
**AIC → (setpoint of) FIC → solvent pump**.

**Open versus closed loop.** In **open loop** (manual), the MV is fixed and disturbances pass straight to the CV. In
**closed loop**, the measured CV is compared with the setpoint and the MV is adjusted automatically. This is **feedback**.

**The feedback block diagram.** Write the process as $Y = G_p U + G_d D$, the controller as
$U = G_c\,(Y_{sp} - G_m Y)$ (the sign of the controller's action is absorbed into $G_c$) and the measurement
as $G_m$ (here a dead time). Eliminating $U$ gives

$$Y = \underbrace{\frac{G_c G_p}{1 + G_c G_p G_m}}_{\text{servo}}\,Y_{sp} \;+\; \underbrace{\frac{G_d}{1 + G_c G_p G_m}}_{\text{regulator}}\,D$$

The **loop transfer function** $L = G_c G_p G_m$ appears in both denominators. When $|L|$ is large, disturbances are
divided down and the output tracks the setpoint. When $1 + L$ approaches zero, the loop is near instability (B11).
Following a changed setpoint is the **servo** problem. Rejecting disturbances at a fixed setpoint is the **regulator**
problem, which is the one studied in the lab.

**Action (sign).** Here more solvent means less heavy element in the raffinate, so the process gain is negative.
The controller must then *increase* its output when the CV *rises*. In industrial terms this is a **direct-acting**
controller on a negative-gain process, and the net loop is negative feedback. Getting this sign wrong turns
feedback into positive feedback, and the loop runs away.

### B3 · Dynamic modelling: balances, deviation variables and linearisation
Dynamic models come from **conservation balances** written with an accumulation term:

$$\frac{d}{dt}(\text{inventory}) = \text{in} - \text{out} + \text{generation}$$

**Example: one perfectly mixed tank.** Volume $V$, flow $q$, inlet concentration $c_{in}$:
$V\,\dot c = q\,(c_{in} - c)$. At steady state $\bar c = \bar c_{in}$. Defining **deviation variables**
$c' = c - \bar c$ and $c_{in}' = c_{in} - \bar c_{in}$ gives $\tau\,\dot c' + c' = c_{in}'$, with time constant $\tau = V/q$
(the residence time). This is the **first-order system**, the building block of almost every process model.

**Linearisation.** Most models are nonlinear. Near a steady state, a Taylor expansion keeps the first-order terms:

$$\dot x = f(x,u) \;\approx\; \underbrace{\frac{\partial f}{\partial x}\Big|_{ss}}_{A}\,x' + \underbrace{\frac{\partial f}{\partial u}\Big|_{ss}}_{B}\,u'$$

In the mixer-settler model (B7), every equation is linear in the concentrations, but the flow S multiplies the
concentrations ($S\,y$ terms). The model is therefore **bilinear** in the MV. Its response to S depends on direction
and size. This is why a +5 % and a −5 % step in S give different gains in Lab 8 (−20.35 and −22.75 points per L/min).

**Degrees of freedom.** Each MV used for control removes one degree of freedom. One MV (S) can hold **one** CV, so
with only S the plant cannot hold both product purities (B13, Lab 10).

### B4 · Transfer functions and the standard dynamic responses
The **Laplace transform** $Y(s) = \int_0^\infty y(t)\,e^{-st}dt$ turns linear ODEs in deviation variables into
algebra, because $\mathcal{L}\{\dot y\} = sY(s)$ when the system starts at steady state. The **transfer function**
$G(s) = Y(s)/U(s)$ is the ratio of output to input transforms. The **final value theorem**,
$y(\infty) = \lim_{s\to0} sY(s)$, gives steady-state results directly. The **steady-state gain** is $K = G(0)$.

| System | $G(s)$ | Step response (input step of size $M$) | Notes |
|---|---|---|---|
| First order | $\dfrac{K}{\tau s + 1}$ | $KM\,(1 - e^{-t/\tau})$ | 63.2 % at $t=\tau$, 95 % at $3\tau$, 98 % at $4\tau$ |
| Integrating | $\dfrac{K}{s}$ | $KMt$ (ramps without limit) | Liquid levels, e.g. a settler interface with unequal in and out flows |
| Dead time | $e^{-\theta s}$ | Delayed copy of the input | Transport, sampling, analyzers |
| $n$ lags in series | $\dfrac{K}{(\tau s+1)^n}$ | S-shaped, slow start | Stages, tanks in series, cascades |
| Second order | $\dfrac{K}{\tau^2 s^2 + 2\zeta\tau s + 1}$ | Oscillates if $\zeta < 1$; overshoot $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$, decay ratio = overshoot² | Closed loops with integral action behave like this |
| Inverse response | Zero with positive real part | Starts the wrong way | Two competing effects |

**Poles and stability.** The roots of the denominator of $G(s)$, the **poles**, are the eigenvalues of the system's
state matrix. A linear system is stable if every pole has a negative real part. Each pole $p$ contributes a mode
$e^{pt}$ with time constant $1/|p|$, so the **slowest pole dominates** the long-term response.

**The FOPDT approximation.** High-order systems such as many stages in series are usually approximated by a
**first-order-plus-dead-time** (FOPDT) model:

$$G(s) \approx \frac{K\,e^{-\theta s}}{\tau s + 1}$$

The long lags become $\tau$, and the short lags plus true delays become an **apparent dead time** $\theta$. By
**Skogestad's half rule**, with lags $\tau_1 \ge \tau_2 \ge \dots$, take $\tau \approx \tau_1 + \tau_2/2$ and
$\theta \approx \theta_0 + \tau_2/2 + \sum_{i\ge3}\tau_i$. The ratio $\theta/\tau$ measures how hard a loop is to control:
small values ("lag-dominant") are easy, large values ("dead-time-dominant") are hard. The lab's plant has
$\theta/\tau \approx 24\ \text{min}/7\ \text{h} \approx 0.06$, which is easy *if* the dead time is short compared with the
disturbances.

> **Worked example: the plant's poles.** At the Pr|Nd defaults, each element's linear model has 80 poles. They range
> from about −13.5 /min (mass transfer in the mixers, time constant about 4 s) to about −0.0021 /min (time constant
> about **8 h**, the slow redistribution of metal along the whole cascade). The ratio of the extremes, the **stiffness
> ratio**, is about 5,200. The dominant 7–8 h mode is what Lab 8's step test measures as $\tau$.
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
### B5 · Mixer-settler hydraulics  → *Lab 6*
A mixer-settler stage has a small agitated **mixer** (volume $V_{mix}$) and a larger, quiet **settler**
($V_{set}$). The organic flows from settler $i$ to mixer $i+1$, and the aqueous flows from settler $i$ to mixer $i-1$,
which gives counter-current flow. Each unit's **mean residence time** is its volume over the total flow through it:

$$\tau_{mix} = \frac{V_{mix}}{S + L_i},\qquad \tau_{set} = \frac{V_{set}}{S + L_i}$$

$L_i$ is larger in the extraction section ($W+F$) than in the scrub section ($W$), so scrub stages hold the liquid longer
(the step in Lab 6's bars). S and W from Lab 5 are per unit feed and are multiplied by the **feed flow F**, so doubling F
halves every residence time.

> **Worked example.** F = 1 L/min, S = 2.9, W = 0.45 L/min. In extraction, $S + L = 4.35$ L/min, so
> $\tau_{mix} = 8/4.35 = 1.84$ min and $\tau_{set} = 40/4.35 = 9.20$ min. In scrub, $S + L = 3.35$ L/min, giving 2.39 and
> 11.94 min. Hold-up is $(n + m)(V_{mix} + V_{set}) = 20 \times 48 = 960$ L, and hold-up ÷ F = 16 h.

**Residence-time distribution.** A perfectly mixed vessel has an exponential residence-time distribution,
$E(t) = e^{-t/\tau}/\tau$. Real settlers are closer to **plug flow** (a dead time) with some back-mixing. The lab
treats both units as perfectly mixed (B17).

**Phase volumes and interface level.** Each unit holds both phases. The lab splits volumes in the nominal flow ratio,
with organic fraction $\phi_o = S/(S+L_n)$. In a real settler the **interface level** is set by weirs, and it is an
**integrating** variable: any imbalance between aqueous in and out moves the level steadily. It needs its own level
control (B14), which the lab assumes is perfect.

### B6 · Mass-transfer rate and stage efficiency  → *Lab 6*
Real stages do not reach equilibrium. From A1.6, transfer in the mixer is modelled as **first order**:

$$\text{rate to organic} = V_o^{mix}\,\frac{D\,x^{mix} - y^{mix}}{\tau_{mt}}$$

**Derivation of the approach to equilibrium.** Take any quantity $z$ in a well-mixed vessel. It enters at $z_{in}$, is
washed out with residence time $\tau$, and relaxes towards equilibrium $z^*$ with time constant $\tau_{mt}$. At steady state
$0 = (z_{in} - z)/\tau + (z^* - z)/\tau_{mt}$, so the fraction of the possible change achieved is

$$\eta = \frac{z - z_{in}}{z^* - z_{in}} = \frac{\tau_{mix}}{\tau_{mix} + \tau_{mt}}$$

This plays the role of a **Murphree stage efficiency**, $E_M = (y_{out} - y_{in})/(y^* - y_{in})$. At the defaults
$\eta$ = 0.902 in extraction and 0.923 in scrub. Lower efficiency acts like fewer ideal stages: Lab 6's sweep shows both
purities falling from the ideal 79.6 % to 78.1 % (raffinate) and 78.8 % (extract) at $\tau_{mt}$ = 12 s, and further as
$\tau_{mt}$ grows. Larger mixers or more intense mixing raise $\eta$. Larger settlers do not, but they add hold-up and slow
the dynamics.

### B7 · The plant model, eigenvalues and numerical integration  → *Labs 6–10*
Each stage $i$ has a mixer ($x_i^{mix}, y_i^{mix}$) and a settler ($x_i^{set}, y_i^{set}$) for each element. The
superscripts are spelled out because $m$ already means the number of scrub stages. The aqueous enters mixer $i$ from
settler $i+1$, plus the feed at stage $n$, and the organic enters from settler $i-1$:

$$V_a^{mix}\dot x_i^{mix} = L_{i+1}x_{i+1}^{set} + F c_F[i=n] - L_i x_i^{mix} - V_o^{mix}\,\frac{D_i x_i^{mix} - y_i^{mix}}{\tau_{mt}}$$
$$V_o^{mix}\dot y_i^{mix} = S\,y_{i-1}^{set} - S\,y_i^{mix} + V_o^{mix}\,\frac{D_i x_i^{mix} - y_i^{mix}}{\tau_{mt}}$$
$$V_a^{set}\dot x_i^{set} = L_i\,(x_i^{mix} - x_i^{set}),\qquad V_o^{set}\dot y_i^{set} = S\,(y_i^{mix} - y_i^{set})$$

**State-space form.** Stacking the $4(n+m)$ states gives $M\dot u = -A\,u + b$, with $M$ the diagonal matrix of phase
volumes. Its poles are the eigenvalues of $-M^{-1}A$ (B4).

**Banded structure.** Ordering the unknowns $[x^{mix}, y^{mix}, x^{set}, y^{set}]$ stage by stage keeps every non-zero
within six places of the diagonal (**half-bandwidth 6**): mixer $i$ couples to settler $i+1$ at offset +6 and to settler
$i-1$ at offset −2. For a matrix of size $N_u = 4(n+m)$, a banded LU factorisation costs $O(N_u\,k_l\,k_u)$ instead of
$O(N_u^3)$. It needs no pivoting here because
the matrix is a diagonally dominant **M-matrix** (every outflow is at least as large as the matching inflows).

**Stiffness and the choice of integrator.**
* **Explicit Euler**, $u^{k+1} = u^k + \Delta t\,f(u^k)$, multiplies each mode by $1 + \lambda\Delta t$ per step. It is
  stable only if $|1 + \lambda\Delta t| < 1$, that is $\Delta t < 2/|\lambda_{max}|$. With $|\lambda_{max}| \approx 13.5$ /min
  this means $\Delta t < 0.15$ min, or about 19,500 steps for 48 h, even though nothing of interest happens that fast.
* **Implicit Euler**, $(M/\Delta t + A)\,u^{k+1} = (M/\Delta t)\,u^k + b$, multiplies each mode by $1/(1 - \lambda\Delta t)$.
  That factor is below 1 for every stable $\lambda$ and every $\Delta t$ (**A-stable**). The lab uses $\Delta t$ = 2 min. The fast modes
  are damped rather than resolved, which is harmless because they settle in seconds.
* **Steady state** is a single implicit step with an enormous $\Delta t$, which reduces to $A\,u = b$. As
  $\tau_{mt}\to0$ it reproduces the ideal cascade of A8 (one of the tests on page 4).

### B8 · Start-up dynamics  → *Lab 7*
At $t = 0$ the plant is full of metal-free liquor and the feed is switched on. Metal spreads out from the feed stage, the
internal profiles of A8 build up (Lab 7's snapshots, light to dark with time), and the products slowly approach
specification.

* **Masking.** At first the products carry almost no metal, so their "purity" is meaningless. Each purity is shown only once that
  product carries 5 % of its steady metal flow.
* **Settling time** is the last moment either purity is outside **±1 point** of its final value. The default plant
  settles in **23 h**. That is about 1.4 × (hold-up ÷ F) and about 3 × the dominant 7–8 h time constant (B4): a first-order
  mode reaches 95 % in $3\tau$. The internal metal inventory near the feed must be built up from the feed itself, and that
  is what sets the pace.
* **Practice.** Plants shorten start-up by pre-loading stages with solutions of the right composition, starting at total
  reflux, or recycling off-spec product until the profiles are established.

### B9 · Process identification from step tests  → *Lab 8*
A controller is designed from a **model** of how the CV responds to the MV. The simplest experiment is an **open-loop step
test**:

1. Wait for a steady state.
2. Step the MV by an amount large enough to see clearly above measurement noise, but small enough to stay nearly linear
   (a few %).
3. Record the CV until it settles.
4. Repeat in the opposite direction to reveal nonlinearity.

**Steady-state gain.** $K_p = \Delta y_\infty/\Delta u$. In Lab 8, a +5 % step in S gives −20.35 points per L/min and a
−5 % step gives −22.75. The controller uses the average of the two, −21.55, which equals the central difference of the
±5 % steady states. The two step gains differ by about 11 % (±6 % around the central value). That is a gain uncertainty
every tuning rule inherits before any other model error, and Lab 8 now shows both step gains side by side.

**Smith's two-point method.** For an FOPDT model, $y(t) = 1 - e^{-(t-\theta)/\tau}$ (normalised) reaches 28.3 % at
$t = \theta + \tau/3$ and 63.2 % at $t = \theta + \tau$. Subtracting the two:

$$\tau = 1.5\,(t_{63} - t_{28}),\qquad \theta = t_{63} - \tau$$

> **Worked example.** For the +5 % step, $t_{28}$ = 2.55 h and $t_{63}$ = 7.19 h, so $\tau$ = 1.5 × 4.64 = **6.96 h** and
> $\theta$ = 7.19 − 6.96 h = **14 min**. The analyzer adds 10 min, so the controller sees $\theta_{tot}$ = 24 min.

Other methods are the tangent (reaction-curve) method, least-squares fitting, pseudo-random binary input
sequences, and **relay auto-tuning**. In relay auto-tuning, an on/off relay of amplitude $h$ makes the loop oscillate
with amplitude $a$, giving $K_u \approx 4h/(\pi a)$ and the ultimate period $P_u$ directly (B11).
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
### B10 · Feedback control laws: on/off, P, PI and PID  → *Lab 10*
**On/off control** switches the MV fully on or fully off. It is simple, but the CV cycles constantly. It suits
thermostats, not product quality.

**Proportional (P) control:** $u = \bar u + K_c\,e$. The output is proportional to the error. The
**proportional band** is $PB = 100\%/K_c$ when signals are in % of span. **P control leaves an offset.** For a
disturbance that would move the CV by $\Delta y_{OL}$ in open loop, the final value theorem applied to the regulator
equation of B2 gives

$$\Delta y_{\infty} = \frac{\Delta y_{OL}}{1 + K_c |K_p|} = \frac{\Delta y_{OL}}{1 + LG}$$

so a higher gain reduces the offset but never removes it.

> **Worked example (Lab 10, P only).** The +20 % feed step moves the CV by 6.97 points in open loop. With LG = 2,
> linear theory predicts an offset of 6.97/3 = 2.32 points. The simulation gives **2.55**. The difference comes from the
> bilinear plant (B3): the gain is not quite constant.

**Integral (I) action** adds the accumulated error:

$$u = \bar u + K_c\Big(e + \frac{1}{T_i}\int_0^t e\,dt\Big)\qquad\Longleftrightarrow\qquad G_c(s) = K_c\Big(1 + \frac{1}{T_i s}\Big)$$

The integral keeps moving the MV as long as any error remains, so at steady state $e = 0$: **no offset**. The cost is
phase lag (up to −90° at low frequency), which pushes the loop towards oscillation (B11). A smaller **integral time**
$T_i$ means stronger integral action.

**Derivative (D) action**, $K_c T_d\,de/dt$, anticipates the error from its slope and adds phase lead. It also
amplifies measurement noise, so it needs a filter $T_d s/(\alpha T_d s + 1)$ and is usually applied to the measurement
rather than the error, to avoid a "kick" on setpoint changes. On slow, sampled, noisy analyzer loops like this one, D action
gains little, so **PI is the industrial standard** and is what the lab uses.

**PID forms.** *Ideal (ISA):* $K_c(1 + 1/(T_i s) + T_d s)$. *Series:* $K_c'(1 + 1/(T_i' s))(1 + T_d' s)$. Parameters
are not interchangeable between forms. In a digital system, the **velocity form**
$\Delta u_k = K_c\big[(e_k - e_{k-1}) + (\Delta t/T_i)\,e_k\big]$ is common. Sampling with a zero-order hold adds an
effective dead time of about $\Delta t/2$.

**Loop gain.** The lab specifies the dimensionless **loop gain** $LG = K_c\,|K_p|$ and computes $K_c = LG/|K_p|$ from the
±5 % gain (−21.55 points per L/min). LG 2 gives $K_c$ = 0.093 L/min per point.

**Windup and anti-windup.** When the MV hits a limit (here S may move only ±50 %, the **Solvent-flow limit**), the
integral keeps accumulating error it cannot act on. When the error finally reverses, the swollen integral holds the MV
on the limit too long, causing a large overshoot. Remedies:
* **Conditional integration (clamping)**, used here: freeze the integral while the output is saturated and the error
  would drive it further into saturation.
* **Back-calculation:** feed the difference between the saturated and unsaturated output back into the integrator.

The lab's test with a ±20 % limit and the pH disturbance keeps S on its limit 98 % of the time. The CV cannot return to
setpoint (an offset of about 8 points), but the integral does not wind up. **Bumpless transfer** initialises the integral
when switching from manual to automatic so that the output does not jump.

### B11 · Closed-loop stability and frequency response  → *Lab 9*
**Characteristic equation.** From B2, the closed-loop poles are the roots of $1 + L(s) = 0$, where
$L = G_c G_p G_m$. With dead time this equation is transcendental, so algebraic tests such as Routh's do not apply
directly. **Frequency response** handles it naturally.

**Frequency response.** A stable linear system driven by $\sin\omega t$ settles to a sinusoid of the same frequency,
scaled by $|G(j\omega)|$ (the **amplitude ratio**) and shifted by $\angle G(j\omega)$ (the **phase**):

| Element | Amplitude ratio | Phase |
|---|---|---|
| $K/(\tau s + 1)$ | $K/\sqrt{1 + \omega^2\tau^2}$ | $-\arctan(\omega\tau)$, never below −90° |
| $e^{-\theta s}$ | 1 | $-\omega\theta$, **without limit** |
| PI: $K_c(1 + 1/(T_i s))$ | $K_c\sqrt{1 + 1/(\omega T_i)^2}$ | $-\arctan(1/(\omega T_i))$, between −90° and 0 |

For the lab's loop, $L(j\omega) = LG\,(1 + \frac{1}{j\omega T_i})\,\frac{e^{-j\omega\theta}}{1 + j\omega\tau}$, with
$\theta$ = process dead time + analyzer delay. Magnitudes multiply and phases add. On a **Bode plot** (log magnitude and
phase against log frequency, the two panels of Lab 9), each element's contribution is easy to see.

**Bode stability criterion** (for open-loop-stable loops with monotonic phase): the closed loop is stable if $|L| < 1$ at
the **phase-crossover frequency** $\omega_{180}$, where $\angle L = -180°$. A signal that goes round the loop
inverted (−180°) and amplified (|L| > 1) grows without limit.

* **Gain margin** $GM = 1/|L(j\omega_{180})|$: the factor by which the gain could rise before instability.
* **Phase margin** $PM = 180° + \angle L(j\omega_c)$ at the **gain-crossover frequency** $\omega_c$, where $|L| = 1$:
  the extra lag (for example extra dead time $= PM/\omega_c$) the loop could tolerate.
* A common guideline is **GM ≥ 1.7–2** and **PM ≥ 30–45°**. Larger margins mean more robust but slower control.

**The ultimate gain** is the P-only loop gain that puts the loop exactly at the stability limit. For FOPDT,
$\omega_u$ solves $\omega_u\theta + \arctan(\omega_u\tau) = \pi$. Then $LG_u = \sqrt{1 + \omega_u^2\tau^2}$ and the
**ultimate period** is $P_u = 2\pi/\omega_u$. Dead time is what makes $\omega_u$ finite: without it the phase of a
first-order loop never reaches −180°. **Dead time limits performance**, because achievable bandwidth is roughly
$\omega_c \lesssim 1/\theta$.

> **Worked example.** With $\tau$ = 6.96 h and $\theta_{tot}$ = 24 min, $\omega_u$ = 0.067 rad/min, $LG_u$ ≈ **28** and
> $P_u$ ≈ **94 min**. The default PI (LG 2, $T_i$ 120 min) has GM ≈ 12.7 and PM ≈ 49°, which is very robust.

**Model error, and why it matters.** These margins are computed on the FOPDT *model*. Simulating the full plant with
P-only control shows sustained oscillation only at a loop gain between **60 and 65**, with a period of about 46–48 min.
That is twice the model's ultimate gain and half its period. The real plant has less phase lag at these frequencies than
the FOPDT suggests: the solvent enters stage 1, next to the raffinate outlet, so part of the response is almost
immediate, and Smith's method lumps that fast part into an apparent dead time. Here the model errs on the **safe**
side. In practice the error can go either way, which is why margins, not just nominal performance, guide tuning. One
of the page 4 tests checks that the plant still settles at the model's $LG_u$.

**Other tools.** The **Nyquist criterion** generalises the Bode test to any loop. **Padé approximations**
$e^{-\theta s} \approx (1 - \theta s/2)/(1 + \theta s/2)$ allow root-locus analysis. A **Smith predictor** uses a process
model to remove the dead time from the feedback path when $\theta/\tau$ is large.

### B12 · Controller tuning  → *Labs 8, 9*
Tuning chooses $K_c$ and $T_i$ to balance **speed** (small peak deviation, fast recovery) against **robustness** (margins,
tolerance of model error) and **MV effort** (how hard the pumps and reagents are worked). The classic PI rules for an
FOPDT model ($K$, $\tau$, $\theta$), written as loop gain $LG = K_c|K|$, are:

| Rule | $LG$ | $T_i$ | Character |
|---|---|---|---|
| Ziegler–Nichols, ultimate gain (1942) | $0.45\,LG_u$ | $P_u/1.2$ | Aims at quarter-amplitude decay; aggressive |
| Ziegler–Nichols, reaction curve | $0.9\,\tau/\theta$ | $3.33\,\theta$ | Aggressive |
| Cohen–Coon (1953) | $(\tau/\theta)(0.9 + \theta/12\tau)$ | $\theta\dfrac{30 + 3\theta/\tau}{9 + 20\theta/\tau}$ | Aggressive, for larger $\theta/\tau$ |
| Lambda / IMC | $\tau/(\lambda + \theta)$ | $\tau$ | Smooth; $\lambda$ sets closed-loop speed |
| **SIMC** (Skogestad 2003) | $\tau/(\tau_c + \theta)$ | $\min(\tau,\ 4(\tau_c + \theta))$ | $\tau_c = \theta$ for tight but robust control |

> **Worked example ($\tau$ = 6.96 h, $\theta_{tot}$ = 24 min; margins on the FOPDT model; plant response to feed +20 %).**
>
> | Rule | LG | $T_i$ (min) | GM | PM | Plant peak (points) | Plant IAE (point·h) |
> |---|---|---|---|---|---|---|
> | Default | 2.0 | 120 | 12.7 | 49° | 1.83 | 12.1 |
> | ZN ultimate | 12.6 | 78 | 1.9 | 28° | 0.55 | 1.1 |
> | ZN reaction curve | 15.7 | 80 | 1.5 | 22° | 0.49 | 0.86 |
> | Cohen–Coon | 15.8 | 71 | 1.5 | 19° | 0.48 | 0.78 |
> | Lambda (λ = θ) | 8.7 | 418 | 3.1 | 61° | 0.83 | 6.6 |
> | SIMC | 8.7 | 192 | 3.1 | 53° | 0.77 | 3.1 |
>
> The ZN and Cohen–Coon settings perform best on *this* plant, but only because the real plant is more forgiving than
> its model (B11). On the model their phase margins are below 30°, which is too little for a plant with an uncertain
> analyzer delay. Lambda tuning sets $T_i = \tau$ = 7 h, so it removes the integrated error slowly. That suits setpoint
> changes but not disturbances on a lag-dominant process, and it is exactly why SIMC caps $T_i$ at $4(\tau_c + \theta)$.
> **SIMC is the recommended starting point:** good margins and a peak less than half the default's.

**Robustness to model error and noise.** Nominal performance is not enough, so the SIMC tuning (LG 8.7, $T_i$ 192 min) is
tested on plants whose analyzer dead time is 0.5, 1 and 1.5 times the assumed 10 min, with Gaussian analyzer noise of
σ = 0.2 points (the robustness check under Lab 10, also a test on page 4). The feed +20 % peak stays at 0.76–0.81 points and
the loop settles in every case, so the tuning is robust. This is expected for a lag-dominant plant ($\theta/\tau \approx 0.06$,
see B4), where dead time limits the achievable speed only weakly.

The noise shows up somewhere else: it makes the solvent flow move about **45 times more** (total setpoint travel 25.8 against
0.57 L/min), because proportional action passes the noise straight to the pump. Real composition loops therefore
**filter** the analyzer signal, or use a smaller proportional gain, accepting a slightly slower response for much less wear.
"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
### B13 · Beyond single-loop feedback  → *Lab 10*
Feedback acts only after the CV has already deviated. Better strategies use more information.

**Feedforward control.** If a disturbance $D$ is *measured*, the MV can be moved before the CV is affected. From
$Y = G_p U + G_d D$, perfect cancellation needs

$$G_{ff}(s) = -\frac{G_d(s)}{G_p(s)}$$

In practice a **static** feedforward ($G_{ff}(0)$) or a lead-lag approximation is used, always **combined with
feedback** to correct for model error and unmeasured disturbances.

**Ratio control** is the most common static feedforward. The MV is held in a fixed ratio to a measured flow. In SX the
natural form is **S/F (organic/aqueous) ratio control**: when the feed flow rises, the solvent rises with it, which keeps the
extraction factors $E = SD/L$ roughly constant (the scrub flow does not scale, so the compensation is not perfect).
The lab's mode **PI + feedforward ratio (S/F)** sets $S = S_0\,F/F_0$ instantly, and PI trims the rest.

> **Worked example (feed +20 %).** PI alone: peak 1.83 points, IAE 12.1 point·h. PI + S/F ratio: peak **0.63**,
> IAE **4.6**. For the composition, pH and scrub disturbances the feedforward has nothing to measure, so the result
> equals PI alone. Feedforward only helps with disturbances it can see.

**Cascade control.** The composition controller (master, slow) does not drive the pump directly. It sends a setpoint to
a **flow controller** (slave, fast) on the solvent line, and the slave rejects pump and pressure upsets within seconds,
before they reach the composition. **Split-range control** lets one controller drive two valves, for example acid and
alkali. Both are developed in full in B13.1 and B13.2 below.

**Multivariable control.** The plant has two products (raffinate and extract purity) and several possible MVs (S, W,
extraction pH, scrub pH). Each MV affects both products: this is **interaction**. Lab 10 shows it. Holding the raffinate
with S makes extract purity fall from 78.8 % to 73.6 % after the feed step. Tools:
* The **relative gain array (RGA)**: for a 2×2 system, $\lambda_{11} = 1/(1 - K_{12}K_{21}/(K_{11}K_{22}))$. Pair each MV with
  the CV whose $\lambda$ is closest to 1, and avoid negative $\lambda$.
* **Decouplers**, which are feedforward from one controller's output to the other's MV.
* **Model predictive control (MPC)**, which uses a dynamic model to optimise all MV moves over a horizon while respecting
  constraints such as pump limits and the loading limit $Q$. MPC is the industrial standard for interacting, constrained
  plants.

**Inferential and sensitive-stage control.** A product analyzer sees the effect of an upset only after it has travelled
through the cascade. Measuring the composition at an **intermediate stage**, where the profile is steep and responds
early, gives a faster CV. This is the SX analogue of controlling a sensitive tray temperature in distillation, with the
product analyzer trimming the setpoint. **Soft sensors** infer composition from faster measurements such as flows, pH
and absorbance.

**Other structures.** **Override (selector) control** lets a constraint controller take over the MV near a limit, for
example to keep organic loading below $Q$. **Gain scheduling** changes controller gains with the operating point to
handle nonlinearity.

"""
    )
    return


@app.cell(hide_code=True)
def _(PAGES, control_blocks_svg, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.vstack([
        mo.md(r"""
#### B13.1 · Cascade control in depth  → *Labs 10, 11, 12a*
**The problem it solves.** Some disturbances enter close to the manipulated variable, not in the process. A drop in
solvent supply pressure, a worn pump or a sticking valve changes the solvent flow S immediately. A single composition loop
cannot see this until the extra metal has worked its way through the cascade and the analyzer: hours of off-spec
product for an upset that a flow meter detects in seconds.

**The structure (Figure B1a).** Two controllers and two measurements work one final control element:

* the **primary or master** controller AIC-101 measures the primary CV (raffinate composition) and computes a
  **setpoint for the secondary loop** instead of a valve position;
* the **secondary or slave** controller FIC-101 measures the secondary variable (solvent flow) and moves the valve.

**Analysis of the inner loop.** The valve and pump respond as $G_v(s) = K_v/(\tau_v s + 1)$: here
$K_v = S_0/50$ L/min per % and $\tau_v$ = 6 s. With IMC tuning, $K_{c2} = \tau_v/(K_v\lambda)$ and $T_{i2} = \tau_v$.
The PI zero cancels the valve pole:

$$L_2(s) = K_{c2}\frac{T_{i2}s + 1}{T_{i2}s}\cdot\frac{K_v}{\tau_v s + 1} = \frac{1}{\lambda s}
\quad\Rightarrow\quad \frac{S}{S_{sp}} = \frac{1}{\lambda s + 1}$$

So the master no longer sees a valve with uncertain gain. It sees a clean first-order lag of $\lambda$ = 12 s and unit gain.
A disturbance $d_2$ entering inside the inner loop (supply pressure scales $K_v$) reaches S through the sensitivity
function $1/(1 + L_2) = \lambda s/(\lambda s + 1)$. That is zero at steady state, and it dies out with time constant $\lambda$.

> **Worked example (Lab 12a, supply pressure −15 %).** *Cascade:* the flow dips to 2.57 L/min, is back within 1 % of
> 2.90 L/min after 39 s, and FIC-101 opens the valve from 50 % to 50/0.85 = **58.8 %**. The raffinate composition
> barely moves (peak 0.004 points). *Single loop:* AIC-101's output is read as a valve position, so S falls to 2.47 L/min
> and stays there until the composition loop reacts through the 24-min dead time and 7-h plant: peak **2.08 points**
> after 3.7 h, IAE 15.4 point·h.

**Design rules.**
1. The secondary measurement must respond to the disturbances you want to reject, and before the primary does.
2. The inner loop must be much faster than the outer loop: at least 3–5 times, preferably about 10 times. Here the ratio
   is about 2,000 (12 s against 7 h). That is why switching from an ideal flow loop to a real cascade changes none of the
   section 10 results (a test on page 4 checks this).
3. **Tune from the inside out.** Tune the slave first, then put it in cascade mode and tune the master. The master's model
   now includes the closed inner loop.
4. The slave often needs only P action, because the master's integral removes any offset. A PI slave is used here so that
   S tracks its setpoint exactly.

**Operating practice.** The slave has three modes: manual, automatic (local setpoint) and **cascade** (remote setpoint
from the master). When the slave is not in cascade, the master must **track** the slave's setpoint, so that switching
back is bumpless. When the slave's valve saturates, the master must stop integrating ("external reset" or conditional
integration based on the slave's status), or the master winds up. The lab's ±50 % limit on AIC-101's output is the
slave's setpoint range. Other cascades in SX plants: settler interface level → aqueous outflow (FIC), pH → reagent
flow (FIC on each dosing line), mixer temperature → steam or cooling-water flow.

#### B13.2 · Split-range control  → *Labs 10, 11, 12b*
**The problem it solves.** Sometimes one controller must act through **two final control elements**. This happens when the
process needs opposite actions (heat or cool, acid or alkali, fill or vent), or when one valve cannot cover the whole
range (a small valve for low flows, then a large one). **Split-range control** sends a single controller output to a
**split-range relay** that maps different parts of the output range onto different valves (Figure B1b).

**Why the extraction section needs it.** The extraction pH must stay at its setpoint while the acidity of the feed
varies. Normally the feed is *more* acidic than the setpoint, so **alkali** must be added: this is saponification, as in A1.10.
If the feed becomes *less* acidic than the setpoint, the same controller must switch to adding **acid**. pHIC-201's
output $u$ is split by FY-201:

$$\text{acid valve (FV-201A)} = \max\!\big(0,\ 2\,(50 - u)\big)\ \%,\qquad
\text{alkali valve (FV-201B)} = \max\!\big(0,\ 2\,(u - 50)\big)\ \%$$

At $u$ = 50 % both valves are shut. Moving the output down opens the acid valve and moving it up opens the alkali valve, so
the controller always acts in the same direction: a higher output means more alkali and a higher pH.

**Design issues.**
* **Gap or overlap at the split.** A *gap* (dead band) gives a range of $u$ in which nothing happens, so the loop
  sticks and limit-cycles. An *overlap* opens both valves at once, so the reagents neutralise each other and are wasted.
  The lab uses neither.
* **Gain matching.** The process gain on each side is (valve capacity × reagent strength) per % output. Here both
  reagents are 1 mol/L and both valves pass 0.05 L/min at 100 %, so the gain is the same on both sides. If the acid were
  3 mol/L, the acid side would have three times the gain: a controller tuned for the alkali side would oscillate after
  crossing the split. The fix is to size the ranges unequally, or to use a different gain on each side.
* **Valve behaviour near closed.** Stiction and poor resolution at small openings are worst exactly at the split, where
  each valve is nearly shut.

**The pH process model.** The aqueous hold-up of the extraction section (V ≈ 160 L) is lumped into one well-mixed volume.
Its **net acid** $a$ (mol/L, negative = excess base) follows

$$V\frac{da}{dt} = L\,(h_{in} - a) + c\,(q_{acid} - q_{alk}),\qquad
[\mathrm{H^+}] = \frac{a + \sqrt{a^2 + 4K_w}}{2},\quad \mathrm{pH} = -\log_{10}[\mathrm{H^+}]$$

where $h_{in}$ is the acidity of the scrub liquor and feed entering extraction. The pH from the charge balance is the
**titration curve**. While $a \gg 10^{-7}$ the pH is $-\log_{10}a$, but as $a$ passes through zero the pH jumps by
several units.

* **Steady output:** $u_0 = 50 + 50\,L\,(h_{in} - h_{sp})/(q_{max}c)$, which is 63.9 % at the defaults (alkali valve 27.8 %).
* **Linearised gain:** $K_p = \dfrac{d\,\mathrm{pH}}{du} = \dfrac{2q_{max}c/100}{L\,h\ln 10} = 0.0238$ pH per %, and
  $\tau = V/L$ = 110 min. The gain is inversely proportional to $[\mathrm{H^+}]$: at pH 3.9 it would be 100 times larger.
  That is the classic **pH nonlinearity** that makes many pH loops need gain scheduling.
* **Tuning (lambda):** $K_c = LG/K_p$, $T_i = \tau$. With LG = 4, $K_c$ = 168 % per pH unit, $T_i$ = 110 min, and the
  closed-loop time constant is about $\tau/LG$ ≈ 28 min.

> **Worked example (Lab 12b).**
> * **Feed acidity −80 %:** the feed now brings less acid than the setpoint needs. pHIC-201 moves from 63.9 % (alkali) down
>   through the split to **43.9 % (acid valve 12.2 %)**. The pH deviates at most 0.08, and the composition loop sees a peak
>   of 4.6 points. With the valves in **manual**, the alkali keeps flowing, the net acid passes zero and the pH runs up the
>   titration curve to about **11**. The lab flags this as outside the model; a real plant would precipitate rare-earth
>   hydroxides and form crud.
> * **Feed acidity +50 %:** the output rises to 76.4 % (alkali 52.8 %), and the pH deviates at most 0.05. In manual the pH
>   settles at 1.67 and the raffinate CV is off by 25 points.

**pH control as a protective inner layer.** Every extraction-stage $D$ changes by a factor of $10^{3\Delta\mathrm{pH}}$. A
good pH loop therefore removes acidity disturbances before they reach the composition loop. The "Extraction pH −0.05"
upset, when modelled as extra feed acid, gives a composition peak of 4.4 points with manual valves but only
**0.57 points** with split-range control. The flip side: with a *dynamic* pH, a +20 % feed step also brings extra acid,
and the composition peak becomes 2.45 points instead of 1.83. The fixed-pH assumption of sections 5–9 was optimistic.
"""),
        mo.Html(control_blocks_svg()),
        mo.md("*Figure B1. Block diagrams of the two inner-loop strategies used in Labs 10–12. Orange arrows are "
              "disturbances; blue marks the fast inner loop.*"),
    ])
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[1])
    mo.md(
        r"""
### B14 · Instrumentation and control of real SX plants
* **Flow control on every stream.** Magnetic or Coriolis flow meters with pump speed control (FIC) on feed, solvent,
  scrub and strip. O/A ratio controllers tie solvent to feed.
* **Acidity.** (Split-range pH control is developed in B13.2.) pH is a strongly nonlinear variable: the titration curve is steep near neutrality. Electrodes also foul in
  organic-contaminated streams. Plants often control the **saponification degree** (alkali flow in ratio to solvent flow) and the
  acid strength of scrub and In *Ideal pH* mode the lab's fixed pH per stage idealises this layer. In *Split-range* or *Manual* mode the extraction pH is dynamic (B13.2).
* **Settler interface level.** This is an integrating variable, controlled by adjustable weirs or by the aqueous
  outflow. Losing it sends one phase out with the other.
* **Mixer phase continuity**, held by internal recycle, and **temperature**, because $D$ and phase separation both depend
  on it.
* **Composition analyzers.** These include on-line X-ray fluorescence, and visible-light spectrophotometry: Pr³⁺ and Nd³⁺
  absorb at characteristic wavelengths, which makes on-line monitoring of Pr/Nd circuits possible. Laboratory ICP analysis
  is slow. Sample lines and analysis cycles cause the **analyzer dead time** in Lab 9 and Lab 10.
* **Solvent inventory and quality:** make-up, entrainment losses and degradation.
* **Alarms, interlocks and safety systems.** The diluent is flammable, so ventilation, low static generation and
  fire protection are part of the design.

#### Reading the lab's P&ID  → *Lab 11*
A **piping and instrumentation diagram** (P&ID) shows the process equipment, the process streams and every instrument
and control loop. Its conventions follow ISA-5.1:

| Symbol | Meaning |
|---|---|
| Solid line with arrow | Process stream (organic to the right, aqueous to the left) |
| Dashed line | Instrument signal (measurement or controller output) |
| Circle ("bubble") with a horizontal line | Instrument function mounted in the control room / DCS |
| Tag letters | First letter = measured variable (F flow, A analysis, L level, pH); next letters = function (T transmitter, I indicator, C controller, Y relay/computation) |
| Tag number | Loop number: every instrument in one loop shares it (AT-101 → AIC-101 → FIC-101) |
| Bow-tie | Control valve, or a pump speed drive acting as the final control element |

**Loops drawn in Lab 11:**

* **FIC-101 (solvent flow)** is the fast inner loop. It holds S at its setpoint by adjusting the solvent valve or pump.
  Its readout shows the flow, the setpoint coming from AIC-101, the valve opening and (during a supply upset) the
  supply pressure.
* **AT-101 → AIC-101 → FIC-101** is the composition loop. The analyzer on the raffinate (with its dead time) feeds the
  PI controller, whose output is the **setpoint** of FIC-101. This is **cascade control** (B13.1). In *single-loop*
  mode, FIC-101 is greyed and AIC-101's signal bypasses it straight to the valve. In *MANUAL* the AIC is greyed and its
  output stays fixed, which is how start-up and the open-loop disturbance are run.
* **FT-102 → FY-102 → FIC-101** is the feed-ratio feedforward. FY-102 multiplies the measured feed flow by the S/F ratio.
  It is active (black) only in the "PI + feedforward ratio" mode.
* **FIC-103** holds the scrub flow W. In the "Scrub flow −20 %" disturbance it is the scrub flow itself that is
  stepped, as if this loop's setpoint had been changed wrongly.
* **pHIC-201 → FY-201 → FV-201A (HCl) / FV-201B (NaOH)** is the **split-range** pH loop of the extraction section
  (B13.2). The readout shows the live pH, the controller output and which side of the split it is on, and each valve's
  opening. It is greyed in *Ideal pH* mode (fixed pH, as in sections 5–9). In *Manual*, the valves stay at their initial
  openings.
* **pHIC-202** holds the scrub acidity, and **LIC** loops (one per settler, drawn once) hold each interface level.
  The lab treats both as perfect (B14, B17).

**The stage symbols are live.** Each stage is drawn as a settler with its organic layer on top and its aqueous layer
below. The bars show the light and heavy element concentrations leaving that stage. Change n or m in section 5 and the
number of stages redraws. ▲/▼ marks stages whose metal content is still rising or falling by more than 2 % per hour.
During start-up (B8) the arrows show the profile filling outward from the feed stage. After a disturbance (B15) they show
the upset travelling through the cascade, and in closed loop the controller pulling it back.

### B15 · The disturbances in this lab  → *Lab 10*
Each is applied as a step at $t = 0$ from steady state. The last three act through the inner loops and need the
*Cascade/Single loop* or *Split-range/Manual* options in Lab 10; in *Ideal* modes they have no effect.

| Disturbance | Physical effect | Open loop (Pr|Nd) | Can feedforward help? |
|---|---|---|---|
| **Feed flow +20 %** | More aqueous flow and metal in extraction, so $E = SD/L$ falls | Heavy share in raffinate 21.9 → 28.9 % | Yes: feed flow is measured (S/F ratio) |
| **Feed composition 50:50 → 60:40** | More heavy element at the same flows | → about 29.5 % | Only with a feed analyzer |
| **Extraction pH −0.05** | $D$ falls by $10^{0.15} \approx 1.41$ in every extraction stage | → about 37 %, the largest upset | Better acidity control is the real fix |
| **Scrub flow −20 %** | Less wash liquor, so less metal is returned from the organic | Raffinate *cleaner* (about 18 %), extract dirtier | The scrub flow controller should prevent it |
| **Solvent supply pressure −15 %** | Valve passes 15 % less solvent for the same opening | Cascade: none (FIC-101 reopens the valve in under a minute). Single loop: CV peak 2.1 points | Rejected by **cascade** control (B13.1) |
| **Feed acidity +50 %** | More acid enters extraction; pH falls unless more alkali is added | Split range: pH −0.05 at worst. Manual valves: pH 1.67, CV off by 25 points | Rejected by the **split-range** pH loop (B13.2) |
| **Feed acidity −80 %** | Feed brings less acid than the setpoint needs; the controller must switch to acid | Split range crosses to acid (output 64 % → 44 %). Manual valves: pH runs to about 11 | Only split-range control can do both directions |

The last row shows why a single CV can mislead: the controlled raffinate improves while the uncontrolled extract
degrades.

### B16 · Measuring control performance  → *Lab 10*
| Measure | Definition | What it rewards |
|---|---|---|
| Peak deviation | $\max |y - y_{sp}|$ | Fast initial response |
| IAE | $\int |e|\,dt$ (point·h) | Small and short deviations; the lab's main index |
| ISE | $\int e^2\,dt$ | Penalises large errors most |
| ITAE | $\int t\,|e|\,dt$ | Penalises errors that persist |
| Offset | $y(\infty) - y_{sp}$ | Zero with integral action, unless the MV saturates |
| Overshoot, decay ratio, settling time | From the shape of the response (B4) | Smoothness |
| MV effort and time on a limit | Movement of S and saturation | Gentle use of equipment; feasibility |
| Other product | Extract purity under control | Exposes interaction (B13) |

### B17 · Assumptions of Part B
* The pH is fixed in each stage, and $D$ is constant: the model is linear in concentrations and bilinear in flows.
* Mixers and settlers are perfectly mixed. There is no plug flow in settlers, no hydraulic (level) dynamics, no transfer in
  settlers, and phase volumes stay fixed at the nominal split.
* $\tau_{mt}$ = 12 s, the 8 L mixer and 40 L settler, the ±50 % MV limit and the analyzer (a pure dead time, continuous,
  noise-free unless the Lab 10 noise slider is used) are **teaching estimates**. There is no valve stiction, nonlinear
  valve characteristic or level dynamics.
* The composition controller acts once per 2‑min integration step (5 min in Lab 12). Feedforward is static.
* The flow loop is either ideal or a PI cascade on a first-order valve (6 s) with linear characteristic. The supply upset
  scales the valve gain.
* The extraction pH is either fixed (ideal) or one lumped strong-acid/strong-base balance over the extraction-section
  aqueous (no buffering by the extractant, no metal hydrolysis). The pH used in $D$ is clamped to ±1 of setpoint, beyond
  which results are flagged. The pH electrode is a 30 s lag. Inner loops are integrated in 3‑s sub-steps.
* The process gain comes from steady-state perturbation and the FOPDT model from Smith's method. Both approximate a
  nonlinear, 80-state plant. The frequency-response margins are therefore model-based (see B11 for how far they differ).
* Implicit Euler with 2‑min steps is accurate for the slow dynamics but damps anything faster than a few minutes.
"""
    )
    return


# ============================================================================
# PAGE 3: Interactive lab — controls (created once, displayed on page 3)
# ============================================================================
@app.cell(hide_code=True)
def _(ELEMENTS, mo):
    # Section 1 and 2 controls
    sl_C = mo.ui.slider(0.1, 1.0, 0.05, value=0.5, label="Extractant C (mol/L)", show_value=True)
    sl_OA1 = mo.ui.slider(0.2, 5.0, 0.1, value=1.0, label="O/A", show_value=True)
    ms_els1 = mo.ui.multiselect(ELEMENTS, value=ELEMENTS, label="Elements")
    sw_ce4 = mo.ui.switch(value=False, label="Ce(IV) switch (+4 on log D for Ce, illustrative)")
    sl_purity = mo.ui.slider(0.99, 0.9999, 0.0001, value=0.999, label="Target purity (both products)", show_value=True)
    # Section 3 controls
    sl_pH3 = mo.ui.slider(1.0, 3.0, 0.05, value=2.0, label="pH", show_value=True)
    sl_OA3 = mo.ui.slider(0.2, 5.0, 0.1, value=1.0, label="O/A", show_value=True)
    ms_els3 = mo.ui.multiselect(ELEMENTS, value=["La", "Ce", "Pr", "Nd"], label="Elements")
    # Section 4 controls
    dd_el4 = mo.ui.dropdown(ELEMENTS, value="Nd", label="Element")
    sl_xF4 = mo.ui.slider(5, 80, 1, value=40, label="Feed (mmol/L)", show_value=True)
    sl_OA4 = mo.ui.slider(0.25, 4.0, 0.05, value=1.0, label="O/A", show_value=True)
    sl_pH4 = mo.ui.slider(1.5, 3.0, 0.05, value=2.3, label="pH", show_value=True)
    sl_N4 = mo.ui.slider(1, 8, 1, value=3, label="Stages n", show_value=True)
    sl_C4 = mo.ui.slider(0.1, 1.0, 0.05, value=0.5, label="Extractant C (mol/L)", show_value=True)
    return (
        dd_el4,
        ms_els1,
        ms_els3,
        sl_C,
        sl_C4,
        sl_N4,
        sl_OA1,
        sl_OA3,
        sl_OA4,
        sl_pH3,
        sl_pH4,
        sl_purity,
        sl_xF4,
        sw_ce4,
    )


@app.cell(hide_code=True)
def _(PAIR_DEFAULTS, mo):
    dd_pair = mo.ui.dropdown(list(PAIR_DEFAULTS), value="Pr|Nd", label="Pair (light|heavy)")
    return (dd_pair,)


@app.cell(hide_code=True)
def _(mo):
    LOADING_MODELS = {"Dilute (constant D)": "dilute",
                      "Competitive loading (isotherm, Q = C/6)": "competitive"}
    dd_load = mo.ui.dropdown(list(LOADING_MODELS), value="Dilute (constant D)", label="Loading model")
    sl_beta = mo.ui.slider(0.5, 2.0, 0.05, value=1.0, label="β multiplier (sensitivity)", show_value=True,
                           debounce=True)
    return LOADING_MODELS, dd_load, sl_beta


@app.cell(hide_code=True)
def _(CF_DEFAULT, PAIR_DEFAULTS, dd_pair, mo):
    # Re-created whenever the pair changes, so every slider jumps to that pair's defaults.
    _d = PAIR_DEFAULTS[dd_pair.value]
    sl_next = mo.ui.slider(1, 30, 1, value=_d["n_ext"], label="n (extraction stages)", show_value=True, debounce=True)
    sl_nscr = mo.ui.slider(1, 30, 1, value=_d["n_scr"], label="m (scrub stages)", show_value=True, debounce=True)
    sl_S = mo.ui.slider(0.5, 6.0, 0.05, value=_d["S"], label="S (per unit F)", show_value=True, debounce=True)
    sl_W = mo.ui.slider(0.05, 3.0, 0.05, value=_d["W"], label="W (per unit F)", show_value=True, debounce=True)
    sl_pHe = mo.ui.slider(0.5, 3.5, 0.05, value=_d["pH_ext"], label="pH extraction", show_value=True, debounce=True)
    sl_pHs = mo.ui.slider(0.5, 3.5, 0.05, value=_d["pH_scr"], label="pH scrub", show_value=True, debounce=True)
    sl_cF = mo.ui.slider(10, 300, 5, value=CF_DEFAULT, label="Feed total (mmol/L)", show_value=True, debounce=True)
    sl_fh = mo.ui.slider(0.1, 0.9, 0.05, value=0.5, label="Feed heavy fraction", show_value=True, debounce=True)
    _l, _h = dd_pair.value.split("|")
    dd_mt = mo.ui.dropdown({f"{_h} (heavy)": _h, f"{_l} (light)": _l}, value=f"{_h} (heavy)",
                           label="McCabe–Thiele element")
    return dd_mt, sl_S, sl_W, sl_cF, sl_fh, sl_next, sl_nscr, sl_pHe, sl_pHs


@app.cell(hide_code=True)
def _(CONTROL_MODES, DISTURBANCES, FLOW_MODES, PH_MODES, mo):
    sl_F = mo.ui.slider(0.2, 5.0, 0.1, value=1.0, label="Feed flow F (L/min)", show_value=True, debounce=True)
    sl_Vm = mo.ui.slider(1, 50, 1, value=8, label="Mixer volume (L)", show_value=True, debounce=True)
    sl_Vs = mo.ui.slider(5, 200, 5, value=40, label="Settler volume (L)", show_value=True, debounce=True)
    sl_tmt = mo.ui.slider(1, 120, 1, value=12, label="τ_mt (s)", show_value=True, debounce=True)
    dd_dist = mo.ui.dropdown(list(DISTURBANCES), value="Feed flow +20%", label="Disturbance")
    sl_LG = mo.ui.slider(0.25, 5.0, 0.25, value=2.0, label="Loop gain LG", show_value=True, debounce=True)
    sl_Ti = mo.ui.slider(10, 600, 10, value=120, label="Integral time Ti (min)", show_value=True, debounce=True)
    sl_delay = mo.ui.slider(0, 60, 2, value=10, label="Analyzer delay (min)", show_value=True, debounce=True)
    sl_limit = mo.ui.slider(10, 100, 5, value=50, label="Solvent-flow limit (± % of nominal)", show_value=True, debounce=True)
    sl_step = mo.ui.slider(-20, 20, 1, value=5, label="Step in S (% of nominal)", show_value=True, debounce=True)
    dd_mode = mo.ui.dropdown(CONTROL_MODES, value="PI", label="Controller mode")
    dd_flow = mo.ui.dropdown(list(FLOW_MODES), value=list(FLOW_MODES)[0], label="Solvent-flow structure")
    dd_ph = mo.ui.dropdown(list(PH_MODES), value=list(PH_MODES)[0], label="Extraction pH control")
    sl_phLG = mo.ui.slider(0.5, 10, 0.5, value=4.0, label="pHIC-201 loop gain", show_value=True, debounce=True)
    sl_noise = mo.ui.slider(0.0, 1.0, 0.05, value=0.0, label="Analyzer noise σ (points)", show_value=True, debounce=True)
    btn_rob = mo.ui.run_button(label="Run robustness check (SIMC tuning, dead time ×0.5 / ×1 / ×1.5)")
    return (
        btn_rob,
        dd_dist,
        dd_flow,
        dd_mode,
        dd_ph,
        sl_phLG,
        sl_F,
        sl_LG,
        sl_Ti,
        sl_Vm,
        sl_Vs,
        sl_delay,
        sl_limit,
        sl_noise,
        sl_step,
        sl_tmt,
    )


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[2])
    mo.md(
        "## 3 · Interactive lab\n"
        "The lab has two halves of equal weight. **Part A, Separations** (sections 1–5) goes from one equilibrium "
        "contact to a full extraction/scrub cascade. **Part B, Process dynamics and control** (sections 6–12) turns that "
        "cascade into a mixer-settler plant and controls it. Every chart updates live. Each section has a matching "
        "background chapter on page 2 (Technical Background), and the code is on page 4.\n\n"
        "---\n## Part A · Separations"
    )
    return


# --------------------------------------------------- Section 1: % extracted vs pH
@app.cell(hide_code=True)
def _(
    COLORS,
    ELEMENTS,
    INK,
    PAGES,
    distribution_ratio,
    label_axes,
    mo,
    ms_els1,
    nav,
    new_figure,
    np,
    pH50,
    percent_extracted,
    sl_C,
    sl_OA1,
    sw_ce4,
):
    mo.stop(nav.value != PAGES[2])
    _pH = np.linspace(0.0, 3.5, 351)
    _fig, (_ax,) = new_figure(1, 7.5, 3.8)
    _rows = []
    for _k, _el in enumerate([e for e in ELEMENTS if e in ms_els1.value]):
        _D = distribution_ratio(_el, _pH, sl_C.value, sw_ce4.value)
        _ax.plot(_pH, percent_extracted(_D, sl_OA1.value), color=COLORS[_el], lw=2)
        # 50 % point at the chosen O/A: D * O/A = 1
        _p50 = pH50(_el, sl_C.value, sw_ce4.value) - np.log10(sl_OA1.value) / 3.0
        if 0.0 <= _p50 <= 3.5:
            _ax.plot([_p50], [50], "o", ms=7, color=COLORS[_el], mec="white", mew=1.5)
            # stagger labels above/below so close neighbours (Pr, Nd) do not collide
            _ax.annotate(_el, (_p50, 50), xytext=(5, 8 if _k % 2 == 0 else -16), textcoords="offset points",
                         fontsize=9, color=INK)
        _rows.append({"Element": _el, "pH50 (O/A = 1)": round(float(pH50(_el, sl_C.value, sw_ce4.value)), 3),
                      "pH at 50 % (this O/A)": round(float(_p50), 3),
                      "D at pH 2.3": float(f"{float(distribution_ratio(_el, 2.3, sl_C.value, sw_ce4.value)):.4g}")})
    _ax.set_xlim(0, 3.5)
    _ax.set_ylim(0, 100)
    label_axes(_ax, "Single-stage extraction (dots mark 50 %)", "Equilibrium pH", "% extracted")
    mo.vstack([
        mo.md("### 1 · % extracted vs pH"),
        mo.hstack([sl_C, sl_OA1, sw_ce4], justify="start", gap=1.5, wrap=True),
        ms_els1,
        _fig,
        mo.ui.table(_rows, selection=None, label="Values (each line is direct-labelled at its 50 % point)"),
    ])
    return


# --------------------------------------------------- Section 2: separation factors
@app.cell(hide_code=True)
def _(
    ACCENT1,
    IDX_SOURCE,
    INK,
    PAGES,
    adjacent_factors,
    fenske_nmin,
    label_axes,
    mo,
    nav,
    new_figure,
    sl_purity,
    sw_ce4,
):
    mo.stop(nav.value != PAGES[2])
    _pairs = adjacent_factors(sw_ce4.value)
    _fig, (_ax,) = new_figure(1, 7.5, 3.6)
    _rows = []
    for _i, (_name, _beta) in enumerate(_pairs):
        _b = max(_beta, 1 / _beta)
        _lab = _name if _beta >= 1 else "/".join(reversed(_name.split("/"))) + " (inverted)"
        _est = IDX_SOURCE[_name] == "teaching estimate"
        _ax.bar(_i, _b, width=0.6, color=ACCENT1, alpha=0.55 if _est else 1.0,
                hatch="//" if _est else None, edgecolor="white", linewidth=2)
        _n = fenske_nmin(_beta, sl_purity.value)
        _ax.annotate(f"β={_b:.3g}\nN_min={_n:.1f}", (_i, _b), xytext=(0, 4), textcoords="offset points",
                     ha="center", fontsize=8, color=INK)
        _rows.append({"Pair": _lab, "β": float(f"{_b:.4g}"), "N_min": round(_n, 2), "Source": IDX_SOURCE[_name]
                      + (" + Ce(IV) switch" if sw_ce4.value and "Ce" in _name else "")})
    _ax.set_yscale("log")
    _ax.set_xticks(range(len(_pairs)), [r["Pair"] for r in _rows], fontsize=8)
    _ax.set_ylim(1, max(r["β"] for r in _rows) * 8)
    label_axes(_ax, "Adjacent separation factors (hatched = teaching estimate)", "", "β (log scale)")
    mo.vstack([
        mo.md(f"### 2 · Separation factors and Fenske minimum stages\n"
              f"**Fenske: purity of a split between two elements.**\n\n"
              f"$N_{{min}} = \\ln\\big((P/(1-P))^2\\big)/\\ln\\beta$ with P = {sl_purity.value:.4f} "
              f"(P = 0.999 gives ln(999²)/ln β)."),
        mo.hstack([sl_purity, sw_ce4], justify="start", gap=1.5, wrap=True),
        _fig,
        mo.ui.table(_rows, selection=None),
    ])
    return


# --------------------------------------------------- Section 3: Kremser
@app.cell(hide_code=True)
def _(
    COLORS,
    ELEMENTS,
    INK,
    PAGES,
    distribution_ratio,
    kremser_ceiling,
    kremser_recovery,
    label_axes,
    mo,
    ms_els3,
    nav,
    new_figure,
    np,
    sl_OA3,
    sl_pH3,
):
    mo.stop(nav.value != PAGES[2])
    _N = np.arange(0, 21)
    _fig, (_ax,) = new_figure(1, 7.5, 3.8)
    _rows = []
    for _el in [e for e in ELEMENTS if e in ms_els3.value]:
        _E = float(distribution_ratio(_el, sl_pH3.value)) * sl_OA3.value
        _rec = 100 * kremser_recovery(_E, _N)
        _ax.plot(_N, _rec, "-o", ms=4, lw=2, color=COLORS[_el])
        if _E < 1:
            _ax.axhline(100 * _E, color=COLORS[_el], lw=1, ls="--")
        _ax.annotate(f"{_el} (E={_E:.3g})", (_N[-1], _rec[-1]), xytext=(4, 0), textcoords="offset points",
                     fontsize=8, color=INK, va="center")
        _rows.append({"Element": _el, "E": float(f"{_E:.4g}"), "n=1 (%)": round(float(_rec[1]), 2),
                      "n=5 (%)": round(float(_rec[5]), 2), "n=20 (%)": round(float(_rec[20]), 2),
                      "Ceiling n→∞ (%)": round(100 * float(kremser_ceiling(_E)), 2)})
    _ax.set_xlim(0, 24)
    _ax.set_ylim(0, 102)
    label_axes(_ax, "Counter-current recovery (dashed = E < 1 ceiling)", "Number of stages n", "% extracted")
    mo.vstack([
        mo.md("### 3 · Kremser recovery vs stages\n**Kremser: recovery of one element.**\n\nFraction left in the raffinate after n stages: x₁/x_F = (E−1)/(E^(n+1)−1), with E = D·O/A (Background A6)."),
        mo.hstack([sl_pH3, sl_OA3], justify="start", gap=1.5, wrap=True),
        ms_els3,
        _fig,
        mo.ui.table(_rows, selection=None),
    ])
    return


# --------------------------------------------------- Section 4: McCabe-Thiele
@app.cell(hide_code=True)
def _(
    ACCENT1,
    COLORS,
    INK,
    INK2,
    PAGES,
    dd_el4,
    distribution_ratio,
    isotherm,
    kremser_raffinate_fraction,
    label_axes,
    mccabe_thiele,
    mo,
    nav,
    new_figure,
    np,
    sl_C4,
    sl_N4,
    sl_OA4,
    sl_pH4,
    sl_xF4,
):
    mo.stop(nav.value != PAGES[2])
    _el, _xF, _OA, _N = dd_el4.value, float(sl_xF4.value), sl_OA4.value, sl_N4.value
    _D = float(distribution_ratio(_el, sl_pH4.value, sl_C4.value))
    _Q = 1000 * sl_C4.value / 6
    # stages i = 1..n from the raffinate end: xs = [x_1..x_{n+1}=x_F], ys = [y_1..y_n]
    _x1, _xs, _ys = mccabe_thiele(_xF, _D, _OA, _N, _Q)
    _fig, (_ax,) = new_figure(1, 7.5, 4.2)
    _xx = np.linspace(0, _xF * 1.05, 300)
    _ax.plot(_xx, isotherm(_xx, _D, _Q), color=COLORS[_el], lw=2)
    # the dilute (Kremser) equilibrium line y = D x, for comparison with the loading isotherm
    _ax.plot(_xx, _D * _xx, color=COLORS[_el], lw=1.2, ls="--")
    _xk = min(_xx[-1], 0.9 * min(_Q * 1.08, max(_ys) * 1.25 + 1) / _D)
    _ax.annotate("dilute limit y = D·x (Kremser)", (_xk, _D * _xk), xytext=(6, -4), textcoords="offset points",
                 ha="left", fontsize=8, color=INK2)
    _x1_k = _xF * float(kremser_raffinate_fraction(_D * _OA, _N))
    _xl = min(_xF * 0.5, _xs[1] if len(_xs) > 1 else _xF) * 0.35
    _ax.annotate(f"equilibrium (isotherm), {_el}", (_xl, isotherm(_xl, _D, _Q)), xytext=(6, 0),
                 textcoords="offset points", ha="left", fontsize=8, color=INK)
    # operating line  y = (A/O)(x - x_1)  from (x_1, 0) to (x_F, y_n)
    _ax.plot([_x1, _xF], [0, (_xF - _x1) / _OA], color=INK2, lw=2)
    _ax.annotate(f"operating line y = {1 / _OA:.3g}(x − {_x1:.3g})", (_xF, (_xF - _x1) / _OA), xytext=(-4, -12),
                 textcoords="offset points", ha="right", fontsize=8, color=INK)
    # staircase: (x_1, 0) -> (x_1, y_1) -> (x_2, y_1) -> (x_2, y_2) -> ... -> (x_{n+1} = x_F, y_n)
    _sx, _sy = [_x1, _x1], [0.0, _ys[0]]
    for _i in range(1, _N + 1):
        _sx.append(_xs[_i]); _sy.append(_ys[_i - 1])            # across to the operating line
        if _i < _N:
            _sx.append(_xs[_i]); _sy.append(_ys[_i])            # up to the isotherm: stage i+1
    _ax.plot(_sx, _sy, color=ACCENT1, lw=1.5)
    for _i in range(_N):
        _ax.annotate(str(_i + 1), (_xs[_i], _ys[_i]), xytext=(-8, 3), textcoords="offset points",
                     fontsize=8, color=INK)
    _ax.axhline(_Q, color=INK2, lw=1, ls=":")
    _ax.annotate(f"Q = C/6 = {_Q:.1f}", (0, _Q), xytext=(4, -10), textcoords="offset points", fontsize=8, color=INK2)
    _ax.set_xlim(0, _xF * 1.05)
    _ax.set_ylim(0, min(_Q * 1.08, max(_ys) * 1.25 + 1))
    label_axes(_ax, f"{_el}: D = {_D:.4g}, O/A = {_OA}, n = {_N} stages (stage 1 = raffinate end)",
               "Aqueous x (mmol/L)", "Organic y (mmol/L)")
    _table = [{"n": _k, "x_1 with loading (mmol/L)": float(f"{mccabe_thiele(_xF, _D, _OA, _k, _Q)[0]:.4g}"),
               "x_1 Kremser, dilute (mmol/L)": float(f"{_xF * float(kremser_raffinate_fraction(_D * _OA, _k)):.4g}")}
              for _k in range(1, 9)]
    mo.vstack([
        mo.md("### 4 · McCabe–Thiele with stair steps\n"
              "* **pH moves the equilibrium curve.**\n"
              "* **O/A moves the operating line.**\n\n"
              f"Raffinate **x₁ = {_x1:.4g} mmol/L**, recovery **{100 * (1 - _x1 / _xF):.2f} %**. "
              "The raffinate is found by bisection.\n\n"
              f"**Kremser (dilute, no loading limit) would give x₁ = {_x1_k:.4g} mmol/L.** The loading limit leaves "
              f"{(_x1 / _x1_k if _x1_k > 0 else float('nan')):.2f} times as much {_el} in the raffinate, because the "
              "isotherm bends below the dilute line as the organic fills (Technical Background, A7).\n\n"
              f"**Equilibrium line:** $y = D x/(1 + D x/Q)$ with $D$ = {_D:.4g} and $Q$ = {_Q:.1f} mmol/L.  \n"
              f"**Operating line** (balance around stages 1…i, Technical Background A7): $O\\,y_i = A\\,(x_{{i+1}} - x_1)$, so "
              f"$y = (A/O)(x - x_1)$ = **{1 / _OA:.3g} (x − {_x1:.4g})**. It runs from the raffinate end "
              f"$(x_1, 0)$ to the feed end $(x_F, y_n)$ = ({_xF:.0f}, {(_xF - _x1) / _OA:.2f})."),
        mo.hstack([dd_el4, sl_xF4, sl_OA4], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_pH4, sl_N4, sl_C4], justify="start", gap=1.5, wrap=True),
        mo.hstack([_fig, mo.ui.table(_table, selection=None)], widths=[3, 1]),
    ])
    return


# --------------------------------------------------- Section 5: cascade
@app.cell(hide_code=True)
def _(
    LOADING_MODELS,
    PAGES,
    cascade_steady,
    dd_load,
    dd_pair,
    mo,
    nav,
    sl_S,
    sl_beta,
    sl_W,
    sl_cF,
    sl_fh,
    sl_next,
    sl_nscr,
    sl_pHe,
    sl_pHs,
):
    mo.stop(nav.value != PAGES[2])
    # the selected loading model drives the charts; the other one is computed for comparison
    _sel = LOADING_MODELS[dd_load.value]
    _other = "competitive" if _sel == "dilute" else "dilute"
    _args = (dd_pair.value, sl_next.value, sl_nscr.value, sl_S.value, sl_W.value,
             sl_pHe.value, sl_pHs.value, 1.0, sl_cF.value, sl_fh.value)
    cas = cascade_steady(*_args, loading=_sel, beta_scale=sl_beta.value)
    cas_alt = cascade_steady(*_args, loading=_other, beta_scale=sl_beta.value)
    return cas, cas_alt


@app.cell(hide_code=True)
def _(
    ACCENT1,
    COLORS,
    INK,
    INK2,
    cas,
    cas_alt,
    cascade_operating_lines,
    dd_load,
    dd_mt,
    dd_pair,
    fenske_nmin,
    label_axes,
    mo,
    new_figure,
    np,
    separation_factor,
    sl_S,
    sl_W,
    sl_beta,
    sl_cF,
    sl_fh,
    sl_next,
    sl_nscr,
    sl_pHe,
    sl_pHs,
):
    _l, _h = cas["light"], cas["heavy"]
    _st = np.arange(1, cas["N"] + 1)
    _fig, _axes = new_figure(2, 9.5, 3.6)
    for _ax, _key, _title, _yl in ((_axes[0], "x", "Aqueous profile", "x (mmol/L)"),
                                    (_axes[1], "y", "Organic profile", "y (mmol/L)")):
        _ax.axvspan(cas["n_ext"] + 0.5, cas["N"] + 0.5, color="#ecebe7", zorder=0)
        for _el in (_l, _h):
            _v = cas[_el][_key]
            _ax.plot(_st, _v, "-o", ms=4, lw=2, color=COLORS[_el])
            _ax.annotate(_el, (_st[-1], _v[-1]), xytext=(5, 0), textcoords="offset points", fontsize=9,
                         color=INK, va="center")
        _ax.axvline(cas["n_ext"], color=INK2, lw=1, ls="--")
        _ax.annotate("feed", (cas["n_ext"], 0), xytext=(3, 3), textcoords="offset points", fontsize=8, color=INK2)
        _ax.set_xlim(0.5, cas["N"] + 1.5)
        label_axes(_ax, _title + " (shaded = scrub)", "Stage i (1 = raffinate end; n = feed)", _yl)
    _axes[1].axhline(cas["Q"], color=INK2, lw=1, ls=":")
    _beta = separation_factor(_h, _l)
    # McCabe-Thiele construction for the chosen element
    _op = cascade_operating_lines(cas, dd_mt.value, sl_S.value, sl_W.value, 1.0)
    _mt_fig, (_mx,) = new_figure(1, 9.5, 4.4)
    _xmax = max(_op["x"].max(), _op["cF"]) * 1.08
    _xe = np.linspace(0, _xmax, 50)
    _mx.plot(_xe, _op["D_ext"] * _xe, color=COLORS[dd_mt.value], lw=2)
    _mx.plot(_xe, _op["D_scr"] * _xe, color=COLORS[dd_mt.value], lw=2, ls="--")
    # place the equilibrium labels part-way along each line, inside the plotted y-range
    _ytop = max(_op["y"].max(), _op["yP"]) * 1.25
    _xl_e = min(_xmax * 0.95, 0.85 * _ytop / max(_op["D_ext"], 1e-9))
    _xl_s = min(_xmax * 0.55, 0.85 * _ytop / max(_op["D_scr"], 1e-9))
    _lim = " (dilute limit)" if cas["loading"] == "competitive" else ""
    _mx.annotate(f"equilibrium{_lim}, extraction pH: y = {_op['D_ext']:.3f} x", (_xl_e, _op["D_ext"] * _xl_e),
                 xytext=(-6, 4), textcoords="offset points", ha="right", fontsize=8, color=INK)
    _mx.annotate(f"equilibrium{_lim}, scrub pH: y = {_op['D_scr']:.3f} x", (_xl_s, _op["D_scr"] * _xl_s),
                 xytext=(6, -14), textcoords="offset points", ha="left", fontsize=8, color=INK)
    # each operating line is drawn over the x-range its passing-stream pairs actually use
    _x_ext_hi = max(_op["cF"], float(_op["x"][:_op["n"]].max()))
    _x_scr_hi = max(_op["cF"], float(_op["x"][_op["n"]:].max()))
    _xo1 = np.linspace(_op["x1"], _x_ext_hi, 2)
    _mx.plot(_xo1, _op["ext_slope"] * (_xo1 - _op["x1"]), color=INK, lw=2)
    _xo2 = np.linspace(0, _x_scr_hi, 2)
    _mx.plot(_xo2, _op["scr_slope"] * _xo2 + _op["yP"], color=INK2, lw=2)
    _yc = _op["scr_slope"] * _op["cF"] + _op["yP"]
    _mx.plot([_op["cF"]], [_yc], "o", ms=7, color=INK, mec="white", mew=1.5)
    _mx.annotate("lines cross at x = c_F", (_op["cF"], _yc), xytext=(6, 6), textcoords="offset points",
                 fontsize=8, color=INK)
    _mx.annotate("extraction operating line", (_x_ext_hi, _op["ext_slope"] * (_x_ext_hi - _op["x1"])),
                 xytext=(6, -14), textcoords="offset points", fontsize=8, color=INK)
    _mx.annotate("scrub operating line", (0, _op["yP"]), xytext=(4, 6), textcoords="offset points",
                 fontsize=8, color=INK)
    _mx.axvline(_op["cF"], color=INK2, lw=1, ls=":")
    _mx.annotate("feed line x = c_F", (_op["cF"], 0), xytext=(4, 4), textcoords="offset points", fontsize=8,
                 color=INK2)
    _mx.plot(_op["stair_x"], _op["stair_y"], color=ACCENT1, lw=1.2)
    _every = max(1, _op["N"] // 10)
    for _i in range(_op["N"]):
        if _i % _every == 0 or _i + 1 in (_op["n"], _op["N"]):
            _mx.annotate(str(_i + 1), (_op["x"][_i], _op["y"][_i]), xytext=(-9, 2), textcoords="offset points",
                         fontsize=7, color=INK)
    _mx.set_xlim(0, _xmax)
    _mx.set_ylim(0, max(_op["y"].max(), _op["yP"]) * 1.25)
    label_axes(_mx, f"{dd_mt.value}: stages 1…{_op['n']} extraction, {_op['n'] + 1}…{_op['N']} scrub "
               "(numbers = stage i at equilibrium)", "Aqueous x (mmol/L)", "Organic y (mmol/L)")
    _efac = [{"Section": _sec, f"E {_l} (light)": round(float(sl_S.value * cas[_l]["D"][_i] / cas["L"][_i]), 3),
              f"E {_h} (heavy)": round(float(sl_S.value * cas[_h]["D"][_i] / cas["L"][_i]), 3)}
             for _sec, _i in (("Extraction", 0), ("Scrub", cas["N"] - 1))]
    # validity: refuse dilute purities above Q; warn when loading changes the answer by > 1 point
    _dil, _com = (cas, cas_alt) if cas["loading"] == "dilute" else (cas_alt, cas)
    _diff = max(abs(_dil["raff_purity"] - _com["raff_purity"]), abs(_dil["ext_purity"] - _com["ext_purity"]))
    _hide = cas["loading"] == "dilute" and not cas["loading_ok"]
    _msgs = []
    if _hide:
        _msgs.append(mo.callout(mo.md(
            f"**Dilute model invalid, purities not reported.** The peak organic loading it predicts "
            f"({cas['peak_loading']:.1f} mmol/L) exceeds the capacity Q = C/6 = {cas['Q']:.1f} mmol/L. "
            f"Switch the loading model to *Competitive loading*, which gives {_com['raff_purity']:.1f} % / "
            f"{_com['ext_purity']:.1f} %."), kind="danger"))
    elif cas["loading"] == "dilute" and _diff > 1.0:
        _msgs.append(mo.callout(mo.md(
            f"**Loading matters at this feed concentration.** With competitive loading the purities are "
            f"{_com['raff_purity']:.1f} % / {_com['ext_purity']:.1f} % instead of {_dil['raff_purity']:.1f} % / "
            f"{_dil['ext_purity']:.1f} % (the organic is up to {100 * (1 - _com['theta_min']):.0f} % saturated). "
            "The dilute result is the low-concentration limit (Technical Background, A8)."), kind="warn"))
    elif cas["loading"] == "competitive":
        _msgs.append(mo.callout(mo.md(
            f"Competitive loading: the organic is up to {100 * (1 - cas['theta_min']):.0f} % saturated "
            f"(converged in {cas['iterations']} iterations). The dilute model would give {_dil['raff_purity']:.1f} % / "
            f"{_dil['ext_purity']:.1f} %."), kind="info"))
    else:
        _msgs.append(mo.callout(mo.md(f"Loading check OK: peak {cas['peak_loading']:.1f} mmol/L, far below Q = "
                                      f"{cas['Q']:.1f} mmol/L; both loading models agree within 1 point."), kind="success"))
    if dd_pair.value in ("Nd|Sm", "Sm|Y"):
        _msgs.append(mo.callout(mo.md(
            "**Teaching estimate.** The separation factor for this pair (Sm/Nd = 7 or Y/Sm = 40) is an estimate, not "
            "literature data, so these purities are illustrative. Use the β multiplier to see how sensitive they are."),
            kind="warn"))
    _warn = mo.vstack(_msgs)
    _pr = "—" if _hide else f"{cas['raff_purity']:.2f} %"
    _pe = "—" if _hide else f"{cas['ext_purity']:.2f} %"
    mo.vstack([
        mo.md("### 5 · Extraction / scrub cascade (ideal stages)"),
        mo.hstack([dd_pair, sl_next, sl_nscr], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_S, sl_W, sl_cF], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_pHe, sl_pHs, sl_fh], justify="start", gap=1.5, wrap=True),
        mo.hstack([dd_load, sl_beta], justify="start", gap=1.5, wrap=True),
        mo.hstack([
            mo.stat(_pr, label=f"Raffinate purity ({_l})", bordered=True),
            mo.stat(_pe, label=f"Extract purity ({_h})", bordered=True),
            mo.stat(f"{cas['rec_light']:.2f} %", label=f"{_l} recovery", bordered=True),
            mo.stat(f"{cas['rec_heavy']:.2f} %", label=f"{_h} recovery", bordered=True),
            mo.stat(f"{fenske_nmin(_beta * sl_beta.value):.1f}", label=f"Fenske N_min (β={_beta * sl_beta.value:.3g})",
                    bordered=True),
        ], widths="equal"),
        _warn,
        mo.ui.table(_efac, selection=None, label="Extraction factors E = S·D/L (separation needs heavy > 1 > light)"),
        _fig,
        mo.md("#### McCabe–Thiele diagram of the cascade\n"
              "Operating lines from mass balances around each end of the cascade (Technical Background, A8):  \n"
              f"**Extraction section** (stages 1…n): $S\\,y_i = (W+F)(x_{{i+1}} - x_1)$, so "
              f"$y$ = **{_op['ext_slope']:.3f} (x − {_op['x1']:.3g})**  \n"
              f"**Scrub section** (stages n+1…n+m): $S\\,y_{{i-1}} = W x_i + S\\,y_{{n+m}}$, so "
              f"$y$ = **{_op['scr_slope']:.3f} x + {_op['yP']:.3g}**  \n"
              f"Both lines cross on the **feed line** $x = c_F$ = {_op['cF']:.1f} mmol/L (computed crossing "
              f"{_op['x_cross']:.2f}). Every computed stage satisfies its operating line to within "
              f"{_op['residual']:.1e} mmol/min."),
        dd_mt,
        _mt_fig,
    ])
    return


# ============================================================================
# PAGE 3, PART B: Process dynamics and control (sections 6-9)
# ============================================================================
@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[2])
    mo.md(
        "---\n## Part B · Process dynamics and control\n"
        "Sections 6–12 build the section 5 cascade as a plant of real mixer-settlers. They use the same pair, stages, "
        "S and W (scaled by the feed flow F) and pH values. You can then watch the plant fill, find "
        "its step response, tune a PI controller and reject disturbances. The background is in **Part B** of page 2 (Technical Background)."
    )
    return


# --------------------------------------------------- Section 6: hydraulics and stage efficiency
@app.cell(hide_code=True)
def _(
    PAGES,
    dd_pair,
    make_plant,
    mo,
    nav,
    sl_F,
    sl_S,
    sl_Vm,
    sl_Vs,
    sl_W,
    sl_cF,
    sl_fh,
    sl_next,
    sl_nscr,
    sl_pHe,
    sl_pHs,
    sl_tmt,
):
    mo.stop(nav.value != PAGES[2])
    # S and W from section 5 are per unit feed; scale them by F (L/min).
    plant = make_plant(dd_pair.value, sl_next.value, sl_nscr.value, sl_S.value * sl_F.value,
                       sl_W.value * sl_F.value, sl_pHe.value, sl_pHs.value, sl_F.value,
                       float(sl_Vm.value), float(sl_Vs.value), sl_tmt.value / 60.0,
                       float(sl_cF.value), sl_fh.value)
    return (plant,)


@app.cell(hide_code=True)
def _(
    ACCENT1,
    ACCENT2,
    COLORS,
    INK,
    INK2,
    efficiency_sweep,
    label_axes,
    mo,
    new_figure,
    np,
    plant,
    sl_F,
    sl_Vm,
    sl_Vs,
    sl_tmt,
):
    _N = plant["N"]
    _st = np.arange(1, _N + 1)
    _f1, (_a1,) = new_figure(1, 9.5, 3.0)
    _a1.bar(_st - 0.2, plant["tau_mix"], width=0.38, color=ACCENT1, edgecolor="white", lw=1, label="τ_mix (mixer)")
    _a1.bar(_st + 0.2, plant["tau_set"], width=0.38, color=ACCENT2, edgecolor="white", lw=1, label="τ_set (settler)")
    _a1.axvline(plant["n_ext"] + 0.5, color=INK2, lw=1, ls="--")
    _a1.legend(frameon=False, fontsize=8, loc="upper left")
    label_axes(_a1, "Residence time per stage, τ = V/(S + L_n) (dashed = feed/scrub boundary)", "Stage", "min")
    # stage efficiency: steady purities against the mass-transfer time
    _grid_s = np.unique(np.r_[np.linspace(1, 120, 40), sl_tmt.value])
    _sw = efficiency_sweep(plant, _grid_s / 60.0)
    _ideal = efficiency_sweep(plant, [1e-6])[0]
    _now = efficiency_sweep(plant, [sl_tmt.value / 60.0])[0]
    _f2, (_a2,) = new_figure(1, 9.5, 3.2)
    for _j, _el, _name, _dy in ((0, plant["light"], "raffinate", -12), (1, plant["heavy"], "extract", 6)):
        _a2.plot(_grid_s, _sw[:, _j], color=COLORS[_el], lw=2)
        _a2.axhline(_ideal[_j], color=COLORS[_el], lw=1, ls=":")
        _a2.annotate(f"{_name} ({_el})", (_grid_s[-1], _sw[-1, _j]), xytext=(-4, _dy),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
    _a2.axvline(sl_tmt.value, color=INK2, lw=1, ls="--")
    _a2.annotate(f"τ_mt = {sl_tmt.value} s", (sl_tmt.value, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK2)
    label_axes(_a2, "Steady purity vs mass-transfer time (dotted = ideal stages)", "τ_mt (s)", "Purity (%)")
    mo.vstack([
        mo.md("### 6 · Mixer-settler hydraulics and stage efficiency"),
        mo.hstack([sl_F, sl_Vm, sl_Vs, sl_tmt], justify="start", gap=1.5, wrap=True),
        mo.hstack([
            mo.stat(f"{plant['tau_mix'][0]:.2f} / {plant['tau_set'][0]:.2f} min", label="Extraction τ_mix / τ_set", bordered=True),
            mo.stat(f"{plant['tau_mix'][-1]:.2f} / {plant['tau_set'][-1]:.2f} min", label="Scrub τ_mix / τ_set", bordered=True),
            mo.stat(f"{plant['eta'][0]:.3f} / {plant['eta'][-1]:.3f}", label="η extraction / scrub", bordered=True),
            mo.stat(f"{plant['holdup']:.0f} L", label="Hold-up", bordered=True),
            mo.stat(f"{plant['holdup'] / plant['F'] / 60:.1f} h", label="Hold-up ÷ feed flow", bordered=True),
        ], widths="equal"),
        _f1,
        mo.md(f"With τ_mt = {sl_tmt.value} s the plant reaches **{_now[0]:.2f} % / {_now[1]:.2f} %** "
              f"(raffinate / extract purity). Ideal stages would give **{_ideal[0]:.2f} % / {_ideal[1]:.2f} %**."),
        _f2,
    ])
    return


# --------------------------------------------------- Section 7: start-up
@app.cell(hide_code=True)
def _(plant, simulate_startup):
    startup = simulate_startup(plant)
    return (startup,)


@app.cell(hide_code=True)
def _(COLORS, INK, INK2, label_axes, mo, new_figure, np, plant, startup):
    _th = startup["t"] / 60
    _f1, (_a1,) = new_figure(1, 9.5, 3.2)
    for _v, _ss, _el, _name, _dy in ((startup["pr"], startup["pr_ss"], plant["light"], "raffinate", -14),
                                     (startup["pe"], startup["pe_ss"], plant["heavy"], "extract", 8)):
        _a1.plot(_th, _v, color=COLORS[_el], lw=2)
        _a1.axhspan(_ss - 1, _ss + 1, color=COLORS[_el], alpha=0.12, lw=0)
        _ok = np.isfinite(_v)
        _a1.annotate(f"{_name} ({_el})", (_th[-1], _v[_ok][-1] if _ok.any() else _ss), xytext=(-4, _dy),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
    if np.isfinite(startup["t_settle"]):
        _a1.axvline(startup["t_settle"] / 60, color=INK2, lw=1, ls="--")
        _a1.annotate(f"settled {startup['t_settle'] / 60:.1f} h", (startup["t_settle"] / 60, 1.0),
                     xycoords=("data", "axes fraction"), xytext=(4, -12),
                     textcoords="offset points", fontsize=8, color=INK2)
    _vals = np.concatenate([startup["pr"][np.isfinite(startup["pr"])], startup["pe"][np.isfinite(startup["pe"])]])
    _a1.set_ylim(max(0.0, (_vals.min() if _vals.size else 0.0) - 5), 100)
    label_axes(_a1, "Start-up purities (hidden below 5 % of steady flow; bands = ±1 point)", "Time (h)", "Purity (%)")
    # profile snapshots: one hue per element, light -> dark as time advances
    _st = np.arange(1, plant["N"] + 1)
    _f2, _axs = new_figure(2, 9.5, 3.3)
    _times = sorted(startup["snaps"])
    for _ax, _el, _e, _off, _what in ((_axs[0], plant["light"], 0, 2, "aqueous x"),
                                      (_axs[1], plant["heavy"], 1, 3, "organic y")):
        for _i, _h in enumerate(_times):
            _ax.plot(_st, startup["snaps"][_h][_e, _off::4], color=COLORS[_el], lw=2,
                     alpha=0.25 + 0.6 * _i / max(1, len(_times) - 1), label=f"{_h} h")
        _ax.plot(_st, startup["u_ss"][_e, _off::4], color=INK, lw=1.5, ls="--", label="steady")
        _ax.axvline(plant["n_ext"], color=INK2, lw=1, ls=":")
        _ax.legend(frameon=False, fontsize=7, loc="best")
        label_axes(_ax, f"{_el} settler {_what} profile filling up", "Stage (dotted = feed)", "mmol/L")
    mo.vstack([
        mo.md("### 7 · Start-up dynamics\nThe plant starts full of metal-free liquor, and the feed is switched on at t = 0."),
        mo.hstack([
            mo.stat(f"{startup['pr_ss']:.2f} %", label=f"Steady raffinate purity ({plant['light']})", bordered=True),
            mo.stat(f"{startup['pe_ss']:.2f} %", label=f"Steady extract purity ({plant['heavy']})", bordered=True),
            mo.stat(f"{startup['t_settle'] / 60:.1f} h" if np.isfinite(startup["t_settle"]) else "> horizon",
                    label="Settling time (±1 point)", bordered=True),
            mo.stat(f"{startup['t_settle'] / 60 / (plant['holdup'] / plant['F'] / 60):.2f}"
                    if np.isfinite(startup["t_settle"]) else "n/a",
                    label="Settling time ÷ (hold-up ÷ F)", bordered=True),
        ], widths="equal"),
        _f1,
        _f2,
    ])
    return


# --------------------------------------------------- Section 8: step test, model and tuning rules
@app.cell(hide_code=True)
def _(fopdt_smith, plant, simc_tuning, sl_delay, sl_step, step_test):
    if sl_step.value == 0:
        stp, fit, simc, stp_opp = None, None, None, None
    else:
        stp = step_test(plant, sl_step.value / 100.0)
        stp_opp = step_test(plant, -sl_step.value / 100.0)   # same size, opposite direction
        fit = fopdt_smith(stp["t"], stp["y"], stp["y0"], stp["y_inf"])
        simc = simc_tuning(fit["tau"], fit["theta"] + float(sl_delay.value))
    return fit, simc, stp, stp_opp


@app.cell(hide_code=True)
def _(
    ACCENT1,
    INK,
    INK2,
    fit,
    fopdt_response,
    label_axes,
    mo,
    new_figure,
    np,
    plant,
    process_gain,
    simc,
    sl_delay,
    sl_step,
    stability_margins,
    stp,
    stp_opp,
    tuning_rules,
):
    _head = mo.md("### 8 · Step test, process model and tuning rules\n"
                  "**FOPDT (first-order plus dead time)** is a simple process model with three numbers: the gain K (how much the output changes), the dead time θ (how long before anything happens) and the time constant τ (how fast it then responds). Here it is fitted to a step test and used to tune the controller.")
    _ctrl = mo.hstack([sl_step, sl_delay], justify="start", gap=1.5, wrap=True)
    if stp is None:
        _out = mo.vstack([_head, _ctrl, mo.callout(mo.md("Choose a non-zero step size."), kind="warn")])
    else:
        _K = (stp["y_inf"] - stp["y0"]) / stp["dS"]
        _K_opp = (stp_opp["y_inf"] - stp_opp["y0"]) / stp_opp["dS"]
        _th = stp["t"] / 60
        _f, (_a,) = new_figure(1, 9.5, 3.4)
        _a.plot(_th, stp["y"], color=ACCENT1, lw=2)
        _a.plot(_th, fopdt_response(stp["t"], stp["y0"], _K, stp["dS"], fit["tau"], fit["theta"]),
                color=INK2, lw=1.5, ls="--")
        for _lvl, _tx in ((0.283, fit["t28"]), (0.632, fit["t63"])):
            if np.isfinite(_tx):
                _yy = stp["y0"] + _lvl * (stp["y_inf"] - stp["y0"])
                _a.plot([_tx / 60], [_yy], "o", ms=7, color=ACCENT1, mec="white", mew=1.5)
                _a.annotate(f"{_lvl * 100:.1f} % at {_tx / 60:.2f} h", (_tx / 60, _yy), xytext=(6, 4),
                            textcoords="offset points", fontsize=8, color=INK)
        _a.axhline(stp["y_inf"], color=INK2, lw=1, ls=":")
        _a.annotate("simulated plant", (_th[-1], stp["y"][-1]), xytext=(-4, 6 if _K > 0 else -12),
                    textcoords="offset points", ha="right", fontsize=8, color=INK)
        label_axes(_a, f"Open-loop response to a {sl_step.value:+d} % step in S (dashed = fitted FOPDT model)",
                   "Time after step (h)", "Heavy share in raffinate (%)")
        _theta_tot = fit["theta"] + float(sl_delay.value)
        _rows = []
        for _name, (_lg, _ti) in tuning_rules(fit["tau"], _theta_tot).items():
            _m = stability_margins(_lg, _ti, fit["tau"], _theta_tot)
            _rows.append({"Rule": _name, "LG = Kc·|Kp|": round(_lg, 2), "Ti (min)": round(_ti, 1),
                          "Gain margin": round(_m["GM"], 2), "Phase margin (°)": round(_m["PM"], 1)})
        _out = mo.vstack([
            _head,
            _ctrl,
            mo.hstack([
                mo.stat(f"{_K:.2f} / {_K_opp:.2f}", label=f"Kp from {sl_step.value:+d} % / {-sl_step.value:+d} % step",
                        bordered=True),
                mo.stat(f"{process_gain(plant):.2f}", label="Kp from ±5 % steady states (used by the PI)", bordered=True),
                mo.stat(f"{fit['tau'] / 60:.2f} h", label="Time constant τ", bordered=True),
                mo.stat(f"{fit['theta']:.1f} min", label="Apparent dead time θ", bordered=True),
                mo.stat(f"{_theta_tot:.1f} min", label="θ + analyzer delay", bordered=True),
            ], widths="equal"),
            _f,
            mo.callout(mo.md(
                f"**SIMC suggestion** (τ_c = θ + analyzer delay = {_theta_tot:.1f} min): "
                f"loop gain **LG ≈ {simc['LG']:.1f}**, **Ti ≈ {simc['Ti']:.0f} min**. "
                "The table compares the classic PI rules on the fitted model. Margins are computed on the FOPDT "
                "model, which is conservative for this plant (see page 2, B11). "
                f"The gain depends on the step direction ({_K:.2f} vs {_K_opp:.2f}, a "
                f"{100 * abs(_K - _K_opp) / abs(0.5 * (_K + _K_opp)):.0f} % difference), so every tuning rule here "
                "carries that much gain uncertainty before any other model error."), kind="info"),
            mo.ui.table(_rows, selection=None, label="PI tuning rules for the fitted FOPDT model"),
        ])
    _out
    return


# --------------------------------------------------- Section 9: frequency response and margins
@app.cell(hide_code=True)
def _(
    ACCENT1,
    ACCENT2,
    INK,
    INK2,
    dd_mode,
    fit,
    label_axes,
    loop_frequency_response,
    mo,
    new_figure,
    np,
    sl_LG,
    sl_Ti,
    sl_delay,
    stability_margins,
    ultimate_point,
):
    _head = mo.md(
        "### 9 · Frequency response and stability margins\n"
        "A **Bode plot** shows how the control loop (controller × process) responds to sine waves of different "
        "frequencies: the **magnitude** (how much a wave is amplified) and the **phase** (how far it lags). The loop is "
        "stable if the magnitude is below 1 where the phase reaches −180°; the **gain and phase margins** say how far it is "
        "from that limit. The process here is the **FOPDT** model fitted in section 8 (gain K, dead time θ, time "
        "constant τ).\n\n"
        "**What the sliders do**\n\n"
        "| Slider | Moves |\n"
        "|---|---|\n"
        "| **Loop gain LG ↑** | Magnitude curve shifts **up** (phase unchanged) |\n"
        "| **Integral time Ti ↓** (more integral action) | Adds lag at low/mid frequency, so the **phase drops** |\n"
        "| **Analyzer delay ↑** | **Phase plunges sooner** (magnitude unchanged) |\n"
    )
    _ctrl = mo.hstack([dd_mode, sl_LG, sl_Ti, sl_delay], justify="start", gap=1.5, wrap=True)
    if fit is None:
        _out = mo.vstack([_head, _ctrl, mo.callout(mo.md("Set a non-zero step in section 8 to fit the model."),
                                                   kind="warn")])
    else:
        _tau, _theta = fit["tau"], fit["theta"] + float(sl_delay.value)
        _integral = dd_mode.value != "P only"
        _m = stability_margins(sl_LG.value, float(sl_Ti.value), _tau, _theta, _integral)
        _wu, _LGu, _Pu = ultimate_point(_tau, _theta)
        _w = np.logspace(-5, 0.5, 600)
        _mag, _ph = loop_frequency_response(_w, sl_LG.value, float(sl_Ti.value), _tau, _theta, _integral)
        _f, (_a1, _a2) = new_figure(2, 10.0, 3.5)
        _a1.loglog(_w, _mag, color=ACCENT1, lw=2)
        _a1.axhline(1.0, color=INK2, lw=1, ls=":")
        _a2.semilogx(_w, _ph, color=ACCENT2, lw=2)
        _a2.axhline(-180.0, color=INK2, lw=1, ls=":")
        _a2.set_ylim(max(-400, float(_ph.min())), 0)
        if np.isfinite(_m["wc"]):
            for _ax in (_a1, _a2):
                _ax.axvline(_m["wc"], color=INK2, lw=1, ls="--")
            _a2.annotate(f"PM = {_m['PM']:.0f}°", (_m["wc"], -180 + _m["PM"]), xytext=(6, 0),
                         textcoords="offset points", fontsize=8, color=INK)
            _a2.plot([_m["wc"], _m["wc"]], [-180, -180 + _m["PM"]], color=INK, lw=2.5)
        if np.isfinite(_m["w180"]):
            _g180 = 1.0 / _m["GM"]
            _a1.plot([_m["w180"], _m["w180"]], [_g180, 1.0], color=INK, lw=2.5)
            _a1.annotate(f"GM = {_m['GM']:.2f}", (_m["w180"], np.sqrt(_g180)), xytext=(6, 0),
                         textcoords="offset points", fontsize=8, color=INK)
            _a2.axvline(_m["w180"], color=INK2, lw=1, ls="-.")
        label_axes(_a1, "Loop magnitude |L(jω)| (dotted = 1)", "ω (rad/min)", "|L|")
        label_axes(_a2, "Loop phase ∠L(jω) (dotted = −180°)", "ω (rad/min)", "degrees")
        _ok = _m["GM"] > 1 and _m["PM"] > 0
        _out = mo.vstack([
            _head,
            mo.md("Bode plot of the open loop $L(s) = LG\\,(1 + 1/(T_i s))\\,e^{-\\theta s}/(\\tau s + 1)$, using the "
                  "FOPDT model fitted in section 8 plus the analyzer delay."),
            _ctrl,
            mo.hstack([
                mo.stat(f"{_m['GM']:.2f}" if np.isfinite(_m["GM"]) else "∞", label="Gain margin", bordered=True),
                mo.stat(f"{_m['PM']:.1f}°" if np.isfinite(_m["PM"]) else "∞", label="Phase margin", bordered=True),
                mo.stat(f"{_m['wc']:.4f}" if np.isfinite(_m["wc"]) else "n/a", label="Crossover ω_c (rad/min)", bordered=True),
                mo.stat(f"{_LGu:.1f} / {_Pu:.0f} min", label="Ultimate LG_u / period P_u", bordered=True),
                mo.stat(f"{sl_LG.value / _LGu:.2f}", label="LG ÷ LG_u", bordered=True),
            ], widths="equal"),
            mo.callout(mo.md("Model loop is **stable**." if _ok else "Model loop is **unstable**: GM < 1 or PM < 0."),
                       kind="success" if _ok else "danger"),
            _f,
        ])
    _out
    return


# --------------------------------------------------- Section 10: disturbances and control
@app.cell(hide_code=True)
def _(FLOW_MODES, PH_MODES, dd_dist, dd_flow, dd_ph, plant, simulate_disturbance, sl_phLG):
    # AIC-101 in manual; the inner loops (FIC-101, pHIC-201) still act as selected
    open_loop = simulate_disturbance(plant, dd_dist.value, closed_loop=False,
                                     flow_mode=FLOW_MODES[dd_flow.value], ph_mode=PH_MODES[dd_ph.value],
                                     ph_LG=sl_phLG.value)
    return (open_loop,)


@app.cell(hide_code=True)
def _(
    FLOW_MODES,
    PH_MODES,
    dd_dist,
    dd_flow,
    dd_mode,
    dd_ph,
    plant,
    simulate_disturbance,
    sl_LG,
    sl_Ti,
    sl_delay,
    sl_limit,
    sl_noise,
    sl_phLG,
):
    closed_loop = simulate_disturbance(plant, dd_dist.value, closed_loop=True, LG=sl_LG.value,
                                       Ti=float(sl_Ti.value), delay=float(sl_delay.value),
                                       limit=sl_limit.value / 100.0, mode=dd_mode.value,
                                       flow_mode=FLOW_MODES[dd_flow.value], ph_mode=PH_MODES[dd_ph.value],
                                       ph_LG=sl_phLG.value, noise_sd=sl_noise.value)
    return (closed_loop,)


@app.cell(hide_code=True)
def _(
    ACCENT1,
    INK,
    INK2,
    closed_loop,
    dd_dist,
    dd_flow,
    dd_mode,
    dd_ph,
    label_axes,
    mo,
    new_figure,
    open_loop,
    plant,
    sl_LG,
    sl_Ti,
    sl_delay,
    sl_limit,
    sl_phLG,
):
    _tt = open_loop["t"] / 60
    _f, (_a1, _a2, _a3) = new_figure(3, 10.5, 3.3)
    _lab = "P" if dd_mode.value == "P only" else ("PI+FF" if dd_mode.value.startswith("PI +") else "PI")
    for _ax, _key, _title, _yl in ((_a1, "cv", "CV: heavy share in raffinate", "%"),
                                   (_a2, "ext", "Extract purity (not controlled)", "%"),
                                   (_a3, "S", "MV: solvent flow S", "L/min")):
        _ax.plot(_tt, open_loop[_key], color=INK2, lw=2)
        _ax.plot(_tt, closed_loop[_key], color=ACCENT1, lw=2)
        _ol_up = open_loop[_key][-1] >= closed_loop[_key][-1]   # put the higher curve's label above
        _ax.annotate("open loop", (_tt[-1], open_loop[_key][-1]), xytext=(-4, 6 if _ol_up else -12),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
        _ax.annotate(_lab, (_tt[-1], closed_loop[_key][-1]), xytext=(-4, -12 if _ol_up else 6),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
        label_axes(_ax, _title, "Time after step (h)", _yl)
    _a1.axhline(open_loop["sp"], color=INK2, lw=1, ls=":")
    _lim = sl_limit.value / 100.0
    _a3.axhspan((1 - _lim) * plant["S"], (1 + _lim) * plant["S"], color="#ecebe7", zorder=0)
    _p_offset = (open_loop["final"] - open_loop["sp"]) / (1.0 + sl_LG.value)
    _msgs = []
    if closed_loop["supply"] != 1.0 and closed_loop["flow_mode"] == "ideal":
        _msgs.append("The supply-pressure upset acts on the solvent valve, so it has no effect with an ideal flow loop. "
                     "Choose *Cascade* or *Single loop*.")
    if closed_loop["acid_factor"] != 1.0 and closed_loop["ph_mode"] == "ideal" and "acidity" in dd_dist.value:
        _msgs.append("Feed-acidity upsets act through the extraction pH, which is fixed in *Ideal pH* mode. Choose "
                     "*Split-range PI* or *Manual*.")
    if open_loop.get("ph_out_of_range") or closed_loop.get("ph_out_of_range"):
        _msgs.append(f"The extraction pH left the model's valid range (±1 of setpoint; peak deviation "
                     f"{max(open_loop['ph_peak'], closed_loop['ph_peak']):.2f}). Beyond it, $D$ is clamped and real "
                     "plants would see hydroxide precipitation and loss of extraction.")
    _notes = (mo.callout(mo.md("  \n".join(_msgs)), kind="warn") if _msgs else
              mo.md("Inner loops: see section 12 for cascade and split-range control in detail."))
    mo.vstack([
        mo.md("### 10 · Disturbance rejection: P, PI and feedforward\n"
              "**What the controls do**\n\n"
              "| Control | Effect |\n"
              "|---|---|\n"
              "| **Disturbance** | Chooses the upset that hits the plant at t = 0 |\n"
              "| **Controller mode** | **P only** leaves an offset; **PI** removes it; **+ feedforward** moves the solvent flow as soon as the feed flow changes |\n"
              "| **Loop gain LG ↑** | Faster, smaller peak, but more overshoot and oscillation |\n"
              "| **Integral time Ti ↓** | Removes the offset sooner, but more oscillation |\n"
              "| **Analyzer delay ↑** | The controller reacts later: bigger peak, less stable |\n"
              "| **Solvent-flow limit ↓** | The valve hits its limit sooner; the loop may not recover |\n"
              "| **Solvent-flow structure / pH control** | Adds the inner loops of section 12 (cascade flow loop, split-range pH) |\n"
              "| **pHIC-201 loop gain ↑** | Faster correction of the extraction pH |\n"
              "| **Analyzer noise ↑** | Noisier measurement: the solvent valve moves much more |\n\n"
              "The grey band on the S chart is the allowed range of the solvent flow."
              + (f" Linear theory predicts a P-only offset of Δy/(1 + LG) ≈ {_p_offset:+.2f} points."
                 if dd_mode.value == "P only" else "")),
        mo.hstack([dd_dist, dd_mode, sl_LG], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_Ti, sl_delay, sl_limit], justify="start", gap=1.5, wrap=True),
        mo.hstack([dd_flow, dd_ph, sl_phLG], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_noise], justify="start", gap=1.5, wrap=True),
        _notes,
        mo.hstack([
            mo.stat(f"{open_loop['sp']:.1f} → {open_loop['final']:.1f} %", label="CV open loop (start → end)", bordered=True),
            mo.stat(f"{open_loop['peak']:.2f} / {closed_loop['peak']:.2f}", label=f"Peak deviation, open / {_lab} (points)", bordered=True),
            mo.stat(f"{open_loop['iae']:.1f} / {closed_loop['iae']:.1f}", label=f"IAE, open / {_lab} (point·h)", bordered=True),
            mo.stat(f"{closed_loop['final'] - closed_loop['sp']:+.2f}", label=f"{_lab} offset at end (points)", bordered=True),
        ], widths="equal"),
        mo.hstack([
            mo.stat(f"{open_loop['Kp']:.2f}", label="Kp (points per L/min)", bordered=True),
            mo.stat(f"{closed_loop['Kc']:.3f}", label="Kc = LG/|Kp| (L/min per point)", bordered=True),
            mo.stat(f"{100 * closed_loop['sat_frac']:.0f} %", label="Time with S on a limit", bordered=True),
            mo.stat(f"{open_loop['ext'][0]:.1f} → {closed_loop['ext'][-1]:.1f} %", label=f"Extract purity under {_lab}", bordered=True),
        ], widths="equal"),
        _f,
    ])
    return


# --------------------------------------------------- Section 10b: robustness check
@app.cell(hide_code=True)
def _(PAGES, btn_rob, dd_dist, mo, nav, open_loop, plant, robustness_check, simc, sl_delay, sl_noise):
    mo.stop(nav.value != PAGES[2])
    _head = mo.md(
        "#### Robustness check: does the tuning survive model error and noise?\n"
        "This is the response to the AI critique (page 6). It applies the **SIMC** tuning from section 8 to plants whose "
        "analyzer dead time is **0.5, 1 and 1.5 times** the value assumed when tuning, with analyzer noise σ from the "
        "slider above (0.2 points is used if it is set to zero), for the disturbance selected in section 10. A case "
        "*settles* when the CV swings by less than 1 point over the last 6 h. **MV travel** is the total movement of the "
        "solvent-flow setpoint, a measure of pump and valve wear.")
    if simc is None:
        _out = mo.vstack([_head, mo.callout(mo.md("Set a non-zero step in section 8 first."), kind="warn")])
    elif not btn_rob.value:
        _out = mo.vstack([_head, btn_rob, mo.md("*Press the button to run the three simulations (a few seconds).*")])
    else:
        _nsd = sl_noise.value if sl_noise.value > 0 else 0.2
        _rows = robustness_check(plant, dd_dist.value, simc["LG"], simc["Ti"], float(sl_delay.value) or 10.0,
                                 noise_sd=_nsd)
        _tab = [{"Dead time vs assumed": f"×{r['factor']:g}", "Analyzer delay (min)": round(r["delay"], 1),
                 "Peak deviation (points)": round(r["peak"], 2), "IAE (point·h)": round(r["iae"], 2),
                 "MV travel (L/min)": round(r["mv_travel"], 2), "Late swing (points)": round(r["late_swing"], 3),
                 "Settles": "yes" if r["settles"] else "NO"} for r in _rows]
        _ok = all(r["settles"] for r in _rows)
        _out = mo.vstack([
            _head, btn_rob,
            mo.callout(mo.md(
                f"SIMC tuning (LG {simc['LG']:.1f}, Ti {simc['Ti']:.0f} min) with noise σ = {_nsd:.2f} points: "
                + ("**settles in all three cases**" if _ok else "**fails to settle in at least one case**")
                + f". Open-loop peak for comparison: {open_loop['peak']:.2f} points. Noise mainly shows up as extra MV "
                "travel, which is why real composition loops filter the analyzer signal."),
                kind="success" if _ok else "danger"),
            mo.ui.table(_tab, selection=None),
        ])
    _out
    return


# --------------------------------------------------- Section 11: interactive P&ID
@app.cell(hide_code=True)
def _(mo):
    PID_SCENARIOS = ["Steady state", "Start-up (feed switched on at t = 0)",
                     "Disturbance, open loop (section 10)", "Disturbance, closed loop (section 10)"]
    dd_pid = mo.ui.dropdown(PID_SCENARIOS, value=PID_SCENARIOS[1], label="Scenario")
    sw_play = mo.ui.switch(value=False, label="Play")
    refresher = mo.ui.refresh(options=["0.5s", "1s", "2s"], default_interval="1s", label="Speed")
    get_frame, set_frame = mo.state(0)
    return PID_SCENARIOS, dd_pid, get_frame, refresher, set_frame, sw_play


@app.cell(hide_code=True)
def _(
    FLOW_MODES,
    PH_MODES,
    PID_SCENARIOS,
    closed_loop,
    dd_flow,
    dd_mode,
    dd_ph,
    dd_pid,
    inner_init,
    np,
    open_loop,
    plant,
    set_frame,
    sl_delay,
    startup,
):
    # Collect the frames, times, flows and controller readings for the chosen scenario.
    def _heavy_share(u, L1):
        r = L1 * u[:, 2]
        return float(100 * r[1] / r.sum()) if r.sum() > 1e-9 else None

    _L1 = plant["W"] + plant["F"]
    _sp = _heavy_share(startup["u_ss"], _L1)
    _sc = dd_pid.value
    if _sc == PID_SCENARIOS[0]:
        _frames, _t = startup["u_ss"][None], np.array([0.0])
        _flows = [dict(S=plant["S"], W=plant["W"], F=plant["F"])]
        _mode = {"P only": "AUTO-P", "PI": "AUTO"}.get(dd_mode.value, "AUTO+FF")
        _ctrl = [dict(mode=_mode, pv=_sp, meas=_sp, sp=_sp, delay=sl_delay.value)]
    elif _sc == PID_SCENARIOS[1]:
        _frames, _t = startup["frames"], startup["t"][startup["frame_k"]] / 60.0
        _flows = [dict(S=plant["S"], W=plant["W"], F=plant["F"])] * len(_frames)
        _ctrl = [dict(mode="MAN", pv=_heavy_share(_u, _L1), meas=_heavy_share(_u, _L1), sp=_sp,
                      delay=sl_delay.value) for _u in _frames]
        _ctrl = [dict(_c, pv=None) if _c["pv"] is None else _c for _c in _ctrl]
    else:
        _run = open_loop if _sc == PID_SCENARIOS[2] else closed_loop
        _frames, _k = _run["frames"], _run["frame_k"]
        _t = _run["t"][_k] / 60.0
        if not _run["closed_loop"]:
            _mode = "MAN"
        else:
            _mode = {"P only": "AUTO-P", "PI": "AUTO"}.get(_run["mode"], "AUTO+FF")
        _flows = [dict(S=float(_run["S"][k]), W=_run["W_run"] if k > 0 else plant["W"],
                       F=_run["F_run"] if k > 0 else plant["F"]) for k in _k]
        _ctrl = [dict(mode=_mode, pv=float(_run["cv"][k]), meas=float(_run["cv"][max(0, k - _run["nd"])]),
                      sp=_run["sp"], delay=sl_delay.value) for k in _k]
    # inner-loop readings (cascade flow loop and split-range pH loop) for every frame
    if _sc in PID_SCENARIOS[:2]:
        _in = inner_init(plant)
        _inner = dict(flow_mode=FLOW_MODES[dd_flow.value], ph_mode=PH_MODES[dd_ph.value], S_sp=plant["S"],
                      valve=50.0, ph=plant["pH_ext"], u_ph=_in["u"], acid=_in["acid"], alk=_in["alk"], supply=1.0)
        _ctrl = [dict(_c, **_inner) for _c in _ctrl]
    else:
        _ctrl = [dict(_c, flow_mode=_run["flow_mode"], ph_mode=_run["ph_mode"], S_sp=float(_run["S_sp"][k]),
                      valve=float(_run["valve"][k]), ph=float(_run["pH"][k]), u_ph=float(_run["u_ph"][k]),
                      acid=float(_run["acid"][k]), alk=float(_run["alk"][k]),
                      supply=_run["supply"] if k > 0 else 1.0) for _c, k in zip(_ctrl, _k)]
    pid_data = dict(frames=_frames, t=_t, flows=_flows, ctrl=_ctrl, scenario=_sc,
                    scale_aq=float(np.ceil(_frames[:, :, 2::4].max() / 10) * 10 or 10),
                    scale_org=float(np.ceil(_frames[:, :, 3::4].max() / 10) * 10 or 10))
    set_frame(0)
    return (pid_data,)


@app.cell(hide_code=True)
def _(pid_data, refresher, set_frame, sw_play):
    # Advance one frame on every timer tick while Play is on.
    refresher.value
    if sw_play.value and len(pid_data["frames"]) > 1:
        set_frame(lambda i: (i + 1) % len(pid_data["frames"]))
    return


@app.cell(hide_code=True)
def _(get_frame, mo, pid_data, set_frame):
    _n = len(pid_data["frames"])
    sl_frame = mo.ui.slider(0, max(_n - 1, 1), 1, value=min(get_frame(), _n - 1), on_change=set_frame,
                            label="Time", show_value=False, debounce=True, disabled=_n == 1)
    return (sl_frame,)


@app.cell(hide_code=True)
def _(
    COLORS,
    dd_pid,
    get_frame,
    mo,
    pid_data,
    pid_svg,
    plant,
    refresher,
    sl_frame,
    stage_trend,
    sw_play,
):
    _i = min(get_frame(), len(pid_data["frames"]) - 1)
    _u = pid_data["frames"][_i]
    _prev = pid_data["frames"][_i - 1] if _i > 0 else None
    _dt_h = float(pid_data["t"][_i] - pid_data["t"][_i - 1]) if _i > 0 else 0.0
    _fl, _ct = pid_data["flows"][_i], pid_data["ctrl"][_i]
    _r = (_fl["W"] + _fl["F"]) * _u[:, 2]
    _e = _fl["S"] * _u[:, -1]
    _pr = f"{100 * _r[0] / _r.sum():.1f} %" if _r.sum() > 1e-6 else "–"
    _pe = f"{100 * _e[1] / _e.sum():.1f} %" if _e.sum() > 1e-6 else "–"
    _label = (f"{pid_data['scenario'].split(' (')[0]} · t = {pid_data['t'][_i]:.1f} h · "
              f"raffinate {plant['light']} purity {_pr} · extract {plant['heavy']} purity {_pe}")
    _svg = pid_svg(plant, _u, COLORS, pid_data["scale_aq"], pid_data["scale_org"], _fl, _ct,
                   _label, stage_trend(_u, _prev, _dt_h))
    mo.vstack([
        mo.md("### 11 · Interactive P&ID\n"
              f"The cascade from section 5 (n + m = {plant['n_ext']} + {plant['n_scr']} = {plant['N']} stages) "
              "drawn as a piping and instrumentation diagram. Bars show the settler concentrations of each element "
              "in the organic (top) and aqueous (bottom) layer of every stage. **Hover over a stage** for exact "
              "values. Choose a scenario, then drag the time slider or press **Play**. The disturbance, controller mode, tuning, "
              "solvent-flow structure (cascade or single loop) and extraction pH control (split range, manual or ideal) "
              "come from section 10. Symbols are explained on page 2, B14, and the two inner loops in B13."),
        mo.hstack([dd_pid, sw_play, refresher], justify="start", gap=1.5, wrap=True),
        mo.hstack([sl_frame, mo.md(f"t = **{pid_data['t'][_i]:.1f} h** (frame {_i + 1} of {len(pid_data['frames'])})")],
                  justify="start", gap=1.5),
        mo.Html(_svg),
    ])
    return


# --------------------------------------------------- Section 12: cascade and split-range control
@app.cell(hide_code=True)
def _(DISTURBANCES, mo):
    _names = list(DISTURBANCES)
    dd_casc = mo.ui.dropdown(_names, value=[n for n in _names if n.startswith("Solvent supply")][0],
                             label="Disturbance (cascade study)")
    dd_split = mo.ui.dropdown(_names, value=[n for n in _names if "crosses the split" in n][0],
                              label="Disturbance (split-range study)")
    return dd_casc, dd_split


@app.cell(hide_code=True)
def _(
    PAGES,
    dd_casc,
    flow_loop_trace,
    mo,
    nav,
    plant,
    simulate_disturbance,
    sl_LG,
    sl_Ti,
    sl_delay,
    sl_limit,
):
    mo.stop(nav.value != PAGES[2])
    # 24 h with 5-min plant steps (inner loops are sub-stepped at 3 s)
    casc_runs = {fm: simulate_disturbance(plant, dd_casc.value, True, LG=sl_LG.value, Ti=float(sl_Ti.value),
                                          delay=float(sl_delay.value), limit=sl_limit.value / 100.0,
                                          flow_mode=fm, ph_mode="ideal", t_end=24 * 60.0, nsteps=288,
                                          frame_every=10 ** 6)
                 for fm in ("cascade", "single")}
    casc_fast = {fm: flow_loop_trace(plant, fm, supply=0.85, t_end=5.0) for fm in ("cascade", "single")}
    return casc_fast, casc_runs


@app.cell(hide_code=True)
def _(
    ACCENT1,
    INK,
    INK2,
    LAMBDA_FLOW,
    TAU_VALVE,
    casc_fast,
    casc_runs,
    dd_casc,
    label_axes,
    mo,
    new_figure,
    plant,
):
    _cols = {"cascade": ACCENT1, "single": INK2}
    _names = {"cascade": "cascade", "single": "single loop"}
    # fast view: the inner loop after a supply-pressure drop (master output frozen)
    _f1, (_a1, _a2) = new_figure(2, 10.0, 3.1)
    for _fm, (_t, _S, _v) in casc_fast.items():
        _a1.plot(_t, _S, color=_cols[_fm], lw=2)
        _a2.plot(_t, _v, color=_cols[_fm], lw=2)
        _a1.annotate(_names[_fm], (_t[-1], _S[-1]), xytext=(-4, 6 if _fm == "cascade" else -12),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
        _a2.annotate(_names[_fm], (_t[-1], _v[-1]), xytext=(-4, 6 if _fm == "cascade" else -12),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
    _a1.axhline(plant["S"], color=INK2, lw=1, ls=":")
    label_axes(_a1, "Solvent flow after supply −15 % at t = 0 (dotted = setpoint)", "Time (min)", "L/min")
    label_axes(_a2, "Solvent valve opening", "Time (min)", "%")
    # slow view: the composition loop over 24 h
    _f2, (_b1, _b2) = new_figure(2, 10.0, 3.2)
    for _fm, _r in casc_runs.items():
        _th = _r["t"] / 60
        _b1.plot(_th, _r["cv"], color=_cols[_fm], lw=2)
        _b2.plot(_th, _r["S"], color=_cols[_fm], lw=2)
        _b2.plot(_th, _r["S_sp"], color=_cols[_fm], lw=1.2, ls="--")
        _b1.annotate(_names[_fm], (_th[-1], _r["cv"][-1]), xytext=(-4, 6 if _fm == "single" else -12),
                     textcoords="offset points", ha="right", fontsize=8, color=INK)
    _b1.axhline(casc_runs["cascade"]["sp"], color=INK2, lw=1, ls=":")
    label_axes(_b1, "CV: heavy share in raffinate", "Time (h)", "%")
    label_axes(_b2, "Solvent flow: actual (solid) and AIC-101 output (dashed)", "Time (h)", "L/min")
    _rc, _rs = casc_runs["cascade"], casc_runs["single"]
    _out = mo.vstack([
        mo.md("### 12 · Cascade and split-range control\n"
              "Both strategies are inner loops underneath the composition controller AIC-101 (Technical Background, B13). "
              "The composition loop uses the tuning from section 10."),
        mo.md("#### 12a · Cascade control of the solvent flow\n"
              "**Cascade:** AIC-101 (master) sets the setpoint of FIC-101 (slave), which moves the solvent valve. "
              "**Single loop:** AIC-101 moves the valve directly through its nominal characteristic. "
              f"FIC-101 is a PI tuned by IMC for a valve lag of {TAU_VALVE * 60:.0f} s and a closed-loop time constant of "
              f"{LAMBDA_FLOW * 60:.0f} s. That is about {7 * 60 / LAMBDA_FLOW:,.0f} times faster than the plant's 7 h "
              "time constant."),
        dd_casc,
        mo.hstack([
            mo.stat(f"{_rc['peak']:.2f} / {_rs['peak']:.2f}", label="CV peak, cascade / single (points)", bordered=True),
            mo.stat(f"{_rc['iae']:.1f} / {_rs['iae']:.1f}", label="IAE, cascade / single (point·h)", bordered=True),
            mo.stat(f"{_rc['valve'][-1]:.1f} / {_rs['valve'][-1]:.1f} %", label="Final valve, cascade / single", bordered=True),
        ], widths="equal"),
        mo.md("**Inner loop, first 5 minutes** (a supply-pressure drop of 15 % with the master output frozen):"),
        _f1,
        mo.md(f"**Composition loop over 24 h** for the chosen disturbance ({dd_casc.value}):"),
        _f2,
    ])
    _out
    return


@app.cell(hide_code=True)
def _(
    PAGES,
    dd_split,
    mo,
    nav,
    plant,
    simulate_disturbance,
    sl_LG,
    sl_Ti,
    sl_delay,
    sl_limit,
    sl_phLG,
):
    mo.stop(nav.value != PAGES[2])
    split_runs = {pm: simulate_disturbance(plant, dd_split.value, True, LG=sl_LG.value, Ti=float(sl_Ti.value),
                                           delay=float(sl_delay.value), limit=sl_limit.value / 100.0,
                                           flow_mode="cascade", ph_mode=pm, ph_LG=sl_phLG.value,
                                           t_end=24 * 60.0, nsteps=288, frame_every=10 ** 6)
                  for pm in ("split", "manual")}
    return (split_runs,)


@app.cell(hide_code=True)
def _(
    ACCENT1,
    ACCENT2,
    INK,
    INK2,
    dd_split,
    label_axes,
    mo,
    new_figure,
    np,
    ph_process_model,
    plant,
    sl_phLG,
    split_range,
    split_runs,
):
    _rs, _rm = split_runs["split"], split_runs["manual"]
    _kp, _tau = ph_process_model(plant)
    # the split-range map with the operating points
    _u = np.linspace(0, 100, 201)
    _ac = np.array([split_range(v)[0] for v in _u])
    _al = np.array([split_range(v)[1] for v in _u])
    _f1, (_a0,) = new_figure(1, 5.2, 3.0)
    _a0.plot(_u, _ac, color=ACCENT2, lw=2)
    _a0.plot(_u, _al, color=ACCENT1, lw=2)
    _a0.annotate("acid valve FV-201A", (10, 80), fontsize=8, color=INK)
    _a0.annotate("alkali valve FV-201B", (62, 80), fontsize=8, color=INK)
    _a0.axvline(50, color=INK2, lw=1, ls=":")
    for _val, _lab, _dy in ((_rs["u_ph"][0], "start", 6), (_rs["u_ph"][-1], "end", -14)):
        _a0.plot([_val], [max(split_range(_val))], "o", ms=7, color=INK, mec="white", mew=1.5)
        _a0.annotate(f"{_lab} {_val:.0f} %", (_val, max(split_range(_val))), xytext=(6, _dy),
                     textcoords="offset points", fontsize=8, color=INK)
    label_axes(_a0, "Split-range map (dotted = split point)", "pHIC-201 output (%)", "Valve opening (%)")
    # time responses
    _th = _rs["t"] / 60
    _f2, (_b1, _b2, _b3) = new_figure(3, 10.5, 3.2)
    _b1.plot(_th, _rs["pH"], color=ACCENT1, lw=2)
    _b1.plot(_th, _rm["pH"], color=INK2, lw=2)
    _b1.axhline(plant["pH_ext"], color=INK2, lw=1, ls=":")
    _b1.set_ylim(min(_rs["pH"].min(), min(_rm["pH"].min(), plant["pH_ext"] - 0.1)) - 0.02,
                 min(max(_rs["pH"].max(), _rm["pH"].max(), plant["pH_ext"] + 0.1) + 0.02, plant["pH_ext"] + 1.5))
    _b1.annotate("split range", (_th[-1], _rs["pH"][-1]), xytext=(-4, -12), textcoords="offset points",
                 ha="right", fontsize=8, color=INK)
    _b1.annotate("manual valves", (_th[-1], min(_rm["pH"][-1], plant["pH_ext"] + 1.45)), xytext=(-4, 6),
                 textcoords="offset points", ha="right", fontsize=8, color=INK)
    label_axes(_b1, "Extraction pH (dotted = setpoint)", "Time (h)", "pH")
    _b2.plot(_th, _rs["u_ph"], color=INK, lw=2, label="controller output")
    _b2.plot(_th, _rs["acid"], color=ACCENT2, lw=1.6, label="acid valve")
    _b2.plot(_th, _rs["alk"], color=ACCENT1, lw=1.6, label="alkali valve")
    _b2.axhline(50, color=INK2, lw=1, ls=":")
    _b2.legend(frameon=False, fontsize=7, loc="best")
    _b2.set_ylim(0, 100)
    label_axes(_b2, "pHIC-201 output and valves (split range)", "Time (h)", "%")
    _b3.plot(_th, _rs["cv"], color=ACCENT1, lw=2)
    _b3.plot(_th, _rm["cv"], color=INK2, lw=2)
    _b3.axhline(_rs["sp"], color=INK2, lw=1, ls=":")
    _up = _rm["cv"][-1] >= _rs["cv"][-1]
    _b3.annotate("split range", (_th[-1], _rs["cv"][-1]), xytext=(-4, -12 if _up else 6), textcoords="offset points",
                 ha="right", fontsize=8, color=INK)
    _b3.annotate("manual valves", (_th[-1], _rm["cv"][-1]), xytext=(-4, 6 if _up else -12), textcoords="offset points",
                 ha="right", fontsize=8, color=INK)
    label_axes(_b3, "CV: heavy share in raffinate (AIC-101 in auto)", "Time (h)", "%")
    _crossed = (_rs["u_ph"][0] - 50) * (_rs["u_ph"][-1] - 50) < 0
    _warn = ([mo.callout(mo.md(f"With the valves in manual the pH reached **{_rm['pH'].max():.1f}**, outside the model's "
                               "valid range. The net acid passed through zero: the steep part of the titration curve "
                               "(Technical Background, B13)."), kind="warn")]
             if _rm["ph_out_of_range"] else [])
    mo.vstack([
        mo.md("#### 12b · Split-range control of the extraction pH\n"
              "One controller, pHIC-201, drives two valves through the split-range relay FY-201. Below 50 % output it "
              "opens the **acid** valve, and above 50 % the **alkali** (saponification) valve. The extraction section's "
              "aqueous hold-up is lumped into one acidity balance, so pH now changes with time and moves every "
              "extraction-stage $D$. Compared with **manual**, where both valves stay at their initial openings."),
        mo.hstack([dd_split, sl_phLG], justify="start", gap=1.5, wrap=True),
        mo.hstack([
            mo.stat(f"{_kp:.4f} pH/% · {_tau:.0f} min", label="pH process: Kp · τ = V/L", bordered=True),
            mo.stat(f"{sl_phLG.value / _kp:.0f} %/pH · {_tau:.0f} min", label="pHIC-201: Kc · Ti", bordered=True),
            mo.stat(f"{_rs['u_ph'][0]:.1f} → {_rs['u_ph'][-1]:.1f} %", label="Output start → end"
                    + (" (crossed the split)" if _crossed else ""), bordered=True),
            mo.stat(f"{_rs['ph_peak']:.3f} / {_rm['ph_peak']:.2f}", label="pH peak deviation, split / manual", bordered=True),
            mo.stat(f"{_rs['peak']:.2f} / {_rm['peak']:.2f}", label="CV peak, split / manual (points)", bordered=True),
        ], widths="equal"),
        *_warn,
        mo.hstack([_f1, mo.md(
            f"**Reading the map.** At the start the feed is more acidic than the setpoint, so alkali is needed: "
            f"output {_rs['u_ph'][0]:.0f} %, alkali valve {_rs['alk'][0]:.0f} %. "
            f"After *{dd_split.value}* the controller settles at {_rs['u_ph'][-1]:.0f} % "
            f"(acid {_rs['acid'][-1]:.0f} %, alkali {_rs['alk'][-1]:.0f} %). At exactly 50 % both valves are shut, "
            "so the two reagents never fight each other.")], widths=[1, 1]),
        _f2,
    ])
    return


# ============================================================================
# PAGE 4: Python code
# ============================================================================
@app.cell(hide_code=True)
def _(
    PAGES,
    assemble,
    band_lu,
    cascade_steady,
    control_blocks_svg,
    inner_advance,
    inspect,
    linecache,
    log10_D,
    mccabe_thiele,
    mo,
    nav,
    new_figure,
    mixer_settler_detail_svg,
    pid_svg,
    run_tests,
    simulate_disturbance,
    stability_margins,
    textwrap,
):
    mo.stop(nav.value != PAGES[3])

    def _cell_source(fn):
        """Whole source of the cell that defines `fn` (marimo registers each
        cell's code with linecache, also under Pyodide)."""
        try:
            _lines = linecache.getlines(inspect.getsourcefile(fn) or "")
            _src = "".join(_lines) if _lines else inspect.getsource(fn)
        except (OSError, TypeError):
            return "# source not available in this runtime; see notebook.py"
        return textwrap.dedent(_src).strip()

    _groups = [
        ("Chemistry: D, pH50, % extracted, separation factors, Fenske", log10_D),
        ("Kremser and McCabe–Thiele", mccabe_thiele),
        ("Steady extraction/scrub cascade (tridiagonal)", cascade_steady),
        ("Banded LU solver (half-bandwidth 6)", band_lu),
        ("Mixer-settler dynamics, efficiency sweep and start-up (implicit Euler)", assemble),
        ("Step test, FOPDT fit, SIMC tuning, P/PI/feedforward control and disturbances", simulate_disturbance),
        ("Frequency response, stability margins and PI tuning rules", stability_margins),
        ("Inner loops: cascade flow control and split-range pH control", inner_advance),
        ("Interactive P&ID drawing (SVG)", pid_svg),
        ("Mixer-settler connection diagrams (Figure A1)", mixer_settler_detail_svg),
        ("Cascade and split-range block diagrams (Figure B1)", control_blocks_svg),
        ("Tests", run_tests),
        ("Plotting helpers", new_figure),
    ]
    mo.vstack(
        [mo.md("## 4 · Python code\nEvery function behind pages 2 and 3, in full, exactly as it runs. "
               "The test results are at the bottom of the page.")]
        + [mo.vstack([mo.md(f"### {_t}"), mo.ui.code_editor(_cell_source(_f), language="python", disabled=True)])
           for _t, _f in _groups]
    )
    return


@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[3])
    btn_tests = mo.ui.run_button(label="Re-run tests")
    return (btn_tests,)


@app.cell(hide_code=True)
def _(btn_tests, mo, run_tests):
    btn_tests  # re-runs this cell when clicked; tests also run when page 4 opens
    _res = run_tests()
    _n_pass = sum(r[4] for r in _res)
    _rows = [{"Test": r[0], "Expected": float(f"{r[1]:.6g}"), "Got": float(f"{r[2]:.6g}"),
              "Tolerance": float(f"{r[3]:.3g}"), "Result": "PASS" if r[4] else "FAIL"} for r in _res]
    mo.vstack([
        mo.md(f"### Test results: {_n_pass} / {len(_res)} passed"),
        mo.callout(mo.md("All tests passed." if _n_pass == len(_res) else
                         f"**{len(_res) - _n_pass} test(s) failed.** See the table."),
                   kind="success" if _n_pass == len(_res) else "danger"),
        btn_tests,
        mo.ui.table(_rows, selection=None, page_size=50),
    ])
    return


# ============================================================================
# PAGE 5: Attribution
# ============================================================================
@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[4])
    mo.md(
        r"""
## 5 · Attribution

> **This is an AI-generated project.** The notebook code, text, equations, tests, README and
> web export were written by an AI model from a detailed specification supplied by the author.
> All numbers are for teaching. They are not validated plant data.

### Author
> **Brett Deyhle**
>
> **Contribution:** planned the project and developed the stage 1 prototype with Claude in the chat app; wrote the
> written plan (equations, default settings, reference values and rules); directed every iteration in Claude Code; supplied
> the domain corrections (stage notation, operating lines, precipitation reagents, stripping and organic removal,
> equipment choices); reviewed the results.

### Models and services used
| Item | Role |
|---|---|
| Anthropic Claude (large language model), in an earlier planning conversation (Claude Sonnet 5.5) | Stage 1 prototype lab (one HTML/JavaScript page, `prototype/` in the repository); source of the core model and the written plan (page 1, 1.2) |
| Anthropic Claude (large language model), run through **Claude Code** in a cloud session | Wrote all code and text, ran the tests, built the export and committed to GitHub. Model: Claude Opus 5.5. |
| Muse, Meta's general AI model (no published version name) | Critique of the finished notebook; accept/reject decisions on page 6 |
| Anthropic web search tool (inside Claude Code) | Literature search for separation factors (search excerpts only, see below) |
| marimo | Notebook format, UI widgets, `marimo export html-wasm` |
| NumPy, Matplotlib | Numerics and charts |
| Pyodide (loaded from a CDN in the browser) | Runs the WebAssembly export |
| molab, GitHub, GitHub Pages | Hosting and running the notebook |

### References
Status key: **Full**: the full text was read. **Excerpt**: only a search-engine result/excerpt was seen. Direct page
fetching was blocked by the session's network policy, so **no reference was read in full**.

| # | Reference | Used for | Status |
|---|---|---|---|
| 1 | US Patent 10,227,676, *Process of solvent extraction for separating rare earth elements based on separation factor*: [patents.justia.com/patent/10227676](https://patents.justia.com/patent/10227676) | Ce/La 4, Pr/Ce 2, Nd/Pr 1.5. These were supplied in the specification. The search excerpt confirms the title and scope but **did not show these numbers**. | Excerpt |
| 2 | Xie F., Zhang T.A., Dreisinger D., Doyle F., *A critical review on solvent extraction of rare earths from aqueous solutions*, Minerals Engineering 56 (2014) 10–28: [doi:10.1016/j.mineng.2013.10.021](https://doi.org/10.1016/j.mineng.2013.10.021) | Background on D2EHPA, HEHEHP (PC88A) and cascade configurations | Excerpt |
| 3 | Kumari A. et al., C. R. Chimie (2018), PC88A separation of rare earths from monazite leach: [doi:10.1016/j.crci.2018.09.005](https://comptes-rendus.academie-sciences.fr/chimie/articles/10.1016/j.crci.2018.09.005/) | Reports Ce/La 60.85, Nd/La 72.17 and Pr/La 98.33 at pH 2. This shows that β depends strongly on conditions. | Excerpt |
| 4 | US patent (USPTO full-text PDF 8177881), *Method for extracting and separating rare earth elements* (diglycolamic acid vs PC‑88A): [image-ppubs.uspto.gov/…/8177881](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8177881) | PC‑88A Nd/Pr ≈ 1.4 (supports 1.5); PC‑88A Dy/Tb 2.1 | Excerpt |
| 5 | US patent (USPTO full-text PDF 8802040), *Method for extracting and separating light rare earth element*: [image-ppubs.uspto.gov/…/8802040](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8802040) | PC‑88A Nd/Pr 1.4 under the same conditions as a DGA extractant | Excerpt |
| 6 | Rare Metals (2024), light rare earth separation study: [doi:10.1007/s12598-024-03019-7](https://link.springer.com/article/10.1007/s12598-024-03019-7) | A search summary listed β(Sm/Nd) = 20, β(Sm/Ce) = 54 and β(Ce/La) = 12 for an extraction system. **It was not clear which source gave these numbers**, so they were not used. | Excerpt (attribution uncertain) |
| 7 | Agarwal V., Safarzadeh M.S. et al., Y(III) extraction with PC88A from sulfate, nitrate and chloride media, Mineral Processing and Extractive Metallurgy Review (2018): [doi:10.1080/08827508.2017.1415210](https://doi.org/10.1080/08827508.2017.1415210) | Y separation from light and heavy rare earths (qualitative only, no β) | Excerpt |
| 8 | *Solvent extraction of Sm from chloride solution with PC88A*, Materials Transactions 46(1) (2005) 64–68: [jstage.jst.go.jp](https://www.jstage.jst.go.jp/article/matertrans/46/1/46_1_64/_article/-char/ja/) | Sm–PC88A equilibrium (no Sm/Nd β in the excerpt) | Excerpt |
| 9 | *Solvent extraction and separation of Ce(III) and Sm(III) from mixed rare earth solutions using PC88A*: [onemine.org](https://onemine.org/documents/solvent-extraction-and-separation-of-cerium-iii-and-samarium-iii-from-mixed-rare-earth-solutions-using-pc88a) | Ce/Sm selectivity is best in H₂SO₄ at pH 2 (qualitative) | Excerpt |
| 10 | Fenske, Kremser and McCabe–Thiele relations, as in standard separation-process textbooks (e.g. Seader, Henley & Roper, *Separation Process Principles*, Wiley) | Staging equations on page 2 | Not consulted in this session (from the model's background knowledge) |
| 11 | marimo documentation: [docs.marimo.io](https://docs.marimo.io) | Notebook API, WebAssembly export | Not consulted in this session (from the model's background knowledge) |
| 12 | Skogestad S., *Simple analytic rules for model reduction and PID controller tuning*, Journal of Process Control 13 (2003) 291–309: [doi:10.1016/S0959-1524(02)00062-8](https://doi.org/10.1016/S0959-1524(02)00062-8) | SIMC PI tuning rule (B7, Lab 8) | Not consulted in this session (from the model's background knowledge) |
| 13 | Smith C.L., *Digital Computer Process Control*, Intext (1972); the two-point (28.3 % / 63.2 %) FOPDT fit as presented in standard process-control textbooks (e.g. Seborg, Edgar, Mellichamp & Doyle, *Process Dynamics and Control*, Wiley) | Step-test identification (B6, Lab 8) | Not consulted in this session (from the model's background knowledge) |
| 14 | General background on liquid–liquid extraction, extractant families, saponification, mixer-settlers and the lanthanide contraction (A1–A2, B2): standard hydrometallurgy texts such as Gupta C.K. & Krishnamurthy N., *Extractive Metallurgy of Rare Earths*, CRC Press, and ref. 2 | Concept text on page 2 | Not consulted in this session (from the model's background knowledge; ref. 2 seen as excerpt only) |
| 15 | Seborg D.E., Edgar T.F., Mellichamp D.A., Doyle F.J., *Process Dynamics and Control*, Wiley (4th ed. 2016) | Control terminology, transfer functions, P/PI/PID, frequency response, margins guideline, feedforward, cascade, RGA (B1–B16) | Not consulted in this session (from the model's background knowledge) |
| 16 | Ziegler J.G., Nichols N.B., *Optimum settings for automatic controllers*, Trans. ASME 64 (1942) 759–768; Cohen G.H., Coon G.A., *Theoretical consideration of retarded control*, Trans. ASME 75 (1953) 827–834; Rivera D.E., Morari M., Skogestad S., *Internal model control. 4. PID controller design*, Ind. Eng. Chem. Process Des. Dev. 25 (1986) 252–265 | PI tuning rules (B12, Lab 8) | Not consulted in this session (from the model's background knowledge) |
| 17 | Åström K.J., Hägglund T., *PID Controllers: Theory, Design, and Tuning*, ISA (1995) | Anti-windup, relay auto-tuning, derivative filtering (B9, B10) | Not consulted in this session (from the model's background knowledge) |
| 18 | Rydberg J., Cox M., Musikas C., Choppin G.R. (eds.), *Solvent Extraction Principles and Practice*, Marcel Dekker (2nd ed. 2004); Ritcey G.M., Ashbrook A.W., *Solvent Extraction: Principles and Applications to Process Metallurgy*, Elsevier (1984) | Extraction mechanisms, mass transfer, phase separation, equipment, circuits (A1) | Not consulted in this session (from the model's background knowledge) |
| 19 | International Energy Agency, *Rare earth elements* report, executive summary: [iea.org/reports/rare-earth-elements/executive-summary](https://www.iea.org/reports/rare-earth-elements/executive-summary) | China's 2024 shares of mined magnet rare earths (≈ 60 %) and refining (≈ 91 %) (page 1, 1.6) | Excerpt |
| 20 | International Energy Agency, chart *China's share in rare earth magnet production, 2024*: [iea.org/data-and-statistics/charts](https://www.iea.org/data-and-statistics/charts/china-s-share-in-rare-earth-magnet-production-2024) | ≈ 94 % of sintered permanent-magnet production (page 1, 1.6) | Excerpt |
| 21 | International Energy Agency, commentary *With new export controls on critical minerals, supply concentration risks become reality*: [iea.org/commentaries](https://www.iea.org/commentaries/with-new-export-controls-on-critical-minerals-supply-concentration-risks-become-reality) | Separation and refining as the most concentrated stage (page 1, 1.6) | Excerpt |
| 22 | Uses of La, Ce, Pr, Nd, Sm and Y (page 1, 1.6) and the process flow diagram in Figure P1 (page 1, 1.7) | General background on rare-earth applications and processing | Not consulted in this session (from the model's background knowledge) |
| 23 | Kumari A. et al., extraction of rare earths from chloride medium using D2EHPA, Sep. Purif. Technol. 227 (2019): [eprints.nmlindia.org/7930](https://eprints.nmlindia.org/7930) | Slope-3 dependence of log D on pH (A3) | Cited by the stage 1 prototype; not consulted in this session |
| 24 | Hino et al., *Practical study of liquid-liquid extraction process for separation of rare earth elements*, J. Chem. Eng. Japan 30 (1997): [jstage.jst.go.jp](https://www.jstage.jst.go.jp/article/jcej/30/6/30_6_1040/_article) | Pr/Nd mixer-settler cascade simulation (A8) | Cited by the stage 1 prototype; not consulted in this session |
| 25 | Thakur et al., *Separation of neodymium from lighter rare earths using PC-88A*, Hydrometallurgy 34 (1993) | Nd separation with PC88A (A5, A8) | Cited by the stage 1 prototype; not consulted in this session |
| 26 | *Design of mixer settlers in solvent extraction*: [911metallurgist.com](https://www.911metallurgist.com/design-large-scale-mixer-settlers/) | Mixer retention time and settler sizing (B5) | Cited by the stage 1 prototype; not consulted in this session |
| 27 | Idaho National Laboratory, *Dynamic modeling for the separation of rare earth elements using PC88A in countercurrent mixer-settlers*: [inl.elsevierpure.com](https://inl.elsevierpure.com/en/publications/dynamic-modeling-for-the-separation-of-rare-earth-elements-using-/) | Mixer-settler dynamic model (B7) | Cited by the stage 1 prototype; not consulted in this session |
| 28 | *Dynamic modeling of an industrial copper solvent extraction process* (Aalto University): [acris.aalto.fi](https://acris.aalto.fi/ws/portalfiles/portal/6353610/Dynamic_modeling_of_an_industrial_copper_solvent_extraction_process.pdf) | Mixer plus settler-delay representation of a stage (B7) | Cited by the stage 1 prototype; not consulted in this session |

**Flags on parameter values.** No idx value was changed. Ce/La 4, Pr/Ce 2 and Nd/Pr 1.5 are kept as given (attributed to
ref. 1, and Nd/Pr is consistent with refs. 4 and 5). **Sm/Nd = 7 and Y/Sm = 40 remain teaching estimates.** No source in
this session gave a comparable PC88A value: the only Sm/Nd figure found (20, ref. 6) has uncertain attribution and
conditions. Published β for Ce/La range from about 4 to above 50 depending on the medium, so every β here should be read as illustrative.

### Choices made without asking (as instructed)
* **Plotting library:** Matplotlib (ships with Pyodide). The charts are static images: they redraw on every slider change but have no hover tooltips.
* **Project Background page (page 1):** added at the author's request ahead of the Technical Background. The Planning
  section (1.2) is written from the author's account of the process. The stage 1 prototype is kept unchanged in
  `prototype/`, and a compressed copy is embedded for the download button. Figure P1 is generated by `figures/make_pfd.py` (the PNG and SVG are in
  `figures/`) and embedded in the notebook as a compressed SVG, so the page needs no extra files. The model name is a
  placeholder for the author to fill in.
* **Pages:** a tab bar at the top. Each page's cells render only when that page is selected, so the expensive lab cells do not run while other pages are open.
* **Feed concentration:** $c_F$ = 100 mmol/L total in the cascade and dynamics (adjustable). Extractant C = 0.5 M in sections 3, 5 and 6.
* **Flows in section 5 are per unit feed.** Section 6 multiplies S and W by F (L/min).
* **Time stepping:** start-up is integrated in 1,440 implicit-Euler steps over max(48 h, 3 × hold-up/F), up to 240 h. Disturbances are integrated in 2‑min steps over 36 h at the default plant size. The PI output updates every step.
* **Settling time:** both product purities must stay within ±1 point. The ±1 point bands are drawn on the chart.
* **Disturbance step:** applied at t = 0 from the nominal steady state, which is also the setpoint.
* **Process gain:** central difference over S ± 5 %. Kc = LG/|Kp|. The controller is direct acting (output rises with the CV) because the process gain is negative.
* **Phase volumes** in the dynamic model are fixed at the nominal split, even when the flows change.
* **Ce(IV) switch:** applies to sections 1 and 2 only.
* **Project balance and depth:** following the author's requests, the notebook is split 50/50 into Part A
  (Separations, lab sections 1–5) and Part B (Process dynamics and control, lab sections 6–10). Page 2 is written as a
  textbook chapter with derivations and worked examples, and has a matching chapter for every lab section.
* **Extra tools beyond the original specification:** the stage-efficiency sweep (Lab 6), start-up profile snapshots
  (Lab 7), the open-loop step test with Smith's FOPDT fit, SIMC suggestion and a tuning-rule table (Lab 8), the Bode
  plot with gain and phase margins (Lab 9), and the P-only and PI + S/F feedforward modes, adjustable solvent-flow limit,
  and IAE, ISE, extract purity and time-on-limit tracking (Lab 10). The reference controller (Kc = LG/|Kp| from ±5 %
  steady states) is unchanged.
* **Stability margins** are computed on the fitted FOPDT model plus the analyzer delay. The full plant was checked by
  simulation: its true P-only stability limit (LG between 60 and 65) is about twice the model's (about 28). Page 2, B11
  discusses this.
* **Interactive P&ID (Lab 11):** drawn as SVG in Python (no extra libraries). Tags follow ISA-5.1 style but the loop
  numbers are invented. Frames are stored every 30 min of simulated time (every 15 integration steps). Bars show the
  settler outlet concentrations, and ▲/▼ mark stages whose settler metal changes by more than 2 % per hour. Play uses
  marimo's refresh timer. The pH and level loops are drawn but treated as ideal.
* **Cascade and split-range control (Labs 10–12, Technical Background B13.1–B13.2):** the inner loops are simulated in 3‑s
  sub-steps inside each plant step. FIC-101 is an IMC-tuned PI (λ = 12 s) on a first-order valve (τ = 6 s, linear,
  50 % open at nominal flow). pHIC-201 is a lambda-tuned PI on a lumped extraction-section acidity balance (strong
  acid/strong base titration curve, 30 s electrode lag). The split-range relay has no gap and no overlap. Reagents are
  1 mol/L HCl and NaOH at up to 0.05 L/min per L/min of feed, and the feed's free acid is 0.025 mol/L (pH 1.6). All these
  values are teaching estimates. The defaults (cascade flow, ideal pH) reproduce every earlier reference result.
  "Extraction pH −0.05" becomes an equivalent feed-acid step when the pH is dynamic.
* **Feedforward** is static (S = S0·F/F0 using the measured feed flow, with no lag) and acts only on the feed-flow disturbance.
* **SIMC closed-loop time constant:** τ_c is set to the total dead time (process θ + analyzer delay), the usual "tight
  control" choice.
* **Test tolerances:** set to the number of decimals quoted in the specification (for example ±0.0005 for pH50 and ±0.1 point for purities).
"""
    )
    return


# ============================================================================
# PAGE 6: AI critique
# ============================================================================
@app.cell(hide_code=True)
def _(PAGES, mo, nav):
    mo.stop(nav.value != PAGES[5])
    mo.md(
        r"""
## 6 · AI critique

The assignment asks for a **second AI model to critique the work and suggest improvements**, and for a justification of what
is accepted or rejected. Brett gave the finished notebook to **Muse**, Meta's general AI model (Meta does not publish a
separate version name for it), and asked for critiques. The critique is reproduced below **word for word**, except that the
model name it mentions is shown as [model name]. It comes from a different company's model than the one that built the
notebook (Anthropic's Claude, page 1, 1.3). The decisions on each point (6.2) were agreed between Brett and the build model,
which then made the accepted changes. Section 6.3 then compares the **outcomes** of the two Claude models that implemented the
plan: the Claude Sonnet 5.5 prototype and this Claude Opus 5.5 notebook.

### 6.1 · The critique (Muse)

**What's strong**

* The honesty is unusual for an AI-generated project. The prompt log, the model list ([model name] via Claude Code), and the
  assumptions in A9/B17 are all explicit. The references page even says no reference was read in full.
* The dynamics/control teaching is the best part. It correctly notes one solvent flow can only hold one purity, that the
  process gain is negative so the controller must be direct-acting, and that the FOPDT model is wrong by a factor of two on
  ultimate gain — model LG_u ≈ 28, plant LG_u 60–65, period 94 min vs 46–48 min — and it says so in B11 rather than hiding it.
* The staging derivations (Kremser, McCabe–Thiele, cascade tridiagonal) are internally consistent mathematically.

**The main critiques, middle level**

**1. The chemistry numbers drive everything, and two of them are invented.**
Sm/Nd = 7 and Y/Sm = 40 are flagged as teaching estimates, but they're not just placeholders — they set the headline results.
With them, Sm|Y gives 100.0% purity in 3+3 stages and La|Nd gives 99.9% in 4+4, while the flagship Pr|Nd pair gives only
79.6% in 10+10. A reader will take those as real difficulty rankings. Worse, the notebook's own reference 3 reports Ce/La ≈ 61
at pH 2, versus the 4 used here. It notes β depends on conditions, then uses a single constant β at all pH, loading, and
extractant concentrations. The patent numbers (Ce/La 4, Pr/Ce 2, Nd/Pr 1.5) were supplied by the author and, per the
references page, the search excerpt "did not show these numbers."
PC88A and D2EHPA are also treated as interchangeable with the same idx values, and the slope-3 law
`log D = idx + 3(pH−2) + 3 log(C/0.5)` assumes dimer concentration is simply proportional to total extractant, with no
activity, anion, temperature, or saponification effects. The H+ released by extraction — 3 per metal ion — is never balanced;
pH is just fixed per section.

**2. The three staging models don't agree with each other, and the cascade ignores loading.**
Kremser assumes constant D, McCabe–Thiele uses the loading isotherm `y = Dx/(1+Dx/Q)`, and the cascade goes back to linear
`y = Dx`. For Nd at 40 mmol/L, 3 stages: Kremser implies ~0.07 mmol/L raffinate, McCabe–Thiele gives 0.152 — a factor of
two, with no reconciliation in the text.
The cascade flaw is checkable: raise the feed to 300 mmol/L and peak organic loading hits 189 mmol/L against Q = 83.3,
`loading_ok = False`, yet the reported purities don't move at all — still 79.6%. The cascade is linear in feed concentration,
so the feed slider changes nothing except triggering a warning. In reality saturation would collapse D and purity. Either put
the isotherm in the cascade, or refuse to report purities when the loading check fails.
Fenske has the same problem in the other direction. It's a distillation total-reflux result; an extraction/scrub cascade has
no reflux, so N_min = 34.1 stages for Nd/Pr at 99.9% isn't the minimum for this flowsheet — it's a lower bound at infinite
internal flow. The notebook derives it cleanly but never explains why the actual cascade needs 20 stages just to reach 79.6%.

**3. The control results are for an unrealistically clean loop.**
The analyzer is a pure 10-minute dead time, continuous and noise-free. No measurement noise, no electrode lag in the main
loop (only 30 s in the pH sub-loop), no valve stiction or nonlinear valve characteristic, no level/hydraulic dynamics. The
FOPDT fit gives τ = 6.96 h, θ = 14 min (+10 min analyzer) — so θ/τ is only ~0.06, a lag-dominant plant where dead time
barely matters, yet the tuning discussion is framed around dead time limiting performance.
The step-test gain is also direction-dependent, which the notebook does note: +5% S gives Kp = −20.35, −5% gives −22.75,
central difference −21.55 points per L/min. Tuning uses the central value, identification uses a one-sided step — a small
inconsistency, but it means the SIMC/ZN recommendations inherit ~6% gain uncertainty before any model error.
The inner loops are the most invented part: lumped strong-acid/strong-base pH balance with 1 M HCl/NaOH, no buffering by the
extractant itself, no metal hydrolysis, and D clamped to ±1 pH of setpoint. The split-range and cascade demonstrations work,
but only inside those invented parameters.

**4. It's binary-only, with no strip or recycle.**
Every lab is one light/heavy pair at 50:50 feed. A real feed contains all six elements, so a Pr|Nd cut would be contaminated
by La/Ce on the light side and Sm/Y on the heavy side. There's no stripping section, solvent enters metal-free every time, and
there's no solvent inventory or degradation. That makes the 79.6% / 99.9% purities best-case in a way the text doesn't stress
enough.

**Weakest three, in order**

1. Sm/Nd and Y/Sm separation factors — they manufacture the easiest-looking separations in the lab.
2. Loading-inconsistent cascade — it reports purities it knows are physically impossible at high feed.
3. No external validation — 91 passing self-tests, zero comparisons to a measured D-vs-pH curve or a published cascade.

**What I'd fix first**

Replace the two estimated β values with a measured isotherm from one paper, even if it's only for one pair, and show the
model against that curve. Then make the cascade use the same isotherm as McCabe–Thiele, so feed concentration actually
matters. After that, add analyzer noise and a ±50% dead-time variation to the tuning tests — if SIMC still holds up there,
the control conclusions become much more believable.

### 6.2 · Decisions: accept or reject
Each claim in the critique was first **re-checked against the model**. Every number it quotes is correct: Kremser 0.070 vs
McCabe–Thiele 0.152 mmol/L; 300 mmol/L feed giving a loading of 189 against Q = 83.3 with the purity unchanged; Sm|Y 99.99 %
and La|Nd 99.9 %; Ce/La ≈ 61 in reference 3. Two framing claims were found to be overstated. A5 already presents Fenske as a
total-reflux lower bound, and A8 already explains the 79.6 % through the extraction-factor window and the near-parallel
operating lines. B4 already calls the plant lag-dominant. Changes were made by **Claude Code, the build model (page 1,
1.3)**, and checked with the test suite (106 checks at present).

| # | Critique point | Decision | Reason | What changed |
|---|---|---|---|---|
| 1a | Sm/Nd and Y/Sm are invented and set the headline results | **Partly accepted** | Replacing them was **rejected**: the build model could not open papers (search excerpts only), so any "measured" value would just be a new, unverified guess. Making their influence visible was accepted. | Lab 5 flags Nd\|Sm and Sm\|Y as illustrative and adds a **β multiplier** (0.5–2×) to show sensitivity; A8 explains it; test added |
| 1b | One constant β at all conditions; PC88A = D2EHPA; simple slope-3 law; no H⁺ balance | **Rejected (documented)** | Each needs measured data and a major model extension, beyond the agreed scope (page 1, 1.7). | A9 now states each limitation explicitly |
| 1c | Patent values unverified; reference 3 gives Ce/La ≈ 61 | **Rejected (already disclosed)** | Page 5 already says the patent excerpt did not show the numbers. Reference 3 is a monazite leach liquor under different conditions, so it is not a like-for-like value. | None beyond this note |
| 2a | Kremser and McCabe–Thiele disagree (0.07 vs 0.152) | **Accepted** | A real gap in the explanation: the difference is the loading limit, but the text never said so. | A7 explains it; Lab 4 draws the dilute line and lists both raffinates; test: McCabe–Thiele with unlimited capacity equals Kremser |
| 2b | The cascade ignores loading and reports impossible purities | **Accepted** | The most serious flaw found: purities were shown that the model itself flagged as invalid. | New **competitive-loading** cascade (shared capacity Q, solved iteratively); dilute purities **hidden** above Q; warning when the models differ by > 1 point; 5 tests. **Finding:** at the default 100 mmol/L feed the Pr\|Nd purities change from 79.6/79.6 % to **56.3/91.2 %**, so loading already matters well below Q |
| 2c | Fenske framed as a minimum; 79.6 % never explained | **Rejected** | Overstated: A5 presents Fenske as the total-reflux lower bound, and A8 explains the 79.6 %. | None |
| 3a | Clean loop: no analyzer noise; dead time assumed exact | **Accepted** | Nominal performance alone is not convincing. | Lab 10 **analyzer-noise** slider and a **robustness check** (SIMC at dead time ×0.5/×1/×1.5 with noise); test. **Finding:** SIMC settles in every case (peak 0.76–0.81 points), but noise multiplies solvent-flow movement about 45×, which shows why analyzer filtering is needed (B12) |
| 3b | Tuning framed around dead time although θ/τ ≈ 0.06 | **Accepted (wording)** | Fair. B4 noted it, but the tuning discussion did not connect the two. | B12 explains why dead time matters only weakly here |
| 3c | One-sided step gain vs central-difference gain | **Accepted** | Small but real inconsistency. | Lab 8 shows both step gains and the % difference; B9 quantifies about 11 % (±6 %) |
| 3d | The inner-loop (pH, valve) parameters are invented | **Rejected (documented)** | The inner loops demonstrate control *structure*, not plant data; the parameters are already labelled teaching estimates (B17). | B17 also lists the missing stiction, valve characteristic and level dynamics |
| 4 | Binary feed only; no stripping, recycle or solvent inventory | **Rejected as a model change; accepted as wording** | A multi-element cascade with stripping and recycle is a major extension beyond the scope. It is also exactly the area Brett wants to learn next (page 1, 1.9). | A8 now states plainly that all purities are **best case** and why |
| — | "No external validation" (weakest point 3) | **Deferred** | Correct, but it needs a measured D-vs-pH curve or a published cascade, which the build model cannot access. | If Brett supplies a paper's data, the model can be fitted and compared in the same way |

**Summary.** Of the critique's four main points, the two that were checkable in the model (the staging and loading
inconsistency, and control robustness) were accepted and fixed. The chemistry points that need real data were rejected or
deferred, with the reason recorded and the limitation made more visible in the notebook. The critique therefore led to one
substantive model correction (loading in the cascade), one new robustness result, and clearer statements of uncertainty.

### 6.3 · Comparison of outcomes: Sonnet 5.5 prototype vs Opus 5.5 notebook
The assignment also asks for the plan to be **implemented with at least two AI models and the outcomes compared**. Two
Claude models implemented this project: **Claude Sonnet 5.5** wrote the prototype lab in a chat (stage 1, page 1, 1.2), and
**Claude Opus 5.5** wrote this notebook in Claude Code (stage 3). Sonnet 5.5 produced the prototype in **two versions**: the
HTML/JavaScript lab and a marimo/Python notebook (both kept in `prototype/`). To compare *results* rather than features, both
prototype versions were run **unchanged** on the same cases as the notebook: the JavaScript model functions in Node.js,
and the Python notebook directly.
Both tools use the same default settings: C = 0.5 mol/L, a 100 mmol/L 50:50 feed, Pr|Nd with 10 + 10 stages, S = 2.9 and
W = 0.45 L/min, 8 L mixers, 40 L settlers, a 12 s mass-transfer time, and PI control with loop gain 2, Ti = 120 min and a
10 min analyzer delay. The prototype's results are reproduced in the notebook's test suite (7 checks).

**Table 6.3a · The shared model: both implementations give the same numbers**

| Quantity | Sonnet 5.5 prototype (JavaScript and Python versions agree) | Opus 5.5 notebook (Python) |
|---|---|---|
| pH50 of La, Ce, Pr, Nd, Sm, Y (C = 0.5 M) | 2.360, 2.159, 2.059, 2.000, 1.718, 1.184 | 2.360, 2.159, 2.059, 2.000, 1.718, 1.184 |
| D at pH 2.3, La … Y | 0.662, 2.65, 5.30, 7.94, 55.6, 2224 | 0.662, 2.65, 5.30, 7.94, 55.6, 2224 |
| Kremser raffinate, Nd, 3 stages (mmol/L) | 0.0698 | 0.0698 |
| McCabe–Thiele raffinate, Nd, n = 1–4 (mmol/L) | 6.910, 1.122, 0.152, 0.019 | 6.910, 1.122, 0.152, 0.019 |
| Cascade purity, raffinate / extract (dilute model) | Pr\|Nd 79.57 / 79.62 · La\|Ce 96.62 / 97.11 · Ce\|Pr 91.36 / 90.75 · La\|Nd 99.91 / 99.94 · Nd\|Sm 98.00 / 98.44 · Sm\|Y 99.99 / 99.99 % | identical (difference < 10⁻¹⁰ points) |
| Peak solvent loading, Pr\|Nd | 62.9 mmol/L (75 % of Q) | 62.9 mmol/L (75 % of Q) |
| Mixer-settler steady purity, Pr\|Nd (12 s transfer) | 78.11 / 78.81 % | 78.11 / 78.81 % |
| Start-up: time until both purities are within 1 point | 23.1 h | 23.1 h |
| Process gain Kp (heavy share of raffinate vs solvent flow) | −21.55 points per L/min | −21.55 points per L/min |
| Feed flow +20 %: peak deviation, no control / PI; IAE with PI | 6.90 / 1.82 points; 11.96 point·h | 6.90 / 1.82 points; 11.96 point·h |
| Feed composition 60 % heavy | 7.34 / 1.40 points; 9.59 point·h | 7.34 / 1.40 points; 9.59 point·h |
| Extraction pH −0.05 | 15.17 / 5.15 points; 36.5 point·h | 15.17 / 5.15 points; 36.5 point·h |
| Scrub flow −20 % | 3.83 / 0.76 points; 4.85 point·h | 3.83 / 0.76 points; 4.85 point·h |

Sonnet's Python version gives the same values as its JavaScript version in every row; its start-up time is
23.08 h and its PI loop ends at the same solvent flows (3.28, 3.23, 4.10 and 2.69 L/min for the four disturbances).

**Why they agree.** The written plan (stage 2) carried the prototype's equations, parameter values and reference results
into the build, so the two models implemented the **same mathematical model**. They wrote it independently, in different
languages and with different numerical methods: the JavaScript prototype uses dense Gaussian elimination for the cascade
and an unpivoted banded solver for the dynamics, and the Python prototype uses dense NumPy solves and a matrix inverse;
the notebook uses the Thomas algorithm and a banded LU factorisation. The
remaining differences are at the level of rounding and time step: a start-up time of 23.08 h with a 2.4 min step against
23.07 h with a 2 min step, and Kp differing in the sixth digit. Agreement to this level is an **independent check that both
codes solve the equations correctly**. It is *not* evidence that the model is physically right, because both share the same
assumptions, including the two estimated separation factors (6.2, point 1a).

**Table 6.3b · Where the outcomes differ**

| Outcome | Sonnet 5.5 prototype | Opus 5.5 notebook | What it means |
|---|---|---|---|
| Pr\|Nd purity at the default feed | 79.6 / 79.6 %, shown as **valid** (loading 75 % of capacity) | Dilute model 79.6 / 79.6 %; with **competitive loading 56.3 / 91.2 %**, Nd recovery 24 % | Both models made the same error: a "loading below capacity" check that is too lenient. A prototype user would accept a raffinate purity about 23 points too high. Neither Claude model caught it; the critique from a different company's model did (6.2, point 2b). |
| Other pairs with competitive loading (raffinate / extract) | Not available | La\|Ce 74.8 / 99.6 · Ce\|Pr 61.2 / 97.9 · La\|Nd 90.8 / 99.999 · Nd\|Sm 87.2 / 99.8 · Sm\|Y 99.5 / 100.0 % | Loading matters for every pair, most for the hardest separations. |
| Controller tuning | Loop gain and Ti set by hand | FOPDT step-test fit, SIMC, Ziegler–Nichols, Cohen–Coon and lambda rules, Bode gain and phase margins | Only the notebook can *design* the controller and show its stability margins. |
| Control structure | One PI loop on the solvent flow | P, PI and feedforward modes; cascade flow loop FIC-101; split-range pH loop pHIC-201 | Seven disturbances instead of four, including the inner-loop upsets. |
| Robustness | Not tested | Dead time ×0.5 / ×1 / ×1.5 with analyzer noise: SIMC settles every time; noise raises solvent-flow travel about 45× | Only the notebook supports the claim that the tuning is robust. |
| Verification | No automated tests | 106 automated checks, run before every push | Errors in the notebook are caught when code changes. |
| Visual output | Charts | Charts, an animated P&ID with stage concentrations, stage and cascade diagrams, a process flow diagram | Better for presenting the process as a plant. |
| Delivery | One 80 kB HTML file that runs in any browser at once, plus a 700-line marimo notebook | 6-page marimo notebook (about 6,000 lines) exported to WebAssembly; the first load downloads Python | The prototype is far lighter; the notebook adds the teaching text, the code page and the process documentation. |

**Comparison summary.**
* **Correctness of the shared model:** a tie. Sonnet 5.5 in a chat produced a correct prototype in two languages, and
  Opus 5.5 reproduced every one of its numbers.
* **Depth:** Opus 5.5 in Claude Code went much further: loading, controller design, robustness, inner loops, tests and
  diagrams. This is partly the model and partly the tool. Claude Code could run code, test it and check pages in a
  browser, which a chat cannot.
* **Blind spots:** both Claude models shared the same blind spot (the lenient loading check, `valid = loading <= 1.0`
  in Sonnet's code). Running the plan through a second implementation copied the error rather than exposing it. A critique by a **different** model (Muse) found it.
  That is the strongest argument in this project for using more than one AI model.
"""
    )
    return


# ============================================================================
# PAGE 7: Video Presentation
# ============================================================================
@app.cell(hide_code=True)
def _():
    # YouTube link of the presentation: paste it between the quotes, e.g.
    # VIDEO_URL = "https://www.youtube.com/watch?v=XXXXXXXXXXX"
    VIDEO_URL = "https://www.youtube.com/watch?v=Jk0P9dq1EVc"

    # Verbatim YouTube auto-generated transcript: (start time, text), not edited.
    TRANSCRIPT = [
        ('0:00', "So today we'll be talking about uh my AI project for separations and process dynamics and controls. So my topic is uh"),
        ('0:09', 'rare earth separations and the process controls within there. So this project is fully AI generated. So uh to make'),
        ('0:18', 'this project I first started planning with uh Claude Sonnet and then from there built an interactive page and'),
        ('0:27', "built a final planned that was then uh given to Opus 5.5 to where uh we built the website that you're seeing now. And"),
        ('0:36', 'then after the website was fully uh developed I used Museai to uh for some critiques to build upon there. So uh now'),
        ('0:46', 'into the project itself. So what is rare earth?'),
        ('0:52', 'So uh here on our project uh background slide'),
        ('0:59', 'uh we have things that I had looked into and wanted to add in the conversations I'),
        ('1:04', 'had had with AI. But now on to uh why kind of rare earth matters. So rare'),
        ('1:12', 'earth uh is mainly composed of the lanthnides from lanthnum to luteium plus yrium'),
        ('1:20', 'and uh a lot of these have many uses in everyday life. Uh if you drive a car your catalytic converter is used uh'),
        ('1:29', 'within your car your catalytic converter has aluminina that is stabilized by lanthinum serium praodmium and more.'),
        ('1:37', 'And then towards uh the heavier lanthnides you also are they are also'),
        ('1:44', 'used for uh nuclear medicine as well and magnets.'),
        ('1:50', 'So uh this is kind of our basis on what rare earth is and its overall impacts.'),
        ('1:55', "So uh what we're going to go through first. So we first kind of touched on our uh what rare earth is. Then we're"),
        ('2:03', "going to go into uh the process uh some of the technical background within there. And then we're going to go"),
        ('2:10', "into uh our lab uh which we'll first start with the separations portion and then go into the process dynamics and controls."),
        ('2:20', "So now that we've defined what rare earth is uh what is the phenomena behind it that uh is used to separate it."),
        ('2:33', 'So going now to our technical background.'),
        ('2:40', 'So rare earth uh refining in general is very difficult due to something known as the lanthnide contraction. So the'),
        ('2:49', 'lanthnide contraction is something that is u'),
        ('3:00', 'it is something that makes rare separation very difficult. So from all the way from lantham to latium plusum they are all trivalent meaning they have'),
        ('3:09', 'three uh protons in acid solutions. So their chemistry is very similar and you then in addition to that you have the'),
        ('3:17', "lanthnine contraction. So as you're going across from the lighter uh from lanthnum serium all the way down to"),
        ('3:24', 'luteium you are going to notice that your that uh your ionic radius is going to steadily shrink as it goes on.'),
        ('3:33', 'And uh thoughum is not a lanthnide, it still does follow kind of the same general rule with its ionic radius being very similar to homeium.'),
        ('3:44', 'And another bit of an exception is uh for uh one of the elements that we will be'),
        ('3:51', "discussing in this is serium. Serium can actually be oxidized to uh 4 plus and uh europium which we won't be discussing can be reduced down to 2+."),
        ('4:03', 'So this is the overall chemistry that makes it very difficult as they act very similar to one another which makes the separation more difficult.'),
        ('4:13', 'So the mechanism of separation used for to separate these rare earth elements'),
        ('4:20', "is something known as liquid liquid extraction which liquid liquid extraction is where you're transferring a solute from one liquid phase to"),
        ('4:28', 'another liquid phase uh based off of one based off of the solute having an affinity an affinity for one of the two'),
        ('4:36', 'phases. So of these two phases uh there you have the aquous phase as well as the'),
        ('4:44', 'organic phase. So the aquous phase uh which is what comes in as your feed. So'),
        ('4:53', "when you're looking at your feed you have uh you have uh ore that has previously been"),
        ('5:02', "cracked and leeched which is very similar to something known as acid digestion. So if you're thinking about uh with work uh on my co-op experience,"),
        ('5:11', 'I worked in aluminum manufacturing uh with rare earth ad with rare earth'),
        ('5:17', 'additives. So uh kind of my intuition before uh looking into that was well for'),
        ('5:25', "ICP uh we have to do acid digestion. So where you're taking a solid and then digesting it into a liquid"),
        ('5:33', 'uh which is something that is semi similar to that of uh of uh the feed for'),
        ('5:40', "rare earth. So now if we go back to our project background, we'll actually look at"),
        ('5:48', 'the overall rare earth processing'),
        ('5:54', "from mining all the way to high purity oxides such as lantham oxide, serum oxide, and so forth. But what we're"),
        ('6:02', 'specifically going to be looking on into is this individual separations here in green with the uh yellow boxes in there'),
        ('6:10', 'with the mixer settlers. And what I was previously referring to uh for the feed is your cracking and leeching done here,'),
        ('6:20', 'which then goes into your feed just as an overall basis.'),
        ('6:27', 'And now back to our technical background and looking back into uh the two different phases.'),
        ('6:34', 'So uh the aquous phase which is our feed. So the two most the uh three most important properties are the acidity. So your pH and then your metal composition.'),
        ('6:46', 'So uh your metal composition is very dependent on what um is very dependent on what the separation'),
        ('6:54', "you're going to get throughout. And then as well as the ionic strength which can change your metal activity"),
        ('7:02', 'and then the most important is your organic phase. So the organic phase often referred to as uh the organic'),
        ('7:09', 'solvent is a mixture. So you have your extractant which is what is reacting with the metal and carrying it into the'),
        ('7:16', 'organic phase which is what uh which is what creates that affinity uh grabbing'),
        ('7:23', 'uh either the lighter or the heavier of the two uh rarest elements. So for this'),
        ('7:31', 'specific uh project this is using organo phosphorus uh extractants in solutions.'),
        ('7:39', 'So this PC88A and this D2 EHPA these are all organo phosphorus and this is where the organic'),
        ('7:48', "uh has a higher affinity for the heavier rare earth elements and in my personal experience uh I've gotten solutions"),
        ('7:56', "before with tributal phosphate trace amounts of that in lanthinum nitrate which this is where it's sort of the"),
        ('8:03', 'opposite so where uh the lighter rare earth elements will go into the organic rather than the aquous'),
        ('8:12', 'and then uh your other component is your dilutin which dissolves extractants and sets your density. So this is often kerosene'),
        ('8:20', 'and then when we look into uh sort of the distribution between u your'),
        ('8:27', 'different element your different uh concentrations. We use something known as the distribution factor which is uh'),
        ('8:37', 'your ratio of your molar concentration in the organic uh divided by the aquous.'),
        ('8:46', "And then furthermore we have the extraction factor which we'll get to in a more physical sense in uh the lab as well."),
        ('9:04', 'And if we were to zoom in on our picture from our uh process diagram. So within'),
        ('9:10', 'liquid liquid liquid extraction, we have our mixer settlers. So we have our mixer here, which is where our organic is'),
        ('9:19', 'coming in from the top and our mixer is coming in from the bottom.'),
        ('9:23', "And in there it's being mixed around. So you're getting two distinct layers. And then they'll separate out in your settler. And then your organic will then"),
        ('9:33', 'travel to the right in to the mixer to the right. And uh your aquous will then'),
        ('9:42', 'go to the mixer on the left travel back around.'),
        ('9:46', "So if we look uh zoom in a little bit, we'll zoom out a little bit now looking at overall our different stages and so"),
        ('9:55', 'forth. So uh we have our organic that is our organic solvent that is coming in going from the left to the right which'),
        ('10:02', "is then leaving with our loaded uh organic which is where uh for this specific uham for this specific example we're using"),
        ('10:11', 'the organo phosphorus u organic solvent as the extractant. So'),
        ('10:19', "that's going to pull the heavier products up there. So if we were using neodymium in pra in praodymium, it would pull the neodymium into uh the loaded"),
        ('10:29', 'organic which would then leave from there in a higher concentration. And then at the bottom you have your aquous'),
        ('10:36', "which is often a uh form of acid usually hydrochloric, nitric and so forth uh depending on your uh feed composition and what you're trying to change."),
        ('10:48', 'So uh you have your scrub which is coming in through the bottom here and then your leaving stream how you have the loaded organic coming uh'),
        ('10:57', 'being your heavy stream coming out. You have your raffinet which is your lighter product coming out through the bottom as well from your aquous phase. And then'),
        ('11:06', "you're going to have your feed coming in through the middle and uh your stage assuming your streams are set as this."),
        ('11:12', 'You have your extraction section and then you have your scrub section.'),
        ('11:19', 'And the notation is uh below for the numbering as well. So the number of your extraction stages is n and your number'),
        ('11:28', 'of scrub stages is m and then your total stages is n plus m. So now moving on uh'),
        ('11:36', "to our interactive lab, we'll first start again with our separations and then"),
        ('11:42', 'transfer into our uh process dynamics and controls.'),
        ('11:48', "So our first uh lab that we're going to look into is our percent extracted"),
        ('11:55', 'versus our pH. So as we can see through here we have uh the distribution between'),
        ('12:02', "these uh six rare earth elements that we're going to be using throughout. So we have itrium though not technically a"),
        ('12:10', 'lanthnanide functions very similar to alanthnide and then we have samarium neodymium praodymium serium and lanum.'),
        ('12:19', 'So what we see is how important our pH is here as that kind of is our biggest driving'),
        ('12:26', 'force as uh what we had talked about in the aquous uh uh for the aquous uh phase is your pH.'),
        ('12:36', "So this is very important here. So what we're able to adjust, we can we can adjust our extract into concentration"),
        ('12:43', "for this. I'm going to leave that uh the same. But what we'll see is we have our organic to aquous ratio here. So as we adjust this, we actually shift our pH."),
        ('12:53', 'The distribution between the two will not change.'),
        ('12:57', "So if we shift this to 2.2, what we'll notice is that everything will shift down in favor a lower pH."),
        ('13:05', 'And if we increase it further, it will go down even further.'),
        ('13:08', 'So, uh ultimately your organic to aquous ratio is dependent on uh'),
        ('13:16', "your overall downstream process. If you're able to recover all of that organic that you're using within your mixer settlers and recovering it from"),
        ('13:25', "your purification step so it's not leaving in your finished product, uh whether that be totes that you're sending to other sites and things like"),
        ('13:33', "that, your customers, then uh if you're able to recover it, then your organic to aquous, you can move it around a little"),
        ('13:39', "bit more. If you're sending out uh less purified, then it becomes something you want to monitor more closely. So overall"),
        ('13:47', 'we see that that shifts uh as you uh change your organic to aquous ratio. Uh but the biggest uh thing that we can'),
        ('13:57', "know from this is when you oxidize your serum from serum 3+ to the trivalent to four what we'll notice is that serum"),
        ('14:05', 'shifts all the way over. So that allows you to extract serum uh as the earliest and allows for uh easier separation compared to the others.'),
        ('14:16', 'So now on to our next lab is where we have our separation factors and the'),
        ('14:22', 'fensky minimum stages. So uh similar to dissolation we also have the fensky equation where uh you can use this to'),
        ('14:31', "determine your uh minimum number of stages. So for this uh it's the purity of a split between two elements. So we"),
        ('14:38', "have uh multiple uh uh elemental ratios. So we have serum and lanthinum praio demium which I'll"),
        ('14:47', 'refer to as just simply praio and then serium neodymium praio and then samarium neodymium atrium samarium.'),
        ('14:56', 'So uh if we look at our equation so what we have here is our n minimum number of stages and we have our p here which is'),
        ('15:04', 'equal to our purity which we can actually set here. So a little bit of background on the target purity. So what'),
        ('15:10', 'we see is overall uh kind of your cap within the industry is 0.999.'),
        ('15:18', 'So 4 9 is the most pure you can get and uh the least pure you can get is 0.99.'),
        ('15:26', 'So those are your general range of purity. Though on in uh on paper it'),
        ('15:33', "doesn't uh sound like too big of a difference between the two. Uh in reality it's very significant as you could have uh going"),
        ('15:42', "from three nines to four well going from four 9ines to 3 9's you can get uh excess tributal phosphate in your system"),
        ('15:50', "which if you have any uh PVC within your process it will uh degrade it. So it's very important to monitor that as well."),
        ('16:00', 'So as you would expect if you increase your purity your minimum number of stages is also going to increase.'),
        ('16:08', 'And I forgot to mention we also have something known as beta which is our um which is our ratio of our distribution'),
        ('16:15', 'factors. So the heavy uh the heavy distribution factor divided by uh the light.'),
        ('16:22', "So as we can see and what you would assume is that as you're increasing the target purity uh your your uh n minimum"),
        ('16:30', 'number of stages is also going to increase. And then if uh you oxidize your serum you would also expect your minimum number of stages uh to decrease.'),
        ('16:43', 'And uh as a part of that your serium your serium containing uh'),
        ('16:52', 'compounds not compounds uh your mixtures uh your beta uh your distribution fraction ratio uh that pretty much tells'),
        ('17:02', 'you your uh ease of separation. So the larger the beta the easier it is to separate. So uh so serum and lanthinum'),
        ('17:11', 'after you had oxidized it your minimum number of stages is 1.2 and your beta increases expon exponentially.'),
        ('17:21', 'And now on to our third lab we have our cremecy recovery versus our stages. So the cremey equation is uh'),
        ('17:30', 'also used for scrubbers and is used for uh scrubbers and strippers as well. So the cremey equation is mainly focusing'),
        ('17:39', 'on just recovery of one specific element and uh we have our equation here for our'),
        ('17:46', 'n stages and we also have our extraction coefficient which is very important.'),
        ('17:52', 'So our extraction coefficient is uh the'),
        ('17:59', 'it describes the affinity of uh an element going into the organic. So what'),
        ('18:06', 'you would expect is that your heavier elements neodymium, praisemian and serium would have a higher uh'),
        ('18:15', 'extraction factor and want to go into the organic rather than lanthnum which is the lightest.'),
        ('18:23', 'So when we actually adjust our pH, we can see that our distribution uh very much changes. So we have very little uh'),
        ('18:32', 'distribution and your percent extracted is very small with that small of a pH uh independent of how many stages you have.'),
        ('18:40', 'And then as you increase your number of stages what you see is that your percent extracted increases. So neodymium is'),
        ('18:48', 'actually heavier than praisio and serium and lanthnum. So you would expect that to have the highest uh uh extraction'),
        ('18:56', "factor. And then also when you change the organic to aquous uh we'll see this drive even go further to where our"),
        ('19:04', "lanthnum ends up just uh being by itself on an island as it's uh as it has a very low affinity towards going into the"),
        ('19:12', 'organic with the organic phosphorus uh uh solvents.'),
        ('19:23', 'And now on to our maby for our stair steps. So uh mate Tilly is uh often used'),
        ('19:31', 'to uh show your to determine your uh composition of alternate of counterurren'),
        ('19:38', 'uh flows. So this also apply just how it applies for distillation. It also applies for'),
        ('19:47', "uh liquid liquid extraction as well but it's slightly different. So, similar to uh distillation, you still have your"),
        ('19:54', 'equilibrium line, which is uh which is our solid yellow line here. And'),
        ('20:03', 'then we have our operating line, which is the dark black line here. So, for this specific uh'),
        ('20:10', 'example, we can use uh any of the ones above. I just have neodymium selected at the moment. So as uh so we can adjust'),
        ('20:19', 'our number of stages, our organic to aquous, our feed, our extract and concentration as well as our pH.'),
        ('20:28', 'Uh but the biggest two uh that are worth sliding and adjusting is your pH and your organic to aquous.'),
        ('20:34', "So when you move the organic to aquous, you're moving the operating line."),
        ('20:41', "And then when you move the pH, you're moving your equilibrium line."),
        ('20:52', 'And then what we can also see is that uh when you change your number of stages, uh overall your number of stair steps is'),
        ('21:01', 'till going to be very similar as uh you can add you can pretty much have a pinch down here at the bottom.'),
        ('21:10', 'They can also show that uh neodymium is probably not the greatest example for that, but lanum might be a better example of'),
        ('21:23', 'where you could have a pinch there at the bottom.'),
        ('21:34', "Or maybe it was pretty dim. But yes, you can get a pinch there at the bottom. But when you're doing this sort of exercise, you already have your number of stages"),
        ('21:41', 'decided and mability is not uh is not your first choice of determining how many stages you need.'),
        ('21:50', "And then we have our uh extraction and our scrub cascade. I'm going to skip this top part and focus in more on the McCabe Ty diagram of the cascade."),
        ('22:02', 'So uh what we notice here uh which is I thought this was very interesting when'),
        ('22:09', 'uh learning about this is how uh both the extraction and the scrub sections are put together.'),
        ('22:18', 'So we have our equations up here and so forth for the extraction and the scrub.'),
        ('22:24', 'So uh similar to a normal Maby you have uh your operating line uh which is in black and then you have uh your equilibrium lines as well in uh yellow.'),
        ('22:37', 'So you start up with your stairs uh going up. So uh the overall design for this project is 20 stages, 10 for the'),
        ('22:45', "scrub, 10 for the extraction, which we'll see throughout. So uh"),
        ('22:52', "we'll start in uh the extraction. So we have our operating lines and our equilibrium lines. So we will steadily go up and then till we get to 10. And"),
        ('23:01', "then when we and then when we get to 10 we'll then go over and jump to uh"),
        ('23:10', 'the scrub section. Uh so from there we get a little bit of a pinch there at the top. And then from there we can get all'),
        ('23:17', 'the way down until we get to 20, which then works out perfectly to where we get to there. And then where our operating'),
        ('23:25', 'lines intersect is where we have our uh our feed line. So I thought this was something that was very interesting. Uh'),
        ('23:34', "it's a little difficult to kind of see with uh so many lines, but it's something that I thought was"),
        ('23:40', 'interesting, especially when considering uh jumping from the rectifying to the stripping section in distillation.'),
        ('23:49', "So, praisemium uh follows something that's very similar as well, where you're starting at uh the"),
        ('23:58', 'extraction and then going to the scrub as well.'),
        ('24:03', 'So, next up we have our process dynamics and controls. Uh, but first before we get into uh uh starting at the beginning'),
        ('24:11', "of our labs for the process dynamics and controls, I'd like to look down here at where we have our interactive PN ID to"),
        ('24:18', 'overall describe what everything is based off of.'),
        ('24:23', "So, uh, a PN ID, if you don't know, is a, uh,"),
        ('24:34', "is a piping and in instrumentation diagram. So, it's used throughout the industry to uh"),
        ('24:42', 'to show all of the equipment within uh, your piping networks and your tanks as well.'),
        ('24:48', 'So uh what we have shown here is this is what our full mixer settler uh uh unit operation looks like. So we have'),
        ('24:57', 'our feed coming in here into uh uh feed into uh the last stage of our extraction'),
        ('25:05', 'section and then from 11 to 12 is where we have our scrub section. So what we can kind of see is that our pH is'),
        ('25:14', "slightly varied between the two. So from 1.9 to 1.8 eight. What's actually monitoring our pH through here is uh something known as split range control."),
        ('25:24', "So uh for this we're using uh hydrochloric acid for our acid uh to decrease our pH and then we're using"),
        ('25:33', 'costic soda to increase our pH. So what split range control is uh specifically'),
        ('25:40', 'for this system is we have our pH probe pHic 2011. It should be connected to one of'),
        ('25:47', 'these. And that pH probe based off of that will then uh send a uh set point to'),
        ('25:56', 'uh your hydrochloric and well to your acid and your uh and to your costic line as to uh open.'),
        ('26:05', 'So you could potentially have one open uh all the way or closed and same thing.'),
        ('26:12', "So it's just using two different using one transmitter uh to control two different valves."),
        ('26:19', 'And then in addition to that we also have uh a cascade control. So we have'),
        ('26:26', 'our fresh solvent uh where we have which is being controlled by a control valve here which then links back uh to a'),
        ('26:35', 'controller that we have here AT 101. So what this is doing uh so this AT11 then'),
        ('26:42', 'goes to your AIC 101 which then sets uh your set point for FIC 101 for uh the'),
        ('26:50', 'operation of your valve. And then in addition to that uh you also have uh your flow transmitter of your feed which'),
        ('26:58', 'is also connected which can be used as well to uh adjust the control of that valve.'),
        ('27:07', "So uh we'll first uh start off with what this is going to look like at startup. So"),
        ('27:16', "what we will notice is uh specifically we're using praisemium which is our light and neodymium which is our heavy."),
        ('27:23', 'So what we would assume is that neodymium will uh come out through our loaded organic and that uh the praisio will come out through our rafinet.'),
        ('27:34', 'And uh also what we can assume based off of just uh uh where our feed zone is'),
        ('27:41', "also plus our fresh solvent coming in is that we're also going to get in a uh"),
        ('27:48', "we're going to have higher levels within uh our scrub section as well."),
        ('27:54', "So within these mixer settlers, we're going to have our uh two different phases. We're going to have our organic at the top and our aquous at the bottom."),
        ('28:03', "And eventually what we'll see is uh we'll see a big a lot more of a differentiation to where we'll see a"),
        ('28:10', "large amount of we'll see a larger distribution of praio comparatively to neodymium here in the rafinet. And then"),
        ('28:18', "we'll see a larger amount of neodymium compared to praio at the top for these living streams."),
        ('28:28', 'And uh we can then go'),
        ('28:34', 'uh back up to the top and look at uh our mixer settler hydraulics and stage efficiency.'),
        ('28:45', "So what we can expect is uh uh the main takeaway from this ex exact example is that we're going to have uh"),
        ('28:54', 'consistently larger uh levels within our mixer and settlers of the scrub section.'),
        ('29:01', "So we can change the mixer the mixer volume and the settler volume. But what we're always going to get is still uh"),
        ('29:08', 'the scrub section is going to have a higher volume than uh the feed section.'),
        ('29:15', 'And then we have our startup dynamics as well.'),
        ('29:20', 'So we have our uh purities that have been set down by our uh interactive PN ID.'),
        ('29:28', 'And then what we can see over over time for uh filling up it for starting up is'),
        ('29:38', 'uh so in our aquous we would assume'),
        ('29:47', 'uh are over time that our concentration would increase as we go from one stage to the next.'),
        ('29:58', 'And what we could also assume and we could assume the same thing for the organic uh profile for neodymium to where it'),
        ('30:05', "then steadily increases and then drops off at 20 as uh you're going to have a"),
        ('30:12', 'majority of neodymium there versus uh yeah they should be similar and uh from'),
        ('30:20', "starting up to then uh reaching steady state you'll notice uh your concentrations will increase uh further per stage."),
        ('30:30', 'And then next we have our step test process model and tuning rules. So this uses the'),
        ('30:40', "first order plus time delay and we're going to use this to uh model uh our P tuning."),
        ('30:49', "So, uh what we'll notice is as we uh"),
        ('30:59', "increase our step in S, we're going to see a larger drop off."),
        ('31:06', "And then when you increase your analyze delay, what you'll notice is your analyze delay plus your dead time will"),
        ('31:14', "increase. Your dead time isn't going to increase from increasing your analyze analyze your delay. It's only going to change from your step in S."),
        ('31:29', 'And then we have our frequency response and stability margins. So uh this uses uh the bode stability analysis. So the'),
        ('31:37', "bode stability analysis compares your uh your signal going in your uh the set point of your initial signal that you're"),
        ('31:46', 'putting into your controller and then seeing how it comes back the uh seeing how the frequency looks uh coming'),
        ('31:53', 'back through your loop. So uh when we look at how this uh affects uh our sliders then affect'),
        ('32:03', "our graphs here. So when we increase our loop gain, what we'll notice is the magnitude"),
        ('32:10', 'uh our mag our loop magnitude curve is going to shift up. So our gain margin is going to decrease.'),
        ('32:19', 'And then when we integrate when we uh decrease our integral time, our reset'),
        ('32:26', "time to i, what we'll notice is that the uh phase will drop."),
        ('32:34', "So we'll get a low a uh lower degree and then when we increase our analyzer"),
        ('32:42', "delay we'll notice that the phase is going to plunge even uh even sooner than before."),
        ('33:00', 'Yep. So as we can see it uh decreases earlier.'),
        ('33:05', 'So uh the bode stability analysis and the first order uh plus time delay are'),
        ('33:11', 'very commonly used uh to look at stability of your process as well. So these are very important and uh helpful to monitor.'),
        ('33:22', 'And then we have our disturbance.'),
        ('33:27', "So I'm going to mainly focus on just uh the control and what the effect is going to"),
        ('33:34', 'have. So uh technically we can also adj uh adjust our controller mode throughout. So when you increase your'),
        ('33:42', "loop gain uh you're going to have faster or smaller peaks but you're going to overshoot and oscillate and and you want to avoid oscilly behavior. when you"),
        ('33:50', "decrease your integral time, you're going to remove your offset sooner, but you're going to have more oscillations, which you don't necessarily want. So,"),
        ('33:58', "there's a nice uh sweet spot that you want to find there. You have your analyzer decay. So, as you increase that, uh the controller reacts later,"),
        ('34:08', "which is not great. So, that means bigger peaks and it's less stable."),
        ('34:13', 'and then uh lowering your solvent flow limit, your valve hits its limit sooner, hits its limit sooner and your valve uh'),
        ('34:21', "in the loop of it may not recover. So, it's not suitable for uh the best control."),
        ('34:29', "And then if you increase your pH uh 2011 loop gain, uh that's faster correction of the extraction pH as well."),
        ('34:40', "Uh but now what I'd like to focus on a little bit more after our interactive PN ID is uh looking a little bit more into the cascade and the split range control."),
        ('34:50', 'So the cascade so if you look our cascade uh is very much required for'),
        ('34:57', 'this system I think. So it uh when uh Opus 5.5 made the original iteration, it'),
        ('35:04', "left out it did not include uh cascade control or split range control. And as we're adjusting for pH, I thought uh"),
        ('35:12', 'split range control would be uh would be required and would allow for the greatest of control of the process. And'),
        ('35:21', 'then cascade control I thought uh would be useful for also controlling your flows as well.'),
        ('35:28', 'and uh as it can respond very quickly when a single loop can get disrupted pretty'),
        ('35:36', 'quickly. So kind of what we can see across so your inner loop in the first 5 minutes. So you can see the cascade'),
        ('35:44', 'pretty much responds initi in uh responds immediately and your and the single loop uh does not throughout.'),
        ('35:55', 'And then what we can see is that uh our cascade is steady throughout and'),
        ('36:03', 'then over it takes many hours for uh the single loop to respond. So when'),
        ('36:11', "you're needing faster controls, cascade is the choice for uh for this exact design versus single loop. Uh you're"),
        ('36:18', 'going to use a lot lose a lot of valuable production time uh throughout with using single loop.'),
        ('36:25', 'And then this I thought was very interesting is uh showing the different uh you can looking look at the different'),
        ('36:33', 'disturbances and see how this will then change uh uh the positions of the acid'),
        ('36:39', "valves. So when you're below 50% uh your acid valve will open and when you're"),
        ('36:45', 'above 50% the uh the costic valve will open. So, if we go'),
        ('36:53', "from feed acidity uh minus 80% and it's needing acid, what we see is that it's"),
        ('37:00', "going to start at 64% and it's going to end at 44%. So, it's going to the costic valve will start open and it will end closed with the acid valve open."),
        ('37:13', 'And we can do the same thing with scrub flow at minus 20. So the'),
        ('37:20', 'entire time uh our costic valve was remained open.'),
        ('37:26', 'So kind of uh the biggest takeaways I have from this was I got to learn a lot more about AI. This was something I got'),
        ('37:33', "to play around with. I'd always been interested within uh uh rare earth uh working in the"),
        ('37:40', 'aluminina manufacturing and this was something I kind of got a choice. uh I got the privilege to work on and learn'),
        ('37:48', "more on what I'd like to learn next is more about the cracking and the leeching and then also the purification as well."),
        ('37:55', "So, that's something I'd like to focus on next."),
    ]
    return TRANSCRIPT, VIDEO_URL


@app.cell(hide_code=True)
def _(PAGES, TRANSCRIPT, VIDEO_URL, mo, nav):
    mo.stop(nav.value != PAGES[6])
    if VIDEO_URL:
        _vid = VIDEO_URL.split("v=")[-1].split("&")[0]
        _video = mo.vstack([
            mo.md(f"**Watch on YouTube:** [{VIDEO_URL}]({VIDEO_URL})"),
            mo.Html(
                f'<div style="position:relative;width:100%;max-width:960px;aspect-ratio:16/9">'
                f'<iframe src="https://www.youtube-nocookie.com/embed/{_vid}" title="Video presentation" '
                f'style="position:absolute;inset:0;width:100%;height:100%;border:0" '
                f'allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen" '
                f'allowfullscreen></iframe></div>'
            ),
        ])
    else:
        _video = mo.callout(mo.md("**The YouTube link will be added here.**"), kind="info")
    _rows = "\n".join(f"| {_t} | {_x} |" for _t, _x in TRANSCRIPT)
    mo.vstack([
        mo.md(
            "## 7 · Video Presentation\n"
            "The recorded presentation of this project and its transcript.\n\n"
            "### 7.1 · Video"
        ),
        _video,
        mo.md(
            "### 7.2 · Transcript\n"
            "This is the **verbatim YouTube auto-generated transcript** of the presentation. It has not been edited, so "
            "the misspellings and filler words (for example \"uh\") are YouTube's automatic captions, not corrections. "
            "Times are the start of each caption line (minutes:seconds).\n\n"
            "| Time | Transcript |\n|---|---|\n" + _rows
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
