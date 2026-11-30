# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "numpy", "matplotlib"]
# ///
import marimo

__generated_with = "0.0.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False})
    return mo, np, plt


@app.cell
def _(np):
    EL = ["La", "Ce", "Pr", "Nd", "Sm", "Y"]
    # log10 extractability relative to Nd at equal pH and C.
    # La/Ce/Pr/Nd from PC88A separation factors (Ce/La 4, Pr/Ce 2, Nd/Pr 1.5).
    # Sm and Y use TEACHING ESTIMATES (Sm/Nd = 7, Y/Sm = 40): replace with cited data.
    IDX = {"La": -1.0792, "Ce": -0.4771, "Pr": -0.1761, "Nd": 0.0, "Sm": 0.8451, "Y": 2.4472}
    COL = {"La": "#1f77b4", "Ce": "#ff7f0e", "Pr": "#2ca02c", "Nd": "#9467bd", "Sm": "#d62728", "Y": "#8c564b"}
    CE4_BOOST = 4.0  # illustrative log D shift when Ce is oxidised to Ce(IV)

    # (lighter, heavier): S, W, pH_ext, pH_scrub, nExt, nScr
    PAIRS = {
        "Pr|Nd": ("Pr", "Nd", 2.9, 0.45, 1.9, 1.8, 10, 10),
        "La|Ce": ("La", "Ce", 2.9, 0.55, 2.2, 2.0, 4, 4),
        "Ce|Pr": ("Ce", "Pr", 2.9, 0.55, 2.0, 1.9, 8, 8),
        "La|Nd": ("La", "Nd", 2.9, 0.75, 2.2, 1.9, 4, 4),
        "Nd|Sm": ("Nd", "Sm", 2.9, 1.4, 1.9, 1.7, 3, 3),
        "Sm|Y": ("Sm", "Y", 2.9, 0.95, 1.6, 1.1, 3, 3),
    }


    # ---------------------------------------------------------------- chemistry
    def logD(el, pH, C=0.5, ce4=False):
        v = IDX[el] + 3.0 * (np.asarray(pH, float) - 2.0) + 3.0 * np.log10(C / 0.5)
        if ce4 and el == "Ce":
            v = v + CE4_BOOST
        return v


    def Dval(el, pH, C=0.5, ce4=False):
        return 10.0 ** np.clip(logD(el, pH, C, ce4), -12, 12)


    def pH50(el, C=0.5, ce4=False):
        return 2.0 - (IDX[el] + (CE4_BOOST if (ce4 and el == "Ce") else 0.0)) / 3.0 - np.log10(C / 0.5)


    def pct_extracted(D, OA=1.0):
        E = D * OA
        return 100.0 * E / (1.0 + E)


    # ------------------------------------------------------------ stage theory
    def kremser(E, N):
        """Fraction of metal left in the raffinate, counter-current, constant E."""
        if abs(E - 1.0) < 1e-9:
            return 1.0 / (N + 1)
        if E > 1.0:
            lg = (N + 1) * np.log(E)
            if lg > 600:
                return float(np.exp(np.log(E - 1.0) - lg))
            return (E - 1.0) / (np.exp(lg) - 1.0)
        return (E - 1.0) / (E ** (N + 1) - 1.0)


    def nmin(beta):
        return np.log(999.0 ** 2) / np.log(beta)


    def mt_march(xR, D, Q, OA, N):
        x, yp, steps = xR, 0.0, []
        for _ in range(N):
            y = D * x / (1.0 + D * x / Q)
            xn = x + OA * (y - yp)
            steps.append((x, y, xn))
            yp, x = y, xn
        return x, yp, steps


    def mt_solve(D, Q, xF, OA, N):
        lo, hi = 0.0, xF
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mt_march(mid, D, Q, OA, N)[0] > xF:
                hi = mid
            else:
                lo = mid
        xR = 0.5 * (lo + hi)
        _, yN, steps = mt_march(xR, D, Q, OA, N)
        return dict(xR=xR, recovery=(xF - xR) / xF, loading=yN / Q, steps=steps)


    def mt_stages_for(D, Q, xF, OA, target=0.99):
        for N in range(1, 61):
            if mt_solve(D, Q, xF, OA, N)["recovery"] >= target:
                return N
        return None


    # ------------------------------------------------------- steady cascade
    def stage_D(el, pHe, pHs, nE, nS, C=0.5, ce4=False):
        de, ds = float(Dval(el, pHe, C, ce4)), float(Dval(el, pHs, C, ce4))
        return np.array([de] * nE + [ds] * nS)


    def cascade_element(Dn, f, S, W, F, cF):
        """Steady tridiagonal balance for one element (x = aqueous mol/L per stage)."""
        N = len(Dn)
        L = np.array([W + F if n <= f else W for n in range(1, N + 1)], float)
        A = np.zeros((N, N))
        b = np.zeros(N)
        for i in range(N):
            A[i, i] = -(S * Dn[i] + L[i])
            if i > 0:
                A[i, i - 1] = S * Dn[i - 1]
            if i < N - 1:
                A[i, i + 1] = L[i + 1]
            if i + 1 == f:
                b[i] = -F * cF
        x = np.maximum(np.linalg.solve(A, b), 0.0)
        y = Dn * x
        return dict(x=x, y=y, R=(W + F) * x[0], P=S * y[-1])


    def cascade_pair(light, heavy, S, W, pHe, pHs, nE, nS, C=0.5, F=1.0, cF=0.05, ce4=False):
        res = {}
        for el in (light, heavy):
            res[el] = cascade_element(stage_D(el, pHe, pHs, nE, nS, C, ce4), nE, S, W, F, cF)
        Q = C / 6.0
        loading = (res[light]["y"] + res[heavy]["y"]).max() / Q
        a, h = res[light], res[heavy]
        out = dict(
            res=res, loading=loading, valid=loading <= 1.0,
            purity_h=h["P"] / (h["P"] + a["P"]), purity_l=a["R"] / (a["R"] + h["R"]),
            rec_h=h["P"] / (h["P"] + h["R"]), rec_l=a["R"] / (a["R"] + a["P"]),
            closure=max(abs(r["R"] + r["P"] - F * cF) / (F * cF) for r in res.values()),
        )
        return out


    # ------------------------------------------------------ dynamic cascade
    def dyn_AB(Dn, f, S, W, F, cF, Vmix, Vset, tau, S0, W0, F0):
        """Linear ODE dz/dt = A z + b. States per stage: [xm, ym, xs, ys]; tau in min."""
        N = len(Dn)
        A = np.zeros((4 * N, 4 * N))
        b = np.zeros(4 * N)
        for i in range(N):
            n = i + 1
            L0 = W0 + F0 if n <= f else W0
            Q0 = S0 + L0
            Vam, Vom = Vmix * L0 / Q0, Vmix * S0 / Q0
            Vas, Vos = Vset * L0 / Q0, Vset * S0 / Q0
            L = W + F if n <= f else W
            Lp = (W + F if n + 1 <= f else W) if n < N else 0.0
            k = 4 * i
            A[k, k] = -(L / Vam + Vom * Dn[i] / (Vam * tau))
            A[k, k + 1] = Vom / (Vam * tau)
            if n < N:
                A[k, k + 6] = Lp / Vam
            if n == f:
                b[k] = F * cF / Vam
            A[k + 1, k] = Dn[i] / tau
            A[k + 1, k + 1] = -(S / Vom + 1.0 / tau)
            if n > 1:
                A[k + 1, k - 1] = S / Vom
            A[k + 2, k] = L / Vas
            A[k + 2, k + 2] = -L / Vas
            A[k + 3, k + 1] = S / Vos
            A[k + 3, k + 3] = -S / Vos
        return A, b


    def dyn_steady(Dn, f, S, W, F, cF, Vmix, Vset, tau, S0, W0, F0):
        A, b = dyn_AB(Dn, f, S, W, F, cF, Vmix, Vset, tau, S0, W0, F0)
        return np.linalg.solve(-A, b)


    def dyn_step(z, A, b, dt):
        n = len(z)
        return np.linalg.solve(np.eye(n) - dt * A, z + dt * b)


    def prod_flows(z, N, S, W, F):
        return (W + F) * z[2], S * z[4 * (N - 1) + 3]  # raffinate, extract molar flow of one element


    def residence(nE, nS, S, W, F, Vmix, Vset, tau_s):
        out = {}
        tau = tau_s / 60.0
        for name, L in (("ext", W + F), ("scr", W)):
            Q = S + L
            tm, ts = Vmix / Q, Vset / Q
            out[name] = dict(Q=Q, tau_mix=tm, tau_set=ts, eta=tm / (tm + tau), OA=S / L)
        N = nE + nS
        out["liquid"] = N * (Vmix + Vset)
        out["transit_h"] = (nE * (out["ext"]["tau_mix"] + out["ext"]["tau_set"]) +
                            nS * (out["scr"]["tau_mix"] + out["scr"]["tau_set"])) / 60.0
        out["holdup_over_feed_h"] = N * (Vmix + Vset) / F / 60.0
        return out


    class Plant:
        """Everything needed to run dynamic cases for one pair."""

        def __init__(self, pair, S, W, pHe, pHs, nE, nS, C=0.5, F=1.0, cF=0.05,
                     Vmix=8.0, Vset=40.0, tau_s=12.0, ce4=False):
            self.light, self.heavy = pair
            self.S0, self.W0, self.F0, self.cF0 = S, W, F, cF
            self.pHe, self.pHs, self.nE, self.nS = pHe, pHs, nE, nS
            self.C, self.Vmix, self.Vset, self.tau = C, Vmix, Vset, tau_s / 60.0
            self.ce4, self.N = ce4, nE + nS

        def _D(self, el, dpH=0.0):
            return stage_D(el, self.pHe + dpH, self.pHs, self.nE, self.nS, self.C, self.ce4)

        def _AB(self, el, S, W, F, cF, dpH=0.0):
            return dyn_AB(self._D(el, dpH), self.nE, S, W, F, cF, self.Vmix, self.Vset,
                          self.tau, self.S0, self.W0, self.F0)

        def steady(self, S=None, W=None, F=None, cfac=None, dpH=0.0):
            S = self.S0 if S is None else S
            W = self.W0 if W is None else W
            F = self.F0 if F is None else F
            cfac = cfac or {self.light: 1.0, self.heavy: 1.0}
            zs = {}
            for el in (self.light, self.heavy):
                A, b = self._AB(el, S, W, F, self.cF0 * cfac[el], dpH)
                zs[el] = np.linalg.solve(-A, b)
            return zs

        def outputs(self, zs, S, W, F):
            r = {el: prod_flows(zs[el], self.N, S, W, F) for el in zs}
            a, h = self.light, self.heavy
            Rl, Pl = r[a]
            Rh, Ph = r[h]
            return dict(
                pur_h=Ph / (Ph + Pl) if Ph + Pl > 0 else np.nan,
                pur_l=Rl / (Rl + Rh) if Rl + Rh > 0 else np.nan,
                P_tot=Ph + Pl, R_tot=Rl + Rh,
                m=Rh / (Rh + Rl) if Rh + Rl > 0 else np.nan,  # heavy share in raffinate
            )

        def startup(self, T_h=36.0):
            T = T_h * 60.0
            dt = max(1.0, T / 900.0)
            ss = self.outputs(self.steady(), self.S0, self.W0, self.F0)
            mats = {el: self._AB(el, self.S0, self.W0, self.F0, self.cF0) for el in (self.light, self.heavy)}
            inv = {el: np.linalg.inv(np.eye(4 * self.N) - dt * mats[el][0]) for el in mats}
            zs = {el: np.zeros(4 * self.N) for el in mats}
            t, ph, pl = [0.0], [np.nan], [np.nan]
            for _ in range(int(round(T / dt))):
                zs = {el: inv[el] @ (zs[el] + dt * mats[el][1]) for el in zs}
                o = self.outputs(zs, self.S0, self.W0, self.F0)
                ok = o["P_tot"] >= 0.05 * ss["P_tot"] and o["R_tot"] >= 0.05 * ss["R_tot"]
                t.append(t[-1] + dt)
                ph.append(o["pur_h"] if ok else np.nan)
                pl.append(o["pur_l"] if ok else np.nan)
            t, ph, pl = np.array(t) / 60.0, np.array(ph), np.array(pl)
            bad = ~(np.abs(ph - ss["pur_h"]) <= 0.01) | ~(np.abs(pl - ss["pur_l"]) <= 0.01)
            if bad[-1]:
                settle = None
            elif bad.any():
                settle = t[np.where(bad)[0].max()] + dt / 60.0
            else:
                settle = 0.0
            return dict(t=t, pur_h=ph, pur_l=pl, steady=ss, settle_h=settle)

        DIST = {
            "Feed flow +20%": dict(F=1.2),
            "Feed composition (heavy x1.2, light x0.8)": dict(comp=True),
            "Extraction pH -0.05": dict(dpH=-0.05),
            "Scrub flow -20%": dict(W=0.8),
        }

        def _dist_args(self, name):
            d = self.DIST[name]
            cfac = {self.light: 0.8, self.heavy: 1.2} if d.get("comp") else None
            return dict(F=self.F0 * d.get("F", 1.0), W=self.W0 * d.get("W", 1.0),
                        cfac=cfac, dpH=d.get("dpH", 0.0))

        def process_gain(self):
            S0 = self.S0
            mp = self.outputs(self.steady(S=1.05 * S0), 1.05 * S0, self.W0, self.F0)["m"]
            mm = self.outputs(self.steady(S=0.95 * S0), 0.95 * S0, self.W0, self.F0)["m"]
            return (mp - mm) / (0.1 * S0)

        def disturbance_run(self, name, closed, T_h=24.0, LG=2.0, Ti=120.0, delay=10.0, dt=3.0):
            da = self._dist_args(name)
            z0 = self.steady()
            m_sp = self.outputs(z0, self.S0, self.W0, self.F0)["m"]
            Kc = LG / abs(self.process_gain())
            cfac = da["cfac"] or {self.light: 1.0, self.heavy: 1.0}
            W, F = da["W"], da["F"]
            zs = {el: z0[el].copy() for el in z0}
            n_d = int(round(delay / dt))
            lo, hi = 0.5 * self.S0, 1.5 * self.S0
            I, S = 0.0, self.S0
            t, m, Sh = [], [], []
            for k in range(int(round(T_h * 60.0 / dt)) + 1):
                o = self.outputs(zs, S, W, F)
                t.append(k * dt / 60.0); m.append(o["m"]); Sh.append(S)
                if closed:
                    meas = m[k - n_d] if k - n_d >= 0 else m_sp
                    e = meas - m_sp
                    It = I + e * dt
                    u = self.S0 + Kc * (e + It / Ti)
                    if u > hi:
                        u = hi
                        I = It if e < 0 else I
                    elif u < lo:
                        u = lo
                        I = It if e > 0 else I
                    else:
                        I = It
                    S = u
                for el in zs:
                    A, b = self._AB(el, S, W, F, self.cF0 * cfac[el], da["dpH"])
                    zs[el] = dyn_step(zs[el], A, b, dt)
            t, m, Sh = np.array(t), np.array(m), np.array(Sh)
            dev = (m - m_sp) * 100.0
            bad = np.abs(dev) > 1.0
            back = None if bad[-1] else (t[np.where(bad)[0].max()] + dt / 60.0 if bad.any() else 0.0)
            return dict(t=t, m=m, S=Sh, m_sp=m_sp, dev=dev, peak=np.abs(dev).max(), end=dev[-1],
                        back=back, Kc=Kc, lim_frac=float(np.mean((Sh >= hi - 1e-9) | (Sh <= lo + 1e-9))))
    return (EL, IDX, COL, PAIRS, CE4_BOOST, logD, Dval, pH50, pct_extracted, kremser, nmin, mt_solve, mt_stages_for, stage_D, cascade_pair, Plant, residence,)


@app.cell
def _(mo):
    mo.md("""
    # Rare Earth Separation Lab: interactive page
    Move any slider and every chart below updates. The conditions below apply to sections 1 to 4 and to the
    extractant concentration and Ce(IV) switch in sections 5 and 6. *Sm/Nd, Y/Sm, the Ce(IV) boost, the
    mass-transfer time constant, equipment volumes and controller limits are teaching assumptions.*
    """)
    return


@app.cell
def _(mo):
    C_s = mo.ui.slider(0.1, 1.5, step=0.05, value=0.5, label="Extractant C (mol/L)", show_value=True)
    pH_s = mo.ui.slider(0.0, 4.0, step=0.05, value=2.3, label="Equilibrium pH", show_value=True)
    OA_s = mo.ui.slider(0.2, 5.0, step=0.1, value=1.0, label="Organic/aqueous O/A", show_value=True)
    ce4_s = mo.ui.switch(label="Ce(IV) oxidation (illustrative)")
    mo.hstack([mo.vstack([C_s, pH_s]), mo.vstack([OA_s, ce4_s])], justify="start", gap=3)
    return C_s, OA_s, ce4_s, pH_s


@app.cell
def _(mo):
    mo.md("## 1. Extraction against pH (one contact)")
    return


@app.cell
def _(C_s, COL, Dval, EL, OA_s, ce4_s, mo, np, pH50, pH_s, pct_extracted, plt):
    _pH = np.linspace(0, 4, 201)
    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    for _el in EL:
        _ax.plot(_pH, pct_extracted(Dval(_el, _pH, C_s.value, ce4_s.value), OA_s.value), color=COL[_el], lw=2, label=_el)
    _ax.axvline(pH_s.value, color="gray", ls="--", lw=1)
    _ax.set_xlabel("Equilibrium pH"); _ax.set_ylabel("% extracted in one stage"); _ax.set_ylim(0, 100)
    _ax.legend(ncol=6, loc="lower right", fontsize=8)
    _tiles = [mo.stat(f"{pH50(_e, C_s.value, ce4_s.value):.2f}", label=_e,
                      caption=f"D = {float(Dval(_e, pH_s.value, C_s.value, ce4_s.value)):.3g} at pH {pH_s.value:.2f}",
                      bordered=True) for _e in EL]
    mo.vstack([mo.md("Tile value is **pH50** (where D = 1) and the caption is D at the chosen pH."),
               mo.hstack(_tiles, wrap=True), _fig])
    return


@app.cell
def _(mo):
    mo.md("## 2. Separation factors and minimum stages")
    return


@app.cell
def _(C_s, COL, IDX, EL, ce4_s, mo, nmin, np, plt):
    _ix = {e: IDX[e] + (4.0 if (ce4_s.value and e == "Ce") else 0.0) for e in EL}
    _order = sorted(EL, key=lambda e: _ix[e])
    _rows = []
    for _a, _b in zip(_order[:-1], _order[1:]):
        _rows.append((f"{_b}/{_a}", 10 ** (_ix[_b] - _ix[_a]), _b))
    _fig, _ax = plt.subplots(figsize=(7.5, 3.2))
    _ax.barh([r[0] for r in _rows], [r[1] for r in _rows], color=[COL[r[2]] for r in _rows])
    _ax.set_xscale("log"); _ax.set_xlim(1, 150); _ax.set_xlabel("Separation factor beta (log scale)")
    for _i, _r in enumerate(_rows):
        _ax.text(_r[1] * 1.05, _i, f"{_r[1]:.2f}", va="center", fontsize=8)
    _txt = "\n".join(f"- {r[0]}: beta = {r[1]:.2f}, N_min = {int(np.ceil(nmin(max(r[1], 1.0001))))} stages" for r in _rows)
    mo.vstack([_fig, mo.md("Minimum stages for 99.9% purity at both ends (Fenske, total reflux; a lower bound):\n\n" + _txt)])
    return


@app.cell
def _(mo):
    mo.md("## 3. Counter-current recovery (Kremser)")
    return


@app.cell
def _(mo):
    N_s = mo.ui.slider(1, 20, step=1, value=5, label="Stages N", show_value=True)
    N_s
    return (N_s,)


@app.cell
def _(C_s, COL, Dval, EL, N_s, OA_s, ce4_s, kremser, mo, pH_s, plt):
    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    _Ns = list(range(1, 21)); _tiles = []
    for _el in EL:
        _E = float(Dval(_el, pH_s.value, C_s.value, ce4_s.value)) * OA_s.value
        _ax.plot(_Ns, [100 * (1 - kremser(_E, n)) for n in _Ns], color=COL[_el], lw=2, label=_el)
        _rec = 100 * (1 - kremser(_E, N_s.value))
        _cap = f"E = {_E:.3g}" + (f", ceiling {100 * _E:.0f}%" if _E < 1 else "")
        _tiles.append(mo.stat(f"{_rec:.1f}%", label=_el, caption=_cap, bordered=True))
    _ax.axvline(N_s.value, color="gray", ls="--", lw=1)
    _ax.set_xlabel("Number of stages"); _ax.set_ylabel("Recovery to solvent (%)"); _ax.set_ylim(0, 101)
    _ax.legend(ncol=6, loc="lower right", fontsize=8)
    mo.vstack([mo.hstack(_tiles, wrap=True), _fig,
               mo.md("If E < 1 the recovery cannot exceed E x 100% however many stages you add.")])
    return


@app.cell
def _(mo):
    mo.md("## 4. McCabe-Thiele")
    return


@app.cell
def _(EL, mo):
    el4_s = mo.ui.dropdown(EL, value="Nd", label="Element")
    xF_s = mo.ui.slider(1, 250, step=1, value=40, label="Feed (mmol/L)", show_value=True)
    N4_s = mo.ui.slider(1, 12, step=1, value=2, label="Stages", show_value=True)
    mo.hstack([el4_s, xF_s, N4_s], justify="start", gap=2)
    return N4_s, el4_s, xF_s


@app.cell
def _(C_s, Dval, N4_s, OA_s, ce4_s, el4_s, mo, mt_solve, mt_stages_for, np, pH_s, plt, xF_s):
    _D = float(Dval(el4_s.value, pH_s.value, C_s.value, ce4_s.value))
    _Q = C_s.value / 6.0 * 1000.0
    _r = mt_solve(_D, _Q, float(xF_s.value), OA_s.value, N4_s.value)
    _x = np.linspace(0, xF_s.value * 1.05, 300)
    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _ax.plot(_x, _D * _x / (1 + _D * _x / _Q), color="#1f77b4", lw=2, label="Equilibrium")
    _ax.plot([_r["xR"], xF_s.value], [0, (xF_s.value - _r["xR"]) / OA_s.value], color="#d62728", lw=2, label="Operating line")
    _px, _py = _r["xR"], 0.0
    for _x1, _y1, _xn in _r["steps"]:
        _ax.plot([_x1, _x1], [_py, _y1], color="k", lw=1)
        _ax.plot([_x1, _xn], [_y1, _y1], color="k", lw=1)
        _py = _y1
    if _Q < (xF_s.value - _r["xR"]) / OA_s.value * 1.3:
        _ax.axhline(_Q, color="gray", ls=":", label="Organic capacity Q")
    _ax.set_xlabel("Aqueous (mmol/L)"); _ax.set_ylabel("Organic (mmol/L)"); _ax.legend(fontsize=8)
    _n99 = mt_stages_for(_D, _Q, float(xF_s.value), OA_s.value)
    mo.vstack([mo.hstack([
        mo.stat(f"{_r['xR']:.4g}", label="Raffinate (mmol/L)", bordered=True),
        mo.stat(f"{100 * _r['recovery']:.2f}%", label="Recovery", bordered=True),
        mo.stat(f"{100 * _r['loading']:.1f}%", label="Loading", caption=f"capacity {_Q:.1f} mmol/L", bordered=True),
        mo.stat(str(_n99) if _n99 else ">60", label="Stages for 99%", bordered=True)], wrap=True), _fig])
    return


@app.cell
def _(mo):
    mo.md("## 5. Extraction and scrub cascade")
    return


@app.cell
def _(PAIRS, mo):
    pair_s = mo.ui.dropdown(list(PAIRS), value="Pr|Nd", label="Pair (lighter|heavier)")
    pair_s
    return (pair_s,)


@app.cell
def _(PAIRS, mo, pair_s):
    # Sliders are rebuilt when the pair changes, which also restores that pair's defaults.
    _p = PAIRS[pair_s.value]
    nE_s = mo.ui.slider(1, 30, step=1, value=_p[6], label="Extraction stages", show_value=True)
    nS_s = mo.ui.slider(1, 30, step=1, value=_p[7], label="Scrub stages", show_value=True)
    S_s = mo.ui.slider(0.2, 4.0, step=0.05, value=_p[2], label="Solvent flow S", show_value=True)
    W_s = mo.ui.slider(0.05, 1.5, step=0.05, value=_p[3], label="Scrub flow W", show_value=True)
    pHe_s = mo.ui.slider(0.5, 3.5, step=0.05, value=_p[4], label="Extraction pH", show_value=True)
    pHs_s = mo.ui.slider(0.2, 3.5, step=0.05, value=_p[5], label="Scrub pH", show_value=True)
    mo.hstack([mo.vstack([nE_s, nS_s, S_s]), mo.vstack([W_s, pHe_s, pHs_s])], justify="start", gap=3)
    return S_s, W_s, nE_s, nS_s, pHe_s, pHs_s


@app.cell
def _(C_s, COL, PAIRS, S_s, W_s, ce4_s, cascade_pair, mo, nE_s, nS_s, np, pHe_s, pHs_s, pair_s, plt):
    _l, _h = PAIRS[pair_s.value][:2]
    _cas = cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, nE_s.value, nS_s.value, C_s.value, ce4=ce4_s.value)
    _N = nE_s.value + nS_s.value
    if not _cas["valid"]:
        _out = mo.callout(mo.md(f"The solvent would need to hold **{100 * _cas['loading']:.0f}%** of its capacity, so the "
                                "constant-D model does not apply. Raise the solvent flow."), kind="warn")
    else:
        _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        _st = np.arange(1, _N + 1)
        for _el in (_l, _h):
            _a1.semilogy(_st, np.maximum(_cas["res"][_el]["x"], 1e-12) * 1000, color=COL[_el], marker="o", ms=3, label=_el + " aqueous")
            _a1.semilogy(_st, np.maximum(_cas["res"][_el]["y"], 1e-12) * 1000, color=COL[_el], ls="--", label=_el + " organic")
        _a1.axvspan(nE_s.value + 0.5, _N + 0.5, color="gray", alpha=0.12)
        _a1.axvline(nE_s.value, color="k", lw=1); _a1.text(nE_s.value, _a1.get_ylim()[1], " feed", va="top", fontsize=8)
        _a1.set_xlabel("Stage (solvent in at 1, scrub in at N; shaded = scrub zone)"); _a1.set_ylabel("mmol/L"); _a1.legend(fontsize=7)
        _ns = range(2, 31)
        _a2.plot(list(_ns), [100 * cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, n, nS_s.value, C_s.value, ce4=ce4_s.value)["purity_h"]
                             if cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, n, nS_s.value, C_s.value, ce4=ce4_s.value)["valid"] else np.nan for n in _ns],
                 color=COL[_h], label=f"{_h} in extract (vary extraction stages)")
        _a2.plot(list(_ns), [100 * cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, nE_s.value, n, C_s.value, ce4=ce4_s.value)["purity_l"]
                             if cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, nE_s.value, n, C_s.value, ce4=ce4_s.value)["valid"] else np.nan for n in _ns],
                 color=COL[_l], label=f"{_l} in raffinate (vary scrub stages)")
        _a2.set_xlabel("Stages in that section"); _a2.set_ylabel("Purity (%)"); _a2.legend(fontsize=7)
        _fig.tight_layout()
        _hint = ("If the heavier element is escaping to the raffinate, raise extraction pH, solvent flow or extraction stages. "
                 "If the lighter element is carried into the extract, lower scrub pH, raise scrub flow or add scrub stages.")
        _out = mo.vstack([mo.hstack([
            mo.stat(f"{100 * _cas['purity_h']:.2f}%", label=f"{_h} purity in extract", bordered=True),
            mo.stat(f"{100 * _cas['purity_l']:.2f}%", label=f"{_l} purity in raffinate", bordered=True),
            mo.stat(f"{100 * _cas['rec_h']:.2f}%", label=f"{_h} recovery", bordered=True),
            mo.stat(f"{100 * _cas['rec_l']:.2f}%", label=f"{_l} recovery", bordered=True),
            mo.stat(f"{100 * _cas['loading']:.1f}%", label="Peak solvent loading", bordered=True)], wrap=True),
            _fig, mo.md(_hint)])
    _out
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Dynamics and control
    Uses the pair, flows, pH and stage counts from section 5. Flows are in L/min with feed F as set below.
    """)
    return


@app.cell
def _(mo):
    F_s = mo.ui.slider(0.2, 10.0, step=0.1, value=1.0, label="Feed flow F (L/min)", show_value=True)
    Vm_s = mo.ui.slider(1, 40, step=1, value=8, label="Mixer volume (L)", show_value=True)
    Vs_s = mo.ui.slider(2, 200, step=2, value=40, label="Settler volume (L)", show_value=True)
    tau_s = mo.ui.slider(2, 120, step=1, value=12, label="Mass-transfer time constant (s)", show_value=True)
    mo.hstack([mo.vstack([F_s, Vm_s]), mo.vstack([Vs_s, tau_s])], justify="start", gap=3)
    return F_s, Vm_s, Vs_s, tau_s


@app.cell
def _(F_s, S_s, Vm_s, Vs_s, W_s, mo, nE_s, nS_s, plt, residence, tau_s, np):
    _r = residence(nE_s.value, nS_s.value, S_s.value, W_s.value, F_s.value, Vm_s.value, Vs_s.value, tau_s.value)
    _N = nE_s.value + nS_s.value
    _zone = lambda n: _r["ext"] if n <= nE_s.value else _r["scr"]
    _tm = [_zone(n)["tau_mix"] for n in range(1, _N + 1)]
    _ts = [_zone(n)["tau_set"] for n in range(1, _N + 1)]
    _fig, _ax = plt.subplots(figsize=(7.5, 3.4))
    _x = np.arange(1, _N + 1)
    _ax.bar(_x, _tm, color="#4c78a8", label="Mixer")
    _ax.bar(_x, _ts, bottom=np.array(_tm) + 0.15, color="#f58518", label="Settler")
    _ax.axvspan(nE_s.value + 0.5, _N + 0.5, color="gray", alpha=0.12)
    _ax.set_xlabel("Stage (shaded = scrub zone)"); _ax.set_ylabel("Residence time (min)"); _ax.legend(fontsize=8)
    _warn = []
    for _k, _nm in (("ext", "extraction"), ("scr", "scrub")):
        _oa = _r[_k]["OA"]
        if _oa > 3 or _oa < 1 / 3:
            _warn.append(f"Mixer O/A is {_oa:.1f} in the {_nm} zone. A mixer O/A near 1:1 gives the best mixing and the most stable "
                         "dispersion, so plants add internal recycle of one phase to hold it there. This model has no recycle.")
    mo.vstack([mo.hstack([
        mo.stat(f"{_r['ext']['tau_mix']:.2f} / {_r['ext']['tau_set']:.1f}", label="Extraction zone mixer / settler (min)",
                caption=f"eta {100 * _r['ext']['eta']:.0f}%, flow {_r['ext']['Q']:.2f} L/min", bordered=True),
        mo.stat(f"{_r['scr']['tau_mix']:.2f} / {_r['scr']['tau_set']:.1f}", label="Scrub zone mixer / settler (min)",
                caption=f"eta {100 * _r['scr']['eta']:.0f}%, flow {_r['scr']['Q']:.2f} L/min", bordered=True),
        mo.stat(f"{_r['liquid']:.0f} L", label="Liquid in cascade", caption=f"hold-up / feed = {_r['holdup_over_feed_h']:.1f} h", bordered=True),
        mo.stat(f"{_r['transit_h']:.1f} h", label="Solvent transit time", bordered=True)], wrap=True), _fig,
        mo.callout(mo.md("\n\n".join(_warn)), kind="warn") if _warn else mo.md("")])
    return


@app.cell
def _(mo):
    mo.md("### Start-up from an empty cascade")
    return


@app.cell
def _(mo):
    T_s = mo.ui.slider(4, 72, step=2, value=36, label="Simulated time (h)", show_value=True)
    T_s
    return (T_s,)


@app.cell
def _(C_s, F_s, PAIRS, Plant, S_s, T_s, Vm_s, Vs_s, W_s, ce4_s, cascade_pair, mo, nE_s, nS_s, np, pHe_s, pHs_s, pair_s, plt, tau_s, COL):
    _l, _h = PAIRS[pair_s.value][:2]
    _chk = cascade_pair(_l, _h, S_s.value, W_s.value, pHe_s.value, pHs_s.value, nE_s.value, nS_s.value, C_s.value, ce4=ce4_s.value)
    if not _chk["valid"]:
        _out6 = mo.callout(mo.md("Section 5 design exceeds the solvent capacity, so dynamic results are hidden. Raise the solvent flow."), kind="warn")
        plant = None
    else:
        plant = Plant((_l, _h), S_s.value, W_s.value, pHe_s.value, pHs_s.value, nE_s.value, nS_s.value, C=C_s.value,
                      F=F_s.value, Vmix=float(Vm_s.value), Vset=float(Vs_s.value), tau_s=float(tau_s.value), ce4=ce4_s.value)
        _su = plant.startup(T_s.value)
        _ss = _su["steady"]
        _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
        _ax.plot(_su["t"], 100 * _su["pur_h"], color=COL[_h], lw=2, label=f"{_h} in extract")
        _ax.plot(_su["t"], 100 * _su["pur_l"], color=COL[_l], lw=2, label=f"{_l} in raffinate")
        _ax.axhline(100 * _ss["pur_h"], color=COL[_h], ls="--", lw=1); _ax.axhline(100 * _ss["pur_l"], color=COL[_l], ls="--", lw=1)
        if _su["settle_h"] is not None:
            _ax.axvline(_su["settle_h"], color="gray", ls=":")
        _fin = np.concatenate([100 * _su["pur_h"], 100 * _su["pur_l"]]); _fin = _fin[np.isfinite(_fin)]
        _ax.set_ylim(5 * np.floor(min(_fin.min(), 100 * _ss["pur_h"], 100 * _ss["pur_l"]) / 5), 100)
        _ax.set_xlabel("Time (h)"); _ax.set_ylabel("Purity (%)"); _ax.legend(fontsize=8)
        _hold = (nE_s.value + nS_s.value) * (Vm_s.value + Vs_s.value) / F_s.value / 60.0
        _st = f"{_su['settle_h']:.1f} h" if _su["settle_h"] is not None else f"over {T_s.value} h"
        _eq = 100 * _chk["purity_h"]
        _out6 = mo.vstack([mo.hstack([
            mo.stat(_st, label="Time to settle (within 1 point)", caption=(f"{_su['settle_h'] / _hold:.1f} x hold-up/feed" if _su["settle_h"] else ""), bordered=True),
            mo.stat(f"{100 * _ss['pur_h']:.1f}% / {100 * _ss['pur_l']:.1f}%", label="Steady purities (dynamic)", caption=f"equilibrium-stage {_eq:.1f}% for {_h}", bordered=True),
            mo.stat(f"{_hold:.1f} h", label="Hold-up / feed flow", bordered=True)], wrap=True), _fig])
    _out6
    return (plant,)


@app.cell
def _(mo, Plant):
    mo.md("### A disturbance and a PI loop")
    return


@app.cell
def _(Plant, mo):
    dist_s = mo.ui.dropdown(list(Plant.DIST), value="Feed flow +20%", label="Disturbance")
    Tc_s = mo.ui.slider(4, 48, step=2, value=24, label="Simulated time (h)", show_value=True)
    dly_s = mo.ui.slider(0, 60, step=1, value=10, label="Analyzer delay (min)", show_value=True)
    LG_s = mo.ui.slider(0.2, 12.0, step=0.2, value=2.0, label="Loop gain", show_value=True)
    Ti_s = mo.ui.slider(10, 600, step=10, value=120, label="Integral time (min)", show_value=True)
    mo.hstack([mo.vstack([dist_s, Tc_s, dly_s]), mo.vstack([LG_s, Ti_s])], justify="start", gap=3)
    return LG_s, Tc_s, Ti_s, dist_s, dly_s


@app.cell
def _(LG_s, Tc_s, Ti_s, dist_s, dly_s, mo, np, plant, plt):
    if plant is None:
        _o = mo.md("Fix the section 5 design first (see the warning above).")
    else:
        _ol = plant.disturbance_run(dist_s.value, False, Tc_s.value)
        _cl = plant.disturbance_run(dist_s.value, True, Tc_s.value, LG_s.value, float(Ti_s.value), float(dly_s.value))
        _fig, (_a, _b) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
        _a.plot(_ol["t"], 100 * _ol["m"], color="#d62728", lw=2, label="No control")
        _a.plot(_cl["t"], 100 * _cl["m"], color="#1f77b4", lw=2, label="PI loop")
        _a.axhline(100 * _ol["m_sp"], color="k", ls="--", lw=1, label="Set point")
        _a.set_ylabel("Heavy element in raffinate (%)"); _a.legend(fontsize=8)
        _b.plot(_cl["t"], _cl["S"], color="#1f77b4", lw=2, label="Solvent flow")
        _b.axhline(plant.S0, color="k", ls="--", lw=1, label="Nominal")
        _b.axhline(0.5 * plant.S0, color="gray", ls=":"); _b.axhline(1.5 * plant.S0, color="gray", ls=":", label="Limits (+/-50%)")
        _b.set_xlabel("Time (h)"); _b.set_ylabel("Solvent flow (L/min)"); _b.legend(fontsize=8)
        _back = f"{_cl['back']:.1f} h" if _cl["back"] is not None else "not reached"
        _red = 100 * (1 - _cl["peak"] / _ol["peak"]) if _ol["peak"] > 0 else 0.0
        if _ol["peak"] < 1:
            _msg = "This disturbance moves the raffinate by less than 1 point, so there is little for the controller to do. Pick another disturbance."
        elif _cl["back"] is None or _cl["lim_frac"] > 0.3:
            _msg = ("The loop is not settling. It is either hitting the solvent flow limits of +/-50% or oscillating. Lower the loop gain, "
                    "lengthen the integral time or shorten the analyzer delay. If the limits are the problem, no tuning helps and this "
                    "disturbance needs a second manipulated variable such as pH.")
        else:
            _msg = (f"{dist_s.value}: without control the raffinate settles {_ol['end']:+.1f} points from its set point. The PI loop returns "
                    f"it within 1 point after {_back}, ending at {_cl['S'][-1]:.2f} L/min of solvent.")
        _o = mo.vstack([mo.hstack([
            mo.stat(f"{_ol['peak']:.1f} pts", label="Peak deviation, no control", bordered=True),
            mo.stat(f"{_cl['peak']:.1f} pts", label="Peak deviation, PI", caption=f"{_red:.0f}% smaller", bordered=True),
            mo.stat(_back, label="Time back within 1 point", bordered=True),
            mo.stat(f"{_cl['S'][-1]:.2f} L/min", label="Solvent flow at end", bordered=True)], wrap=True), _fig,
            mo.md(_msg), mo.md(f"Kp = d(heavy share in raffinate)/dS from a +/-5% steady-state test = {plant.process_gain():.3f} per L/min; "
                               f"Kc = loop gain / |Kp| = {_cl['Kc']:.2f} L/min per unit fraction ({_cl['Kc'] / 100:.3f} per percentage point).")])
    _o
    return


if __name__ == "__main__":
    app.run()
