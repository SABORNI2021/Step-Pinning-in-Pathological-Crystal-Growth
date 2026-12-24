"""
step_pinning_project.py
Step-pinning inhibition of pathological crystal growth: analytical model + kinetic Monte Carlo test.

  python step_pinning_project.py            uses kmc_*.csv if they are beside this file, else simulates
  python step_pinning_project.py --rerun    simulates again (about 5 minutes on 2 cores)

Needs: numpy, pandas, matplotlib, numba.

MODEL
  Langmuir coverage      theta = K C / (1 + K C)
  Pinning ratio          zeta  = 2 r_c / L = alpha sqrt(theta),  alpha = 2 r_c sqrt(Gamma_max)
  Cabrera-Vermilyea      v/v0  = sqrt(1 - zeta)      (growth stops at zeta = 1)
  Linear pinning law     v/v0  = 1 - zeta            (low-supersaturation form of Weaver et al. 2010, eq. 6)
  Gibbs-Thomson          r_c is proportional to 1/sigma, so alpha = alpha_ref * sigma_ref / sigma
All K, alpha and concentrations are illustrative, not fitted to any real inhibitor.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from numba import njit

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
ALPHA, K_WEAK, K_STRONG = 1.6, 0.04, 0.25          # 1/uM; values of the starting script
BLUE, RED, GREY = "#1F5FA8", "#B8322A", "#6B6B6B"
RAMP = ["#9ECAE1", "#5BA3CF", "#2171B5", "#08306B"]

# ------------------------------------------------------------------ 1. analytical model
def coverage(C, K): return K*C/(1 + K*C)
def v_cv(zeta): return np.sqrt(np.clip(1 - zeta, 0, None))
def v_lin(zeta): return np.clip(1 - zeta, 0, None)
def conc_at(theta, K): return theta/(K*(1 - theta)) if theta < 1 else np.inf
def c_crit(K, alpha=ALPHA): return conc_at(alpha**-2, K) if alpha > 1 else np.inf
def ic50(K, law, alpha=ALPHA):                      # zeta that gives v/v0 = 0.5: 0.75 (CV) or 0.5 (linear)
    return conc_at(({"cv": 0.75, "linear": 0.5}[law]/alpha)**2, K)

def uncertainty(K, n=100_000, seed=1):
    """Monte Carlo on C_crit with ASSUMED lognormal spreads: 10 % on alpha, 20 % on K."""
    r = np.random.default_rng(seed)
    a = ALPHA*np.exp(r.normal(0, .10, n)); k = K*np.exp(r.normal(0, .20, n))
    th = a**-2.; c = np.where(a > 1, th/(k*np.where(a > 1, 1 - th, 1)), np.inf)
    return np.percentile(c, [2.5, 50, 97.5])

def hematin_check():
    """Critical radius from values in Olafson et al. 2015: 0.708 nm3, 23 +/- 5 mJ/m2, 0.28 and 0.16 mM."""
    kT = 1.380649e-23*298.15
    return {g: 0.708e-27*g*1e-3/(kT*np.log(.28/.16))*1e9 for g in (18, 23, 28)}      # nm

# ------------------------------------------------------------------ 2. kinetic Monte Carlo
PHI, LX, LY, Y0, NREC = 4.0, 256, 300, 10, 200
def gamma_step(phi=PHI):
    """Exact step free energy per site (kT) along <10> of the square lattice gas (Onsager)."""
    return phi/2 + np.log(np.tanh(phi/4))
def theta_energy(lnS):
    """Coverage above which crystal with trapped inhibitor holes is no longer stable (energy only):
    each hole breaks bonds worth 2*phi per site, so theta/(1-theta) = ln S/(2*phi)."""
    x = lnS/(2*PHI); return x/(1+x)
def theta_cv(lnS): return (lnS/(2*gamma_step()))**2  # coverage at which spacing = 2 r_c

@njit(cache=False)
def run(Lx, Ly, y0, phi, lnS, theta, kd, tmax, nrec, seed, fence_L):
    """One step on a square lattice. Attachment next to crystal: rate S. Detachment with n crystal
    neighbours: exp(phi*(2-n)), so growth and dissolution balance at S = 1. An inhibitor fills one
    site and blocks it until it desorbs (rate kd; 0 = permanent). fence_L > 0: one regular row of pins.
    Pinning is NOT put in by hand: it has to come out of step curvature."""
    np.random.seed(seed)
    S = np.exp(lnS); N = Lx*Ly
    st = np.zeros(N, np.int8)                        # 0 empty, 1 crystal, 2 inhibitor
    for i in range(y0*Lx): st[i] = 1
    lst = np.zeros((6, N), np.int32); cnt = np.zeros(6, np.int64)
    cls = np.full(N, -1, np.int8); pos = np.zeros(N, np.int32)
    rate = np.zeros(6)
    for n in range(4): rate[n] = np.exp(phi*(2-n))   # classes 0-3: crystal with n bonds
    rate[4] = S; rate[5] = kd                        # 4: attachable site, 5: inhibitor
    if fence_L > 0:
        for x in range(0, Lx, fence_L): st[(y0+6)*Lx + x] = 2
    else:
        for i in range((y0+2)*Lx, N):
            if np.random.random() < theta: st[i] = 2
    ka = kd*theta/(1-theta)                          # keeps terrace coverage at theta
    def nb(i):
        y = i//Lx; x = i - y*Lx; n = 0
        if st[y*Lx + (x+1)%Lx] == 1: n += 1
        if st[y*Lx + (x-1)%Lx] == 1: n += 1
        if y == 0 or st[i-Lx] == 1: n += 1
        if y < Ly-1 and st[i+Lx] == 1: n += 1
        return n
    def upd(i):
        s = st[i]; c = -1
        if s == 2: c = 5
        else:
            n = nb(i)
            if s == 1:
                if n < 4 and i >= Lx: c = n
            elif n > 0: c = 4
        o = cls[i]
        if o == c: return
        if o >= 0:
            last = lst[o, cnt[o]-1]; lst[o, pos[i]] = last; pos[last] = pos[i]; cnt[o] -= 1
        if c >= 0:
            lst[c, cnt[c]] = i; pos[i] = cnt[c]; cnt[c] += 1
        cls[i] = c
    for i in range(N): upd(i)
    rec = np.zeros(nrec+1); area = y0*Lx; A0 = area; t = 0.0; k = 1
    while True:
        R = ka*N
        for c in range(6): R += rate[c]*cnt[c]
        t += -np.log(1-np.random.random())/R
        while k <= nrec and t >= k*tmax/nrec:
            rec[k] = (area-A0)/Lx; k += 1
        if k > nrec: break
        u = np.random.random()*R; i = -1
        for c in range(6):
            r = rate[c]*cnt[c]
            if u < r:
                i = lst[c, min(int(u/rate[c]), cnt[c]-1)]; break
            u -= r
        if i < 0:                                    # adsorption attempt; null if the site is taken
            i = np.random.randint(N)
            if st[i] != 0: continue
            st[i] = 2
        elif c == 4: st[i] = 1; area += 1
        elif c == 5: st[i] = 0
        else: st[i] = 0; area -= 1
        y = i//Lx; x = i - y*Lx
        upd(i); upd(y*Lx+(x+1)%Lx); upd(y*Lx+(x-1)%Lx)
        if y > 0: upd(i-Lx)
        if y < Ly-1: upd(i+Lx)
        if y >= Ly-2 and st[i] == 1: break
    return rec[:k], (area-A0)/Lx, st

def speed(lnS, theta, kd, tmax, seed, fence=0, Lx=LX):
    """Step speed (sites per unit time) from a line through height(t), first 30 % dropped."""
    rec, h, _ = run(Lx, LY, Y0, PHI, lnS, theta, kd, float(tmax), NREC, seed, fence)
    a = int(.3*len(rec))
    v = np.polyfit(np.arange(a, len(rec))*tmax/NREC, rec[a:], 1)[0] if len(rec)-a >= 5 else np.nan
    return v, h

SS = (.2, .3, .4, .5)
def simulate(folder):
    print("simulating (about 5 minutes) ...", flush=True)
    clean = pd.DataFrame([(s, i, speed(s, 0, 0, 1500 if s < .35 else 900, i)[0]) for s in SS for i in range(10)],
                         columns=["lnS", "seed", "speed"])
    v0 = clean.groupby("lnS").speed.mean()
    rows = []
    for s in SS:
        for m in (.1, .25, .5, .75, 1, 1.5, 2, 2.5, 3, 4, 5, 7):
            for i in range(10):
                v, h = speed(s, theta_cv(s)*m, 0, 280/v0[s], 100+i)
                rows.append((s, theta_cv(s)*m, m, i, v/v0[s]))
    A = pd.DataFrame(rows, columns=["lnS", "theta", "theta_over_cv", "seed", "v_rel"])
    rows = []
    for s in SS:
        w = 2*gamma_step()/s
        for L in range(max(3, int(w*.5)), int(w*1.7)+2):
            n = sum(speed(s, 0, 0, 100/v0[s], 200+i, L, L*max(1, round(256/L)))[1] > 20 for i in range(10))
            rows.append((s, L, (L-1)/w, n/10))
    B = pd.DataFrame(rows, columns=["lnS", "L", "gap_over_2rc", "pass_frac"])
    rows = []; s = .3
    for m in (2, 4, 7):
        th = m*theta_cv(s); ell = th**-.5
        for tau in (.01, .03, .1, .3, 1, 3, 10, 30, 100, 300, np.inf):
            kd = 0. if np.isinf(tau) else v0[s]/(ell*tau)
            for i in range(8):
                v, h = speed(s, th, kd, 280/v0[s], 500+i)
                rows.append((m, th, tau, i, v/v0[s]))
    C = pd.DataFrame(rows, columns=["theta_over_cv", "theta", "residence", "seed", "v_rel"])
    for d, n in ((clean, "clean"), (A, "coverage"), (B, "fence"), (C, "residence")):
        d.to_csv(folder/f"kmc_{n}.csv", index=False)

def load(folder=HERE, rerun=False):
    names = ("clean", "coverage", "fence", "residence")
    if rerun or not all((folder/f"kmc_{n}.csv").exists() for n in names): simulate(folder)
    return [pd.read_csv(folder/f"kmc_{n}.csv") for n in names]

def crossing(mult, mean, level=.05):
    """First coverage multiple at which mean v/v0 falls below `level` (linear interpolation)."""
    j = int(np.argmax(np.asarray(mean) < level))
    return np.interp(level, [mean[j], mean[j-1]], [mult[j], mult[j-1]])

def thresholds(A, nboot=2000, seed=0):
    """Practical arrest coverage (v/v0 = 0.05) with a 95 % bootstrap interval over runs."""
    r = np.random.default_rng(seed); out = []; boots = []
    for s, d in A.groupby("lnS"):
        P = d.pivot(index="theta_over_cv", columns="seed", values="v_rel"); m = P.index.values; X = P.values
        b = np.array([crossing(m, X[:, r.integers(0, X.shape[1], X.shape[1])].mean(1)) for _ in range(nboot)])
        c = crossing(m, X.mean(1)); lo, hi = np.percentile(b, [2.5, 97.5])
        out.append((s, theta_cv(s), c, lo, hi, c*theta_cv(s))); boots.append(b*theta_cv(s))
    T = pd.DataFrame(out, columns=["lnS", "theta_cv", "ratio", "lo", "hi", "theta_arrest"])
    fit = lambda y: np.polyfit(np.log(T.lnS), np.log(y), 1)[0]
    sl = [fit(np.array(z)) for z in zip(*boots)]
    return T, fit(T.theta_arrest), np.percentile(sl, [2.5, 97.5])

def fence_half(B):
    """Smallest pin spacing at which at least half of the runs get through."""
    return pd.DataFrame([(s, 2*gamma_step()/s, int(d.L[d.pass_frac >= .5].min())) for s, d in B.groupby("lnS")],
                        columns=["lnS", "two_rc", "L_half"])

# ------------------------------------------------------------------ 3. figures
def style():
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2})

def fig1():
    f, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained"); C = np.linspace(0, 25, 4001)
    for K, col, n, off in ((K_STRONG, RED, "Strong", (1.1, .05)), (K_WEAK, BLUE, "Weak", (1.2, .30))):
        z = ALPHA*np.sqrt(coverage(C, K)); cc = c_crit(K)
        a.plot(C, v_cv(z), color=col, ls="-" if n == "Strong" else (0, (6, 2)), label=f"{n} binding, K = {K} µM⁻¹")
        a.plot(C, v_lin(z), color=col, lw=1.1, ls=":")
        a.plot(cc, 0, "o" if n == "Strong" else "s", color=col, ms=7, clip_on=False, zorder=5)
        a.annotate(f"arrest at {cc:.2f} µM", (cc, 0.02), (cc+off[0], off[1]), color=col,
                   arrowprops=dict(arrowstyle="-", color=col, lw=.9))
        x = K*C; b.plot(x, v_cv(z), color=col, ls="-" if n == "Strong" else (0, (3, 3)), lw=5 if n == "Strong" else 2,
                        alpha=.45 if n == "Strong" else 1, label=f"{n} binding")
    a.plot([], [], color=GREY, lw=1.1, ls=":", label="same, linear law 1 − ζ")
    a.set(xlabel="Inhibitor concentration C (µM)", ylabel="Relative step speed v/v₀", xlim=(-.4, 25), ylim=(-.04, 1.04),
          title="a  Stronger binding shifts arrest to lower dose"); a.legend(loc="upper right")
    b.axvline(c_crit(1.), color=GREY, lw=1, ls="--"); b.text(c_crit(1.)+.03, .62, f"K·C = {c_crit(1.):.3f}", color=GREY)
    b.set(xlabel="Scaled concentration K·C", ylabel="Relative step speed v/v₀", xlim=(-.02, 1.2), ylim=(-.04, 1.04),
          title="b  Both inhibitors follow one curve in K·C"); b.legend(loc="upper right")
    return f

def fig2():
    f, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained"); s = np.linspace(0, 3, 3001)[1:]
    a.plot(s, s, color=GREY, lw=1.5, ls="--")
    a.text(1.62, 1.86, "no inhibitor", color=GREY, ha="right")
    for C, col, ls in ((.25, RAMP[1], "-"), (1, RAMP[2], (0, (6, 2))), (c_crit(K_STRONG), RAMP[3], "-."), ):
        z = ALPHA*np.sqrt(coverage(C, K_STRONG))/s
        a.plot(s, s*v_cv(z), color=col, ls=ls, label=f"{C:.2f} µM")
    a.set(xlabel="Supersaturation σ/σ$_{ref}$", ylabel="Step speed (units of v₀ at σ$_{ref}$)", xlim=(0, 3), ylim=(-.08, 3),
          title="a  Inhibitor opens a no-growth zone")
    a.legend(title="Strong inhibitor, C", loc="upper left", alignment="left")
    C = np.logspace(-2, 4, 400)
    for K, col, ls, n in ((K_STRONG, RED, "-", "Strong"), (K_WEAK, BLUE, (0, (6, 2)), "Weak")):
        b.plot(C, ALPHA*np.sqrt(coverage(C, K)), color=col, ls=ls, label=f"{n} binding")
        b.plot(c_crit(K), 1, "o" if n == "Strong" else "s", color=col, ms=7)
    b.axhline(ALPHA, color=GREY, lw=1, ls="--"); b.text(.011, ALPHA+.04, "above this line no dose stops growth", color=GREY)
    b.set(xscale="log", xlabel="Inhibitor concentration C (µM)", ylabel="Width of no-growth zone σ$_d$/σ$_{ref}$", ylim=(0, 1.9),
          title="b  The no-growth zone has a ceiling")
    b.set_xticks([.01, .1, 1, 10, 100, 1000, 10000], ["0.01", "0.1", "1", "10", "100", "1k", "10k"]); b.legend(loc="lower right")
    return f

def fig3(clean, A, B):
    f = plt.figure(figsize=(9.6, 8.2), layout="constrained"); g = f.add_gridspec(2, 2, height_ratios=(.92, 1))
    s = .3; cm = ListedColormap(["#F2F2F2", "#7FA8CF", RED]); v0 = clean.groupby("lnS").speed.mean()[s]
    for j, (m, t) in enumerate(((1, "a  Coverage at the classical threshold"), (4, "b  Four times that coverage"))):
        ax = f.add_subplot(g[0, j]); st = run(LX, LY, Y0, PHI, s, theta_cv(s)*m, 0., 110/v0, NREC, 101, 0)[2].reshape(LY, LX)[:170]
        ax.imshow(np.where(st == 2, 0, st), origin="lower", cmap=cm, vmin=0, vmax=2, interpolation="nearest", aspect="equal")
        y, x = np.nonzero(st == 2); ax.scatter(x, y, s=3.5, color=RED, lw=0)
        ax.set(title=t, xlabel="Position along step (sites)", ylabel="Growth direction (sites)" if j == 0 else "")
        ax.text(5, 158, "terrace", va="top", bbox=dict(fc="white", ec="none", pad=2)); ax.text(5, 3, "crystal", va="bottom", bbox=dict(fc="white", ec="none", pad=2))
    a = f.add_subplot(g[1, 0]); mk = "osD^"
    for i, (q, d) in enumerate(A.groupby("lnS")):
        e = d.groupby("theta_over_cv").v_rel.agg(["mean", "std", "count"])
        a.errorbar(e.index, e["mean"], 2.262*e["std"]/np.sqrt(e["count"]), color=RAMP[i], marker=mk[i], ms=5, lw=1.3, capsize=2, label=f"{q}")
    x = np.linspace(0, 7.2, 2000); a.plot(x, v_cv(np.sqrt(x)), color=RED, label="Cabrera–Vermilyea"); a.plot(x, v_lin(np.sqrt(x)), color=RED, lw=1.2, ls=":", label="linear law")
    a.set(xlabel="Coverage θ / θ$_{CV}$", ylabel="Relative step speed v/v₀", xlim=(-.1, 7.3), ylim=(-.04, 1.04), title="c  Random pins: growth outlives the threshold")
    a.legend(title="Driving force ln S", loc="upper right", alignment="left")
    b = f.add_subplot(g[1, 1]); H = fence_half(B); T, _, _ = thresholds(A); m = np.array([0, 19])
    b.plot(m, m, color=RED, label="Cabrera–Vermilyea: spacing = 2r$_c$")
    b.plot(H.two_rc, H.L_half, "o", color=RAMP[3], ms=7, label="regular row of pins, half of runs pass")
    q = np.linspace(.18, .6, 100); b.plot(2*gamma_step()/q, theta_energy(q)**-.5, color=GREY, ls="--", lw=1.4, label="energy limit for trapping pins")
    b.plot(2*gamma_step()/T.lnS, T.theta_arrest**-.5, "s", mfc="none", mec=RAMP[2], mew=1.8, ms=7, label="random pins, mean spacing at 5 % speed")
    b.set(xlabel="Critical diameter 2r$_c$ (sites)", ylabel="Pin spacing at arrest (sites)", xlim=(0, 19), ylim=(0, 24), title="d  Steps squeeze through tighter gaps"); b.legend(loc="upper left")
    return f

def fig4(Cc):
    f, a = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    for (m, d), col, mk in zip(Cc.groupby("theta_over_cv"), RAMP[1:], "osD"):
        e = d.groupby("residence").v_rel.agg(["mean", "std", "count"]); fin = np.isfinite(e.index.values.astype(float))
        ci = 2.365*e["std"]/np.sqrt(e["count"]); x = np.where(fin, e.index.values, 2000)
        a.errorbar(x[fin], e["mean"][fin], ci[fin], color=col, marker=mk, ms=5.5, lw=1.5, capsize=2, label=f"{d.theta.iloc[0]:.3f}  ({m:g} × θ$_{{CV}}$)")
        a.errorbar(x[~fin], e["mean"][~fin], ci[~fin], color=col, marker=mk, ms=5.5, capsize=2)
    a.axvline(1, color=GREY, lw=1, ls="--"); a.text(1.15, .93, "stays as long as step\ntakes to cross one gap", color=GREY, va="top")
    a.set(xscale="log", xlabel="Residence time ÷ time for a clean step to cross one pin spacing", ylabel="Relative step speed v/v₀",
          ylim=(-.04, 1.04), title="Same coverage, different residence time")
    a.set_xticks([.01, .1, 1, 10, 100, 2000], ["0.01", "0.1", "1", "10", "100", "never\nleaves"]); a.minorticks_off()
    a.legend(title="Coverage θ", loc="lower left", alignment="left")
    return f

def fig5():
    f, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained"); C = np.linspace(0, 20, 8001)
    vA, vB = (v_cv(ALPHA*np.sqrt(coverage(C, K))) for K in (K_STRONG, K_WEAK)); cA, cB = c_crit(K_STRONG), c_crit(K_WEAK)
    for ax in (a, b): ax.axvspan(cA, cB, color="#F3E3C3", lw=0)
    a.plot(C, vA, color=RED, label=f"Face A, K = {K_STRONG} µM⁻¹"); a.plot(C, vB, color=BLUE, ls=(0, (6, 2)), label=f"Face B, K = {K_WEAK} µM⁻¹")
    a.text((cA+cB)/2, .62, "only face B grows", ha="center")
    a.set(xlabel="Inhibitor concentration C (µM)", ylabel="Relative growth rate of face", xlim=(0, 20), ylim=(-.04, 1.04), title="a  One inhibitor, two faces"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2)
    q = C < cA*.9999; b.plot(C[q], vB[q]/vA[q], color="black"); b.plot([0, cA], [1, 1], color=GREY, lw=1, ls="--")
    b.text((cA+cB)/2, 5, "ratio has no limit\n(face A stopped)", ha="center"); b.text(cB+.25, 5, "both\nstopped")
    b.set(xlabel="Inhibitor concentration C (µM)", ylabel="Growth-rate ratio, face B ÷ face A", xlim=(0, 20), ylim=(.8, 10), title="b  Crystal shape changes before growth stops")
    return f

# ------------------------------------------------------------------ 4. run everything
def summary(clean, A, B, Cc):
    out = []; add = lambda *r: out.append(r)
    add("analytical", "critical coverage", ALPHA**-2., "-")
    for n, K in (("weak", K_WEAK), ("strong", K_STRONG)):
        add("analytical", f"arrest concentration, {n}", c_crit(K), "uM")
        add("analytical", f"half-speed concentration, {n}, CV law", ic50(K, "cv"), "uM")
        add("analytical", f"half-speed concentration, {n}, linear law", ic50(K, "linear"), "uM")
        for q, v in zip(("2.5 %", "median", "97.5 %"), uncertainty(K)): add("uncertainty (assumed 10 % alpha, 20 % K)", f"arrest concentration, {n}, {q}", v, "uM")
    add("analytical", "elasticity of arrest concentration to alpha", -2/(1-ALPHA**-2.), "-")
    for C in (0.5, 1, 2, 2.5):
        r = [v_cv(ALPHA*np.sqrt(coverage(C, K))) for K in (K_WEAK, K_STRONG)]
        add("facets", f"growth-rate ratio B/A at {C} uM", r[0]/r[1], "-")
    for g, r in hematin_check().items(): add("hematin", f"2 r_c for edge energy {g} mJ/m2", 2*r, "nm")
    for s, d in clean.groupby("lnS"): add("KMC", f"clean step speed, ln S = {s}", d.speed.mean(), "sites/time")
    T, sl, ci = thresholds(A)
    for r in T.itertuples():
        add("KMC", f"arrest coverage / CV, ln S = {r.lnS}", r.ratio, f"95 % interval {r.lo:.2f}-{r.hi:.2f}")
        add("KMC", f"arrest coverage, ln S = {r.lnS}", r.theta_arrest, f"CV {r.theta_cv:.4f}, energy limit {theta_energy(r.lnS):.4f}")
    add("KMC", "exponent of arrest coverage vs ln S (CV: 2)", sl, f"95 % interval {ci[0]:.2f}-{ci[1]:.2f}")
    for r in fence_half(B).itertuples(): add("KMC", f"smallest passable spacing, ln S = {r.lnS} (2 r_c = {r.two_rc:.1f})", r.L_half, "sites")
    for (m, t), d in Cc.groupby(["theta_over_cv", "residence"]): add("KMC residence", f"v/v0 at {m} x theta_CV, residence {t}", d.v_rel.mean(), "-")
    return pd.DataFrame(out, columns=["part", "quantity", "value", "unit_or_note"])

if __name__ == "__main__":
    data = load(HERE, "--rerun" in sys.argv); style()
    S = summary(*data); S.to_csv(HERE/"results_summary.csv", index=False, float_format="%.4g")
    print(S.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for n, fig in (("fig1_binding_strength", fig1()), ("fig2_supersaturation", fig2()), ("fig3_kmc_test", fig3(*data[:3])),
                   ("fig4_residence_time", fig4(data[3])), ("fig5_facet_selectivity", fig5())):
        fig.savefig(HERE/f"{n}.png"); plt.close(fig)
