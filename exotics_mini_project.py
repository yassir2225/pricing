"""
Mini-project: pricing vanilla and exotic options under Black-Scholes.
Course: Stochastic Models in Finance (MSF, I. Muni Toke), questions I to IV and V.3.
Only numpy, scipy and matplotlib, as the course requires.

Run:  python exotics_mini_project.py
Every number printed here is reproducible (fixed seed).
"""
import numpy as np
from scipy.stats import norm
from scipy.linalg import solve_banded

# ---------------------------------------------------------------- parameters
S0, K, T, r, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.20
D_DATES = 12          # monitoring / averaging dates
B_UP, L_DOWN = 140.0, 95.0
SEED = 2027


# ---------------------------------------------------------------- closed forms
def bs_call(S, K, T, r, sigma):
    """Black-Scholes call price (MSF Prop. 2.19)."""
    S, T = np.broadcast_arrays(np.asarray(S, dtype=float), np.asarray(T, dtype=float))
    out = np.atleast_1d(np.maximum(S - K, 0.0)).astype(float)   # value at expiry
    S, T = np.atleast_1d(S), np.atleast_1d(T)
    live = T > 0
    Sl, Tl = S[live], T[live]
    d1 = (np.log(Sl / K) + (r + 0.5 * sigma**2) * Tl) / (sigma * np.sqrt(Tl))
    d2 = d1 - sigma * np.sqrt(Tl)
    out[live] = Sl * norm.cdf(d1) - K * np.exp(-r * Tl) * norm.cdf(d2)
    return out[0] if out.size == 1 and np.ndim(K) == 0 and out.ndim == 1 and np.ndim(S) <= 1 and len(S) == 1 else out


def bs_greeks(S, K, T, r, sigma):
    """Delta, gamma, vega of the call (MSF Prop. 2.21)."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return (norm.cdf(d1),
            norm.pdf(d1) / (S * sigma * np.sqrt(T)),
            S * np.sqrt(T) * norm.pdf(d1))


def up_and_out_call(S0, K, B, T, r, sigma):
    """Continuous up-and-out call, K < B, S0 < B (MSF Prop. 3.14)."""
    def d1(x, tau):
        return (np.log(x) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))

    def d2(x, tau):
        return d1(x, tau) - sigma * np.sqrt(tau)
    p = 2 * r / sigma**2
    return (S0 * (norm.cdf(d1(S0 / K, T)) - norm.cdf(d1(S0 / B, T)))
            - K * np.exp(-r * T) * (norm.cdf(d2(S0 / K, T)) - norm.cdf(d2(S0 / B, T)))
            - B * (S0 / B) ** (-p) * (norm.cdf(d1(B**2 / (K * S0), T)) - norm.cdf(d1(B / S0, T)))
            + K * np.exp(-r * T) * (S0 / B) ** (1 - p)
            * (norm.cdf(d2(B**2 / (K * S0), T)) - norm.cdf(d2(B / S0, T))))


# ---------------------------------------------------------------- Monte Carlo helpers
def mc_stats(x):
    """Mean, standard error and 95% confidence interval (MSF Props 3.1-3.2)."""
    m, s = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return m, s, (m - 1.96 * s, m + 1.96 * s)


def paths(rng, n, d, S0=S0, T=T, r=r, sigma=SIGMA, Z=None):
    """Exact log-normal simulation on d equally spaced dates (MSF S3 p.20)."""
    dt = T / d
    if Z is None:
        Z = rng.standard_normal((n, d))
    incr = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S0 * np.exp(np.cumsum(incr, axis=1))


# ---------------------------------------------------------------- Q I: European call
def q1_european(rng, n=10**6):
    G = rng.standard_normal(n)
    ST = S0 * np.exp((r - 0.5 * SIGMA**2) * T + SIGMA * np.sqrt(T) * G)
    plain = np.exp(-r * T) * np.maximum(ST - K, 0)
    ST_a = S0 * np.exp((r - 0.5 * SIGMA**2) * T - SIGMA * np.sqrt(T) * G)
    anti = 0.5 * (plain + np.exp(-r * T) * np.maximum(ST_a - K, 0))
    return mc_stats(plain), mc_stats(anti)


# ---------------------------------------------------------------- Greeks by bump and revalue
def greeks_bump(rng, n=10**5, h=1.0, common=True):
    G = rng.standard_normal(n)

    def price(s0, sig=SIGMA, g=G):
        ST = s0 * np.exp((r - 0.5 * sig**2) * T + sig * np.sqrt(T) * g)
        return np.exp(-r * T) * np.maximum(ST - K, 0)
    if common:
        up, mid, dn = price(S0 + h), price(S0), price(S0 - h)
    else:
        up = price(S0 + h, g=rng.standard_normal(n))
        mid = price(S0, g=rng.standard_normal(n))
        dn = price(S0 - h, g=rng.standard_normal(n))
    delta = (up - dn) / (2 * h)
    gamma = (up - 2 * mid + dn) / h**2
    return mc_stats(delta), mc_stats(gamma)


# ---------------------------------------------------------------- Q II: Asian with control variates
def q2_asian(rng, n=10**5, d=D_DATES):
    S = paths(rng, n, d)
    disc = np.exp(-r * T)
    Y = disc * np.maximum(S.mean(axis=1) - K, 0)
    ST = S[:, -1]
    times = T * np.arange(1, d + 1) / d
    controls = {
        "S_T": (ST, S0 * np.exp(r * T)),
        "average": (S.mean(axis=1), S0 * np.mean(np.exp(r * times))),
        "European call": (disc * np.maximum(ST - K, 0), bs_call(S0, K, T, r, SIGMA)),
    }
    out = {"plain": mc_stats(Y)}
    for name, (Z, EZ) in controls.items():
        c = -np.cov(Y, Z)[0, 1] / Z.var(ddof=1)            # MSF Prop. 3.7
        est = Y + c * (Z - EZ)
        rho = np.corrcoef(Y, Z)[0, 1]
        out[name] = mc_stats(est) + (Y.var() / est.var(), 1 / (1 - rho**2))
    # three controls together (MSF Prop. 3.9)
    Zm = np.column_stack([controls[k][0] for k in controls])
    EZ = np.array([controls[k][1] for k in controls])
    cov = np.cov(np.column_stack([Zm, Y]), rowvar=False)
    c = -np.linalg.solve(cov[:3, :3], cov[:3, 3])
    est = Y + (Zm - EZ) @ c
    out["all three"] = mc_stats(est) + (Y.var() / est.var(), None)
    return out


# ---------------------------------------------------------------- Q III: barriers
def q3_up_and_out(rng, n=10**5, d=D_DATES):
    disc = np.exp(-r * T)
    S = paths(rng, n, d)
    disc_pay = disc * np.maximum(S[:, -1] - K, 0) * (S.max(axis=1) < B_UP)
    # continuous: simulate X_T, then the max of X given X_T (MSF Prop. 3.16)
    alpha = r / SIGMA - SIGMA / 2
    XT = alpha * T + np.sqrt(T) * rng.standard_normal(n)
    U = rng.uniform(size=n)
    M = 0.5 * (XT + np.sqrt(XT**2 - 2 * T * np.log(U)))
    cont_pay = disc * np.maximum(S0 * np.exp(SIGMA * XT) - K, 0) * (S0 * np.exp(SIGMA * M) < B_UP)
    return mc_stats(disc_pay), mc_stats(cont_pay), up_and_out_call(S0, K, B_UP, T, r, SIGMA)


def q3_down_and_in(rng, n=10**5, d=D_DATES):
    """Discrete down-and-in call: plain, antithetic, conditional MC at the first hit."""
    disc = np.exp(-r * T)
    dt = T / d
    Z = rng.standard_normal((n, d))

    def plain(Zm):
        S = paths(None, n, d, Z=Zm)
        return disc * np.maximum(S[:, -1] - K, 0) * (S.min(axis=1) <= L_DOWN)
    p = plain(Z)
    a = 0.5 * (p + plain(-Z))
    # conditional MC: at the first monitoring date where S <= L, the option becomes a vanilla
    S = paths(None, n, d, Z=Z)
    hit = S <= L_DOWN
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    cond = np.zeros(n)
    ok = first >= 0
    t_hit = (first[ok] + 1) * dt
    S_hit = S[ok, first[ok]]
    cond[ok] = np.exp(-r * t_hit) * bs_call(S_hit, K, T - t_hit, r, SIGMA)
    return mc_stats(p), mc_stats(a), mc_stats(cond), p.var() / (a.var() * 2), p.var() / cond.var()


# ---------------------------------------------------------------- Q IV: finite differences in log-price
def thomas(lower, diag, upper, rhs):
    """Tridiagonal solve (Thomas algorithm, MSF S4). lower[0] and upper[-1] are unused. O(n)."""
    n = len(diag)
    c = np.empty(n); d = np.empty(n)
    c[0] = upper[0] / diag[0]; d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        m = diag[i] - lower[i] * c[i - 1]
        c[i] = upper[i] / m if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / m
    x = np.empty(n); x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def pde_call_theta(N=400, M=200, theta=0.5, Lw=4.0, rannacher=0, sigma=SIGMA, solver="thomas"):
    """BS PDE in y = log S, theta-scheme: theta = 0 explicit Euler, 1 implicit Euler, 1/2 Crank-Nicolson
    (MSF S4, TP IV.1). N space steps on [log S0 - Lw, log S0 + Lw], M time steps; Dirichlet boundaries.
    rannacher = number of initial implicit steps (smooths the kink of the payoff)."""
    y = np.linspace(np.log(S0) - Lw, np.log(S0) + Lw, N + 1)
    dy, dt = y[1] - y[0], T / M
    u = np.maximum(np.exp(y) - K, 0.0)
    mu = r - 0.5 * sigma**2
    a = 0.5 * sigma**2 / dy**2 - 0.5 * mu / dy    # coefficient of u_{i-1}
    c = 0.5 * sigma**2 / dy**2 + 0.5 * mu / dy    # coefficient of u_{i+1}
    b = -sigma**2 / dy**2 - r                     # coefficient of u_i
    n_in = N - 1
    for j in range(1, M + 1):
        th = 1.0 if j <= rannacher else theta
        tau = j * dt
        hi = np.exp(y[-1]) - K * np.exp(-r * tau)     # u[0] = 0 = lower boundary
        # explicit part uses the old values, u[-1] still holds the previous boundary value
        rhs = u[1:-1] + (1 - th) * dt * (a * u[:-2] + b * u[1:-1] + c * u[2:])
        rhs[-1] += th * dt * c * hi
        if th == 0.0:
            u[1:-1] = rhs
        else:
            lower = np.full(n_in, -th * dt * a); diag = np.full(n_in, 1 - th * dt * b); upper = np.full(n_in, -th * dt * c)
            if solver == "thomas":
                u[1:-1] = thomas(lower, diag, upper, rhs)
            else:
                ab = np.zeros((3, n_in)); ab[0, 1:] = upper[:-1]; ab[1] = diag; ab[2, :-1] = lower[1:]
                u[1:-1] = solve_banded((1, 1), ab, rhs)
        u[0], u[-1] = 0.0, hi
    return y, u


def pde_call_cn(N=400, M=200, Lw=4.0, rannacher=0):
    return pde_call_theta(N, M, 0.5, Lw, rannacher)


def pde_greeks(N=800, M=400, h_sig=0.01):
    """Delta and gamma read on the grid (chain rule from y = log S), vega by re-solving with sigma +/- h."""
    y, u = pde_call_theta(N, M, 0.5, rannacher=2)
    i = N // 2                                     # node at S0
    dy = y[1] - y[0]
    uy = (u[i + 1] - u[i - 1]) / (2 * dy); uyy = (u[i + 1] - 2 * u[i] + u[i - 1]) / dy**2
    delta = uy / S0; gamma = (uyy - uy) / S0**2
    up = pde_call_theta(N, M, 0.5, rannacher=2, sigma=SIGMA + h_sig)[1][i]
    dn = pde_call_theta(N, M, 0.5, rannacher=2, sigma=SIGMA - h_sig)[1][i]
    return u[i], delta, gamma, (up - dn) / (2 * h_sig)


def pde_error_theta(N, M, theta, rannacher=0):
    y, u = pde_call_theta(N, M, theta, rannacher=rannacher)
    S = np.exp(y); mask = (S > 50) & (S < 200)
    return np.max(np.abs(u[mask] - bs_call(S[mask], K, T, r, SIGMA)))


def pde_error(N, M, rannacher=0):
    y, u = pde_call_cn(N, M, rannacher=rannacher)
    S = np.exp(y)
    mask = (S > 50) & (S < 200)
    exact = bs_call(S[mask], K, T, r, SIGMA)
    return np.max(np.abs(u[mask] - exact)), np.interp(np.log(S0), y, u)


# ---------------------------------------------------------------- V.3: implied vol by bisection
def implied_vol(price, S, K, T, r, tol=1e-10):
    lo, hi = 0.0, 1.0 - 1e-12          # sigma = x / (1 - x), x in [0, 1)
    while hi - lo > tol:
        x = 0.5 * (lo + hi)
        if bs_call(S, K, T, r, x / (1 - x)) > price:
            hi = x
        else:
            lo = x
    x = 0.5 * (lo + hi)
    return x / (1 - x)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    exact = bs_call(S0, K, T, r, SIGMA)
    d, g, v = bs_greeks(S0, K, T, r, SIGMA)
    print(f"BS call {exact:.4f}  delta {d:.4f} gamma {g:.5f} vega {v:.3f}")
    (m, s, ci), (ma, sa, cia) = q1_european(rng)
    print(f"I   MC call N=1e6: {m:.4f} +- {1.96*s:.4f}; antithetic {ma:.4f} +- {1.96*sa:.4f}")
    # N for 0.1% relative error at 95%: 1.96 * sd / sqrt(N) = 0.001 * price
    G = rng.standard_normal(10**6)
    pay = np.exp(-r*T)*np.maximum(S0*np.exp((r-.5*SIGMA**2)*T+SIGMA*np.sqrt(T)*G)-K, 0)
    print(f"    payoff sd {pay.std():.3f}; N for 0.1% rel. error ~ {(1.96*pay.std()/(0.001*exact))**2:.2e}")
    for common in (False, True):
        (dm, ds, _), (gm, gs, _) = greeks_bump(np.random.default_rng(SEED), common=common)
        print(f"    bump common={common}: delta {dm:.4f}+-{1.96*ds:.4f} gamma {gm:.5f}+-{1.96*gs:.5f}")
    res = q2_asian(rng)
    print(f"II  Asian plain {res['plain'][0]:.4f} +- {1.96*res['plain'][1]:.4f}")
    for k in ("S_T", "average", "European call", "all three"):
        m, s, ci, f, ft = res[k]
        print(f"    control {k:14s} {m:.4f} +- {1.96*s:.4f}  reduction {f:6.1f}"
              + (f"  theory 1/(1-rho^2) {ft:6.1f}" if ft else ""))
    (dm, ds, _), (cm, cs, _), cf = q3_up_and_out(rng)
    print(f"III UO discrete(12) {dm:.4f}+-{1.96*ds:.4f}  continuous MC {cm:.4f}+-{1.96*cs:.4f}  closed form {cf:.4f}")
    (pm, ps, _), (am, as_, _), (cm, cs, _), fa, fc = q3_down_and_in(rng)
    print(f"    DI discrete plain {pm:.4f}+-{1.96*ps:.4f} antithetic {am:.4f}+-{1.96*as_:.4f} "
          f"conditional {cm:.4f}+-{1.96*cs:.4f}  factors (per path) anti {fa:.1f} cond {fc:.1f}")
    for N, M in [(100, 400), (200, 400), (400, 400), (800, 400)]:
        e, p0 = pde_error(N, M)
        print(f"IV  CN N={N:4d} M={M}: max error {e:.2e}, price at S0 {p0:.4f}")
    for N, M in [(6400, 5), (6400, 10), (6400, 20), (6400, 40)]:
        e, p0 = pde_error(N, M)
        print(f"IV  CN N={N} M={M:4d}: max error {e:.2e}")
    for N, M in [(6400, 5), (6400, 10), (6400, 20), (6400, 40)]:
        e, p0 = pde_error(N, M, rannacher=2)
        print(f"IV  CN + 2 implicit steps N={N} M={M:4d}: max error {e:.2e}")
    beta = 0.5826                      # Broadie-Glasserman-Kou continuity correction
    B_shift = B_UP * np.exp(+beta * SIGMA * np.sqrt(T / D_DATES))   # up barrier moves away
    print(f"    BGK: discrete UO ~ continuous UO with barrier {B_shift:.2f}: "
          f"{up_and_out_call(S0, K, B_shift, T, r, SIGMA):.4f}")
    print(f"V.3 implied vol of {exact:.4f}: {implied_vol(exact, S0, K, T, r):.6f}")


# ---------------------------------------------------------------- Q V: Heston by Monte Carlo (Euler, full truncation)
def heston_calls(strikes, rho=-0.7, eta=0.5, lam=1.0, vbar=0.04, v0=0.04, n=10**5, m=200, seed=SEED):
    """Euler on log S, full truncation on v (MSF S6 p.46 suggests boundary rules)."""
    rng = np.random.default_rng(seed)
    dt = T / m
    X = np.full(n, np.log(S0))
    v = np.full(n, v0)
    for _ in range(m):
        z1 = rng.standard_normal(n)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0.0)
        X += (r - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v += -lam * (vp - vbar) * dt + eta * np.sqrt(vp * dt) * z2
    ST = np.exp(X)
    ST *= S0 * np.exp(r * T) / ST.mean()          # martingale correction of the simulated forward
    out = []
    for k in strikes:                              # OTM options only, as on the market (MSF S5 p.10)
        if k < S0:
            put = np.exp(-r * T) * np.maximum(k - ST, 0).mean()
            out.append(put + S0 - k * np.exp(-r * T))   # call by put-call parity
        else:
            out.append(np.exp(-r * T) * np.maximum(ST - k, 0).mean())
    return np.array(out)


def heston_smile(**kw):
    strikes = np.array([70, 80, 90, 100, 110, 120, 130.0])
    prices = heston_calls(strikes, **kw)
    return strikes, np.array([implied_vol(p, S0, k, T, r) for p, k in zip(prices, strikes)])


if __name__ == "__main__":
    for kw in [dict(rho=-0.7), dict(rho=0.0), dict(rho=0.7), dict(rho=-0.7, eta=0.2), dict(rho=-0.7, eta=0.9)]:
        k, iv = heston_smile(**kw)
        print("V   Heston", kw, " ".join(f"{100*x:5.1f}" for x in iv))


# ---------------------------------------------------------------- Q VI: Merton jumps (MSF S7, TP question VI)
MJ = dict(S=100.0, r=0.05, sig=0.20, K=100.0, T=2.0, lam=2.0, muJ=-0.02, sJ=0.2)


def merton_call(K=None, n_terms=60, p=MJ):
    """Poisson-weighted Black-Scholes prices (MSF Prop 7.14 with lognormal jumps)."""
    from math import exp, factorial
    K = p["K"] if K is None else K
    beta = np.exp(p["muJ"] + 0.5 * p["sJ"] ** 2) - 1          # E[Y]
    lT = p["lam"] * p["T"]
    total = 0.0
    for j in range(n_terms):
        w = exp(-lT) * lT**j / factorial(j)
        sig_j = np.sqrt(p["sig"] ** 2 + j * p["sJ"] ** 2 / p["T"])
        # conditional on N_T=j: log S_T has mean log S + (r - lam beta - sig^2/2)T + j muJ
        S_j = p["S"] * np.exp(-p["lam"] * beta * p["T"] + j * (p["muJ"] + 0.5 * p["sJ"] ** 2))
        total += w * bs_call(S_j, K, p["T"], p["r"], sig_j)
    return float(total)


def merton_mc(n=10**6, p=MJ, seed=SEED):
    rng = np.random.default_rng(seed)
    beta = np.exp(p["muJ"] + 0.5 * p["sJ"] ** 2) - 1
    N = rng.poisson(p["lam"] * p["T"], n)
    J = p["muJ"] * N + p["sJ"] * np.sqrt(N) * rng.standard_normal(n)   # sum of N Gaussian log-jumps
    X = (p["r"] - p["lam"] * beta - 0.5 * p["sig"] ** 2) * p["T"] + p["sig"] * np.sqrt(p["T"]) * rng.standard_normal(n) + J
    pay = np.exp(-p["r"] * p["T"]) * np.maximum(p["S"] * np.exp(X) - p["K"], 0)
    return mc_stats(pay)


if __name__ == "__main__":
    for n in (1, 2, 3, 5, 8, 12, 20, 60):
        print(f"VI.2 Merton series {n:2d} terms: {merton_call(n_terms=n):.6f}")
    m_, se_, _ = merton_mc()
    print("VI.3 Merton MC 1e6: %.4f +/- %.4f (95%%; standard error %.4f)" % (m_, 1.96 * se_, se_))
    print("VI   BS same diffusion vol 20%%: %.4f" % bs_call(100.0, 100.0, 2.0, 0.05, 0.2))
    Ks = np.array([60, 70, 80, 90, 100, 110, 120, 140.0])
    ivs = [implied_vol(merton_call(K=k), 100.0, k, 2.0, 0.05) for k in Ks]
    print("VI.4 Merton smile T=2:", " ".join(f"{int(k)}:{100*v:.1f}" for k, v in zip(Ks, ivs)))
    for T_ in (0.1, 0.5, 2.0):
        p = dict(MJ, T=T_)
        ivs = [implied_vol(merton_call(K=k, p=p), 100.0, k, T_, 0.05) for k in (80.0, 90.0, 100.0, 110.0, 120.0)]
        print(f"VI.4 Merton smile T={T_}:", " ".join(f"{100*v:.1f}" for v in ivs))


# ---------------------------------------------------------------- VII: autocalls (desk extension, not in the TP)
# Black-Scholes, flat vol. Fixing S(0) = 100 (= 100%). Annual observations; the down-and-in put is observed
# at maturity only ("European barrier"), as in many French retail autocalls. Values in % of notional,
# from the holder's side: the bank sells the note, so its P&L is minus these changes.
AC = dict(T=3, sigma=0.20, r=0.03, q=0.03, coupon=0.08, coupon_barrier=0.70, autocall=1.00, put_barrier=0.60)


def autocall_note(spot=100.0, n=400_000, seed=SEED, kind="phoenix", Z=None, **kw):
    """Phoenix with memory: coupon C each year if S >= coupon barrier, missed coupons paid later (memory);
    early redemption at 100% if S >= autocall level (not at maturity).
    Athena: no periodic coupon; on autocall (or at maturity above the autocall level) pays 100% + i*C.
    At maturity, if not called: 100% if S_T >= put barrier, else S_T / S(0) (short down-and-in put).
    Returns value, call probability by date, and the drawn normals (for common random numbers)."""
    p = dict(AC, **kw)
    yrs = int(p["T"])
    if Z is None:
        Z = np.random.default_rng(seed).standard_normal((n, yrs))
    n = Z.shape[0]
    drift = (p["r"] - p["q"] - 0.5 * p["sigma"] ** 2)
    S = spot * np.exp(np.cumsum(drift + p["sigma"] * Z, axis=1)) / 100.0      # in % of the fixing
    alive = np.ones(n, bool)
    value = np.zeros(n)
    missed = np.zeros(n)
    p_call = []
    for i in range(yrs):
        disc = np.exp(-p["r"] * (i + 1))
        x = S[:, i]
        last = i == yrs - 1
        if kind == "phoenix":
            pay_c = alive & (x >= p["coupon_barrier"])
            value += disc * pay_c * p["coupon"] * (1 + missed)
            missed = np.where(alive & ~pay_c, missed + 1, 0.0)
        call = alive & (x >= p["autocall"]) & (not last)
        if kind == "athena":
            athena_pay = alive & (x >= p["autocall"])
            value += disc * athena_pay * p["coupon"] * (i + 1)
        value += disc * call * 1.0
        p_call.append(call.mean())
        alive &= ~call
        if last:
            red = np.where(x >= p["put_barrier"], 1.0, x)
            value += disc * alive * red
    return 100 * value.mean(), p_call, Z


def autocall_greeks(spot=100.0, n=400_000, h=1.0, **kw):
    """Bump and revalue with common random numbers (MSF S3 / Tankov TD4 Ex.2): delta, gamma, vega per vol point."""
    v0, pc, Z = autocall_note(spot, n=n, **kw)
    up, _, _ = autocall_note(spot + h, Z=Z, **kw)
    dn, _, _ = autocall_note(spot - h, Z=Z, **kw)
    sig = dict(AC, **kw)["sigma"]
    kw2 = dict(kw, sigma=sig + 0.01)
    vv, _, _ = autocall_note(spot, Z=Z, **kw2)
    return v0, (up - dn) / (2 * h), (up - 2 * v0 + dn) / h**2, vv - v0, pc


def fair_coupon(target=98.0, kind="phoenix", **kw):
    """Coupon such that the note is worth `target` % (the rest is the bank's margin and costs)."""
    from scipy.optimize import brentq
    Z = np.random.default_rng(SEED).standard_normal((400_000, int(dict(AC, **kw)["T"])))
    return brentq(lambda c: autocall_note(100.0, Z=Z, kind=kind, **dict(kw, coupon=c))[0] - target, 0.0, 0.5)


def decrement_index_note(decrement_points=4.0, n=200_000, steps=36, seed=SEED, **kw):
    """Same Phoenix on a fixed-point decrement index (level 100 at start): the total-return index grows at r,
    and `decrement_points` index points per year are taken off continuously (monthly steps)."""
    p = dict(AC, **kw)
    rng = np.random.default_rng(seed)
    dt = p["T"] / steps
    I = np.full(n, 100.0)
    obs = {int(round(k / dt)): k for k in range(1, int(p["T"]) + 1)}
    path = []
    for j in range(1, steps + 1):
        I = I * np.exp((p["r"] - 0.5 * p["sigma"] ** 2) * dt + p["sigma"] * np.sqrt(dt) * rng.standard_normal(n)) - decrement_points * dt
        I = np.maximum(I, 1e-8)
        if j in obs:
            path.append(I.copy())
    # convert to normals-free evaluation: reuse the payoff logic on the simulated levels
    S = np.column_stack(path) / 100.0
    alive = np.ones(n, bool); value = np.zeros(n); missed = np.zeros(n)
    yrs = int(p["T"])
    for i in range(yrs):
        disc = np.exp(-p["r"] * (i + 1)); x = S[:, i]; last = i == yrs - 1
        pay_c = alive & (x >= p["coupon_barrier"])
        value += disc * pay_c * p["coupon"] * (1 + missed)
        missed = np.where(alive & ~pay_c, missed + 1, 0.0)
        call = alive & (x >= p["autocall"]) & (not last)
        value += disc * call; alive &= ~call
        if last:
            value += disc * alive * np.where(x >= p["put_barrier"], 1.0, x)
    return 100 * value.mean()


def bs_digital(S, K, T, r, sigma, q=0.0):
    d2 = (np.log(S / K) + (r - q - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return np.exp(-r * T) * norm.cdf(d2)


def di_put_european_barrier(S, K, B, T, r, sigma, q=0.0):
    """(K - S_T)^+ paid only if S_T < B <= K: E[(K - S_T) 1{S_T < B}]."""
    d1 = (np.log(S / B) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def greek_profiles(path_prefix="figs/"):
    """Price, delta, gamma, vega (per vol point) against spot for a digital, a European-barrier DI put
    and the Phoenix autocall. Saves three PNG files."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(path_prefix, exist_ok=True)
    spots = np.linspace(40, 140, 101)
    h = 0.5

    def fd(f):
        v = f(spots); up = f(spots + h); dn = f(spots - h)
        return v, (up - dn) / (2 * h), (up - 2 * v + dn) / h**2

    def plot(name, title, v, d, g, vg, marks):
        fig, ax = plt.subplots(1, 4, figsize=(13, 2.9))
        for a, y, t in zip(ax, (v, d, g, vg), ("value", "delta", "gamma", "vega (1 vol pt)")):
            a.plot(spots, y, color="black", lw=1.4)
            for m in marks:
                a.axvline(m, color="0.6", lw=0.8, ls="--")
            a.axhline(0, color="0.8", lw=0.6)
            a.set_title(t, fontsize=10); a.set_xlabel("spot (% of fixing)", fontsize=8); a.tick_params(labelsize=7)
        fig.suptitle(title, fontsize=11); fig.tight_layout()
        fig.savefig(path_prefix + name, dpi=160); plt.close(fig)

    for tau, nm in ((1.0, "digital_1y.png"), (0.1, "digital_1m.png")):
        f = lambda s, sg=0.20: 100 * bs_digital(s, 100.0, tau, 0.03, sg)
        v, d, g = fd(f)
        plot(nm, f"Digital call, strike 100, pays 100, {'1 year' if tau == 1 else 'about 1 month'} to expiry (holder)",
             v, d, g, f(spots, 0.21) - v, [100])
    f = lambda s, sg=0.20: di_put_european_barrier(s, 100.0, 60.0, 3.0, 0.03, sg, 0.03)
    v, d, g = fd(f)
    plot("di_put.png", "Down-and-in put, strike 100, barrier 60 at maturity, 3 years (holder = the bank)",
         v, d, g, f(spots, 0.21) - v, [60, 100])
    # autocall: coarser grid, common random numbers
    sp = np.linspace(45, 135, 31)
    Z = np.random.default_rng(SEED).standard_normal((200_000, 3))
    val = np.array([autocall_note(s, Z=Z)[0] for s in sp])
    up = np.array([autocall_note(s + 2, Z=Z)[0] for s in sp])
    dn = np.array([autocall_note(s - 2, Z=Z)[0] for s in sp])
    vg = np.array([autocall_note(s, Z=Z, sigma=0.21)[0] for s in sp]) - val
    spots_bak = spots
    spots = sp
    plot("autocall.png", "Phoenix autocall at inception, 3y, coupon 8% above 70%, call at 100%, put 60% at maturity (holder)",
         val, (up - dn) / 4, (up - 2 * val + dn) / 4, vg, [60, 70, 100])
    spots = spots_bak


if __name__ == "__main__":
    v, d, g, vg, pc = autocall_greeks()
    print("VII Phoenix 3y (8%% above 70%%, call 100%%, put 60%%): value %.2f%%, delta %.3f, gamma %.4f, vega %.3f per vol pt" % (v, d, g, vg))
    print("VII P(call) at years 1, 2:", " ".join("%.3f" % x for x in pc[:2]))
    for s in (100.0, 85.0, 70.0):
        v, d, g, vg, pc = autocall_greeks(spot=s)
        print("VII spot %5.1f: value %.2f, delta %.3f, vega %.3f, P(call y1) %.3f" % (s, v, d, vg, pc[0]))
    print("VII fair coupon (note worth 98%%): Phoenix %.2f%%, Athena %.2f%%" % (100 * fair_coupon(kind="phoenix"), 100 * fair_coupon(kind="athena")))
    print("VII decrement: Phoenix on index with q=3%%: %.2f; 5%% decrement (q=5%%): %.2f; 4-point decrement: %.2f"
          % (autocall_note()[0], autocall_note(q=0.05)[0], decrement_index_note(4.0, q=0.0)))
    print("VII fair coupon on 5%% decrement: %.2f%%" % (100 * fair_coupon(q=0.05)))
    greek_profiles()
    print("VII figures written to figs/")
    # ---- IV extra: three schemes, Thomas vs scipy, stability, Greeks from the grid
    print("IV  Thomas vs solve_banded, max diff:", float(np.max(np.abs(pde_call_theta(200, 100)[1] - pde_call_theta(200, 100, solver="banded")[1]))))
    dy = 8.0 / 200
    print("IV  explicit Euler, N=200: stable if dt <= dy^2/sigma^2 = %.4f, i.e. M >= %d" % (dy**2 / SIGMA**2, int(np.ceil(T * SIGMA**2 / dy**2))))
    for M_ in (20, 30, 40):
        e = pde_error_theta(200, M_, 0.0)
        print("IV  explicit Euler N=200 M=%d: max error %s" % (M_, "%.2e" % e if np.isfinite(e) else "overflow"))
    for th, name, rn in ((1.0, "implicit", 0), (0.5, "Crank-Nicolson + 2 implicit steps", 2)):
        errs = [pde_error_theta(3200, M_, th, rannacher=rn) for M_ in (10, 20, 40, 80)]
        print("IV  %s, time errors M=10/20/40/80 (N=3200):" % name, " ".join("%.4f" % e for e in errs), " orders:", " ".join("%.2f" % np.log2(errs[k] / errs[k + 1]) for k in range(3)))
    errs = [pde_error_theta(N_, 2000, 1.0) for N_ in (50, 100, 200)]
    print("IV  implicit, space errors N=50/100/200 (M=2000):", " ".join("%.4f" % e for e in errs))
    v, d_, g_, vg = pde_greeks()
    D, G, V = bs_greeks(S0, K, T, r, SIGMA)
    print("IV  Greeks from the PDE grid: price %.4f delta %.4f gamma %.5f vega %.3f | closed form %.4f %.4f %.5f %.3f" % (v, d_, g_, vg, bs_call(S0, K, T, r, SIGMA), D, G, V))
