import os, time, numpy as np, pandas as pd
from scipy import stats
# ===================== CONFIGURATION =====================
# G = grounded in a cited source (see the parameter table); S = swept in sensitivity analysis; A = assumed (also swept where it matters)
CFG = dict(
    dt=0.25,                       # control/simulation step (s)                                        [A]
    n_ap=8, D=250.0, L=2000.0,     # APs, spacing (m), corridor length (m)                              [S: spacing]
    lateral=30.0, M=8,             # AP offset from track (m), antennas per AP                          [A]
    L_track=3000.0,                # length of line before the corridor over which position fixes reach the controller (m) [S]
    Tw=8.0,                        # wake-up time from sleep to serving (s)                             [G+S: 0..32 s]
    r_sleep=0.05,                  # sleep power / active power                                         [S]
    sigma_p=3.0, sigma_v=0.01,     # GNSS position (m) and relative speed error std                     [G: 1-8 m measured; S]
    drift=1.0,                     # position-uncertainty growth during a GNSS outage (m/s)             [A]
    p_out=0.3, t_out=15.0,         # probability and duration (s) of a GNSS outage per pass            [A+S]
    a_max=0.7, a_true=None,        # acceleration bound assumed by the shield / true acceleration bound (None = same) (m/s^2) [A+S]
    noise_model='gauss',           # 'gauss' or 'trunc3' (errors truncated at 3 sigma)
    fc=2.6e9, bw=20e6, ptx_dbm=24.0, pl_exp=3.0, pen_loss_db=20.0,   # link budget (pen. loss 3-28 dB measured)  [G+S]
    noise_dbm=-96.0, se_cap=7.41, rmin=20.0, scs=30e3,
    k_shield=2.0, eps_mult=3.0,    # practical shield margin (sigmas); bound shield uses eps = eps_mult*sigma
)
REGIMES = {'slow': (15., 35.), 'medium': (30., 60.), 'fast': (60., 97.), 'mixed': (15., 97.)}   # m/s (54-349 km/h)
AP_X = lambda c: c['D']/2 + c['D'] * np.arange(c['n_ap'])

def cell_idx(x, c): return np.clip(np.floor(x / c['D']), 0, c['n_ap'] - 1).astype(int)
def wsteps(c): return int(round(c['Tw'] / c['dt']))
# ===================== PASS GENERATOR (vectorised over B train passes) =====================
def gen_passes(B, regime, c, seed, adversarial=False):
    rng = np.random.default_rng(seed); dt = c['dt']; n = c['n_ap']; L = c['L']
    vlo, vhi = REGIMES[regime]; a_max = c['a_max']; Tw = c['Tw']; a_tr = c['a_max'] if c.get('a_true') is None else c['a_true']
    vcap_hi = 1.2 if not adversarial else 10.0
    T_ = Tw + 2*dt
    L_pre = max(c['L_track'], vhi*1.2*T_ + 0.5*max(a_max, a_tr)*T_**2 + 60.0)        # start far enough back that the clairvoyant bound can pre-wake
    Tn = int(np.ceil((L_pre + L + 300.0) / (0.8*vlo) / dt)) + 5
    v0 = rng.uniform(vlo, vhi, B)
    if adversarial: v0 = np.linspace(vlo, vhi, B)
    v = np.zeros((B, Tn)); x = np.zeros((B, Tn)); v[:, 0] = v0; x[:, 0] = -L_pre
    a = np.zeros(B)
    for t in range(Tn - 1):
        if adversarial: a = np.full(B, a_tr)
        else: a = np.clip(0.9*a + rng.normal(0, a_tr/4, B), -a_tr, a_tr)
        v[:, t+1] = np.clip(v[:, t] + a*dt, 0.8*v0, vcap_hi*v0)
        x[:, t+1] = x[:, t] + 0.5*(v[:, t] + v[:, t+1])*dt
    tracked = (x >= -c['L_track']) & (x <= L + 200.0); in_corr = (x >= 0) & (x <= L); alive = x <= L + 200.0
    sp, sv = c['sigma_p'], c['sigma_v']
    def noise(s, shape):
        z = rng.standard_normal(shape)
        if c['noise_model'] == 'trunc3': z = np.clip(z, -3, 3)
        return z * s
    if adversarial:                                                      # worst-case direction: position lags, speed under-estimated
        e_p = np.full((B, Tn), -c['eps_mult']*sp); e_v = np.full((B, Tn), -c['eps_mult']*sv)
    else:
        e_p = noise(sp, (B, Tn)); e_v = noise(sv, (B, Tn))
    xh = x + e_p; vh = v*(1 + e_v); tau = np.zeros((B, Tn))
    has_out = (rng.random(B) < c['p_out']) if not adversarial else np.ones(B, bool)
    first = np.argmax(tracked, axis=1); cnt = tracked.sum(1); nst = int(round(c['t_out']/dt))
    st = first + 4 + np.floor(rng.random(B) * np.maximum(cnt - nst - 6, 1)).astype(int)
    if adversarial: st = first + 4 + (cnt - nst - 6)//2
    idx = np.arange(Tn)[None, :]; om = has_out[:, None] & (idx >= st[:, None]) & (idx < st[:, None] + nst)
    for t in range(1, Tn):
        m = om[:, t]
        xh[:, t] = np.where(m, xh[:, t-1] + vh[:, t-1]*dt, xh[:, t]); vh[:, t] = np.where(m, vh[:, t-1], vh[:, t])
        tau[:, t] = np.where(m, tau[:, t-1] + dt, 0.0)
    ap_x = AP_X(c); d = np.sqrt((x[:, :, None] - ap_x[None, None, :])**2 + c['lateral']**2)
    pl = 20*np.log10(c['fc']) - 147.55 + 10*c['pl_exp']*np.log10(d) + c['pen_loss_db']
    S = (10**((c['ptx_dbm'] - pl)/10) * c['M'] * tracked[:, :, None]).astype(np.float32)
    eps_ici = (np.pi * v * c['fc'] / 3e8 / c['scs'])**2 / 3.0
    return dict(B=B, Tn=Tn, x=x, v=v, xh=xh, vh=vh, tau=tau, tracked=tracked, in_corr=in_corr, alive=alive, S=S, eps_ici=eps_ici,
                nearest=cell_idx(x, c), regime=regime)
# ===================== POLICIES AND PLANT =====================
def commands(policy, P_, c, t, da=None):
    n = c['n_ap']; ap_x = AP_X(c); B = P_['B']; ii = np.arange(n)[None, :]
    tr = P_['tracked'][:, t]
    xh, vh, tau = P_['xh'][:, t], P_['vh'][:, t], P_['tau'][:, t]; T = c['Tw'] + c['dt']
    if policy == 'Always-On': return np.ones((B, n), bool)
    if policy == 'Oracle':
        cmd = np.zeros((B, n), bool); rows = np.arange(B)
        for j in range(wsteps(c) + 1):
            s = min(t + j, P_['Tn'] - 1); m = P_['in_corr'][:, s]
            cmd[rows[m], P_['nearest'][m, s]] = True
        return cmd
    if policy == 'Reactive':
        m3 = c['eps_mult']*c['sigma_p']          # same position-noise allowance at the corridor ends, so Reactive is not handicapped by noise alone
        inx = tr & (xh >= -m3) & (xh <= c['L'] + m3); cmd = np.zeros((B, n), bool); cmd[np.arange(B)[inx], cell_idx(xh[inx], c)] = True; return cmd
    if policy.startswith('Heuristic'):
        d_, b_ = da if isinstance(da, tuple) else (da, c['D']/2)
        a = ap_x[None, :] - xh[:, None]; return tr[:, None] & (a <= d_) & (a >= -b_)
    if policy.startswith('Shield-margin'):                                   # measured-speed look-ahead plus an empirically tuned distance margin
        lo, hi = xh - da, xh + vh*T + da
        need = tr & (hi >= 0) & (lo <= c['L'])
        return need[:, None] & (ii >= cell_idx(np.maximum(lo, 0), c)[:, None]) & (ii <= cell_idx(hi, c)[:, None])
    if policy.startswith('Shield'):
        if 'bound' in policy:
            ev = c['eps_mult']*c['sigma_v']; ep = c['eps_mult']*c['sigma_p']
            eff = ep + ev*vh/(1-ev)*tau + 0.5*c['a_max']*tau**2
            D_ = (vh/(1-ev) + c['a_max']*tau)*T + 0.5*c['a_max']*T**2
            lo, hi = xh - eff, xh + eff + D_
        else:
            k = 0.0 if 'k=0' in policy else c['k_shield']; sg = c['sigma_p'] + c['drift']*tau
            lo = xh - k*sg; hi = xh + vh*T*(1 + k*c['sigma_v']) + k*sg
        need = tr & (hi >= 0) & (lo <= c['L'])
        return need[:, None] & (ii >= cell_idx(np.maximum(lo, 0), c)[:, None]) & (ii <= cell_idx(hi, c)[:, None])
    raise ValueError(policy)

def run(policy, P_, c, da=None):
    B, Tn, n = P_['B'], P_['Tn'], c['n_ap']; dt = c['dt']; w = wsteps(c); rows = np.arange(B)
    act = np.ones((B, n), bool) if policy == 'Always-On' else np.zeros((B, n), bool); left = np.zeros((B, n), int)
    noise = 10**(c['noise_dbm']/10); energy = np.zeros(B); vrate = np.zeros(B); vav = np.zeros(B); nwake = np.zeros(B)
    for t in range(Tn):
        cmd = commands(policy, P_, c, t, da)
        start = cmd & ~act & (left == 0); nwake += start.sum(1)
        if w == 0: act = act | start
        else: left = np.where(start, w, left)
        act = act & cmd; left = np.where(cmd, left, 0)
        pending = left > 0; on = act | pending
        energy += P_['alive'][:, t] * (on.sum(1) + c['r_sleep']*(n - on.sum(1))) * dt
        ssum = (P_['S'][:, t, :] * act).sum(1); sinr = ssum / (noise + P_['eps_ici'][:, t]*ssum)
        rate = c['bw'] * np.minimum(np.log2(1 + sinr), c['se_cap']) / 1e6
        ic = P_['in_corr'][:, t]; vrate += ic & (rate < c['rmin']); vav += ic & ~act[rows, P_['nearest'][:, t]]
        left = np.maximum(left - 1, 0); act = act | (pending & (left == 0))
    return dict(energy=energy, viol_rate_s=vrate*dt, viol_avail_s=vav*dt, nwake=nwake)

def tune_da(P_, c, crit=0.001, grid=None, behinds=(150.0, 250.0)):
    """Fixed-distance heuristic: choose (wake distance, behind margin) with service-floor violation probability <= crit on the
    dev passes and the lowest energy. Wake distance found by bisection over a grid (violations fall as the distance grows)."""
    grid = np.arange(0, 3001, 25.0) if grid is None else grid; best = None
    for b in behinds:
        pv = lambda i: float((run('Heuristic', P_, c, da=(grid[i], b))['viol_rate_s'] > 0).mean())
        lo, hi = 0, len(grid) - 1
        if pv(hi) > crit: continue
        while lo < hi:
            mid = (lo + hi)//2
            if pv(mid) <= crit: hi = mid
            else: lo = mid + 1
        e = float(run('Heuristic', P_, c, da=(grid[lo], b))['energy'].mean())
        if best is None or e < best[0]: best = (e, (float(grid[lo]), float(b)))
    return best[1] if best else (float(grid[-1]), float(behinds[-1]))

def tune_margin(P_, c, crit=0.001, grid=None):
    """Distance margin m (m) for the measured-speed look-ahead rule: smallest m with service-violation probability <= crit on dev passes."""
    grid = np.arange(0, 1501, 10.0) if grid is None else grid; lo, hi = 0, len(grid) - 1
    pv = lambda i: float((run('Shield-margin', P_, c, da=grid[i])['viol_rate_s'] > 0).mean())
    if pv(hi) > crit: return float(grid[hi])
    while lo < hi:
        mid = (lo + hi)//2
        if pv(mid) <= crit: hi = mid
        else: lo = mid + 1
    return float(grid[lo])

def cp_ci(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha/2, k, n - k + 1); hi = 1.0 if k == n else stats.beta.ppf(1 - alpha/2, k + 1, n - k); return lo, hi

def evaluate(P_, c, policies, da_map, oracle=None):
    """One row per policy: violation probabilities (exact 95% CI), violation seconds and energy excess over the clairvoyant bound."""
    o = run('Oracle', P_, c) if oracle is None else oracle; rows = []
    for pol in policies:
        r = o if pol == 'Oracle' else run(pol, P_, c, da=da_map.get(pol))
        nv = int((r['viol_avail_s'] > 0).sum()); nvr = int((r['viol_rate_s'] > 0).sum()); B = P_['B']
        ex = r['energy'] - o['energy']
        rows.append(dict(policy=pol, regime=P_['regime'], Tw=c['Tw'], N=B, p_avail_viol=nv/B, p_avail_lo=cp_ci(nv, B)[0], p_avail_hi=cp_ci(nv, B)[1],
                         p_rate_viol=nvr/B, mean_viol_s=float(r['viol_rate_s'].mean()), energy=float(r['energy'].mean()),
                         excess_pct=100*float(ex.mean()/o['energy'].mean()), excess_ci=100*1.96*float(ex.std(ddof=1)/np.sqrt(B)/o['energy'].mean()),
                         wakes_per_pass=float(r['nwake'].mean())))
    return pd.DataFrame(rows), o


def need_track(c, vhi):
    """Smallest tracked-zone length for which the safety theorem applies (worst-case look-ahead distance, outage excluded)."""
    ev = c['eps_mult']*c['sigma_v']; T = c['Tw'] + c['dt']
    return float(np.ceil((vhi*1.2/(1-ev))*T + 0.5*c['a_max']*T**2 + c['eps_mult']*c['sigma_p'] + 25.0))