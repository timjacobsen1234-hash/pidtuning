import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import streamlit as st

# =========================================================
# Helpers
# =========================================================
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

def eu_to_pct(x_eu, lrv, urv):
    span = (urv - lrv)
    if abs(span) < 1e-12:
        span = 1.0
    return 100.0 * (x_eu - lrv) / span


def fmt(x, nd=3):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)

# =========================================================
# Metrics
# =========================================================
def metrics_servo(t_min, sp_eu, pv_eu, op_pct, t_step_min, band=0.02):
    t = np.asarray(t_min); sp = np.asarray(sp_eu); pv = np.asarray(pv_eu); op = np.asarray(op_pct)
    k0 = int(np.searchsorted(t, t_step_min, side="left"))
    k0 = min(max(k0, 0), len(t)-1)

    sp0 = sp[k0-1] if k0 > 0 else sp[0]
    sp1 = sp[-1]
    step = sp1 - sp0
    eps = 1e-12
    step_abs = abs(step) if abs(step) > eps else eps

    n_tail = max(int(0.1 * len(t)), 5)
    pv_final = float(np.mean(pv[-n_tail:]))

    if step >= 0:
        pv_peak = float(np.max(pv[k0:])) if k0 < len(pv) else float(np.max(pv))
        overshoot = max(0.0, (pv_peak - sp1) / step_abs * 100.0)
    else:
        pv_min = float(np.min(pv[k0:])) if k0 < len(pv) else float(np.min(pv))
        overshoot = max(0.0, (sp1 - pv_min) / step_abs * 100.0)

    target10 = sp0 + 0.1 * step
    target90 = sp0 + 0.9 * step
    rising = step >= 0

    def first_cross(y, target, start, rising=True):
        if rising:
            for k in range(start, len(y)):
                if y[k] >= target:
                    return k
        else:
            for k in range(start, len(y)):
                if y[k] <= target:
                    return k
        return None

    k10 = first_cross(pv, target10, k0, rising=rising)
    k90 = first_cross(pv, target90, k0, rising=rising)
    rise = None
    if k10 is not None and k90 is not None and k90 >= k10:
        rise = float(t[k90] - t[k10])

    tol = band * step_abs
    settling = None
    in_band = np.abs(pv - sp1) <= tol
    for k in range(k0, len(t)):
        if np.all(in_band[k:]):
            settling = float(t[k] - t_step_min)
            break

    dt = np.diff(t)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    e = sp - pv
    e_post = e[k0:]
    t_post = t[k0:] - t_step_min
    dt_post = dt[k0:]
    iae = float(np.sum(np.abs(e_post) * dt_post))
    ise = float(np.sum((e_post**2) * dt_post))
    itae = float(np.sum((np.abs(e_post) * t_post) * dt_post))

    sse = float(sp1 - pv_final)

    return {
        "Overshoot [%]": overshoot,
        "Rise time [min]": rise,
        "Settling time [min]": settling,
        "Steady-state error [EU]": sse,
        "IAE [EU·min]": iae,
        "ISE [EU²·min]": ise,
        "ITAE [EU·min²]": itae,
        "Max OP [%]": float(np.max(op)),
        "Min OP [%]": float(np.min(op)),
    }

def metrics_disturbance(t_min, sp_eu, pv_eu, op_pct, t_step_min, band=0.02):
    t = np.asarray(t_min); sp = np.asarray(sp_eu); pv = np.asarray(pv_eu); op = np.asarray(op_pct)
    k0 = int(np.searchsorted(t, t_step_min, side="left"))
    k0 = min(max(k0, 0), len(t)-1)

    sp1 = sp[-1]
    dev = pv - sp1
    max_dev = float(np.max(np.abs(dev[k0:])) if k0 < len(dev) else np.max(np.abs(dev)))

    tol = band * max(1e-6, max_dev)
    settling = None
    in_band = np.abs(dev) <= tol
    for k in range(k0, len(t)):
        if np.all(in_band[k:]):
            settling = float(t[k] - t_step_min)
            break

    dt = np.diff(t)
    dt = np.append(dt, dt[-1] if len(dt) else 0.0)
    e = sp - pv
    e_post = e[k0:]
    t_post = t[k0:] - t_step_min
    dt_post = dt[k0:]
    iae = float(np.sum(np.abs(e_post) * dt_post))
    ise = float(np.sum((e_post**2) * dt_post))
    itae = float(np.sum((np.abs(e_post) * t_post) * dt_post))

    return {
        "Max deviation [EU]": max_dev,
        "Recovery time [min]": settling,
        "IAE [EU·min]": iae,
        "ISE [EU²·min]": ise,
        "ITAE [EU·min²]": itae,
        "Max OP [%]": float(np.max(op)),
        "Min OP [%]": float(np.min(op)),
    }

def suggest_pid_changes(model_type, tau, dead, after_params, m_after):
    """
    Gibt konkrete Vorschläge für neue Parameter basierend auf Kennzahlen.
    after_params: dict mit Kc, Ti, Td, eq, reverse, d_filter
    m_after: dict Kennzahlen aus metrics_servo/metrics_disturbance
    """
    Kc = float(after_params["Kc"])
    Ti = float(after_params["Ti"])
    Td = float(after_params["Td"])
    eq = str(after_params["eq"])
    d_filter = float(after_params["d_filter"])

    rec = []
    new = dict(Kc=Kc, Ti=Ti, Td=Td, eq=eq, d_filter=d_filter)

    # ---- Regeln (Servo / SP-Step) ----
    overshoot = m_after.get("Overshoot [%]", None)
    rise = m_after.get("Rise time [min]", None)
    settling = m_after.get("Settling time [min]", None)
    sse = m_after.get("Steady-state error [EU]", None)

    # 1) Stationärer Fehler
    if sse is not None and abs(sse) > 0.02:  # 0.02 EU als pragmatische Schwelle
        rec.append(f"- **Stationärer Fehler** ist {sse:.3f} EU → Integrator wirkt zu schwach oder OP ist begrenzt.")
        if Ti > 1e-9:
            new["Ti"] = max(0.7 * Ti, 0.05)  # schneller integrieren
            rec.append(f"  → Vorschlag: **Ti kleiner**: {Ti:.3f} → **{new['Ti']:.3f} min**")
        else:
            rec.append("  → Vorschlag: **PI/PID verwenden** (Ti > 0 setzen), sonst bleibt Offset.")

    # 2) Overshoot
    if overshoot is not None:
        if overshoot > 10:
            rec.append(f"- **Overshoot** ist {overshoot:.1f}% → Regler zu aggressiv.")
            new["Kc"] = 0.7 * Kc
            new["Ti"] = 1.3 * Ti if Ti > 1e-9 else Ti
            rec.append(f"  → Vorschlag: **Kc reduzieren**: {Kc:.4f} → **{new['Kc']:.4f}**")
            if Ti > 1e-9:
                rec.append(f"  → Vorschlag: **Ti erhöhen**: {Ti:.3f} → **{new['Ti']:.3f} min**")
        elif 5 < overshoot <= 10:
            rec.append(f"- **Overshoot** ist {overshoot:.1f}% → leicht zu aggressiv.")
            new["Kc"] = 0.85 * Kc
            rec.append(f"  → Vorschlag: **Kc etwas reduzieren**: {Kc:.4f} → **{new['Kc']:.4f}**")

    # 3) Einschwingzeit / „Schwingen“
    if settling is not None and tau > 1e-9:
        if settling > 8.0 * tau:
            rec.append(f"- **Settling Time** ist {settling:.2f} min (>> 8·Tau={8*tau:.2f}) → langsam/Schwingen möglich.")
            # wenn Overshoot auch hoch: dämpfen, sonst aggressiver machen
            if overshoot is not None and overshoot > 5:
                new["Kc"] = min(new["Kc"], 0.85 * Kc)
                rec.append(f"  → Vorschlag: **Kc reduzieren**: {Kc:.4f} → **{new['Kc']:.4f}**")
                # D hinzufügen, falls noch kein D
                if Td < 1e-6 and model_type == "PT2":
                    new["Td"] = 0.15 * tau
                    rec.append(f"  → Vorschlag: **D ergänzen** (bei Schwingen): Td = **{new['Td']:.3f} min**")
                    if eq in ("EqA", "EqD", "EqE"):
                        new["eq"] = "EqB"  # D on PV ist meist robuster
                        rec.append(f"  → Vorschlag: **EQ auf EqB** (D auf PV, meist robuster): {eq} → **{new['eq']}**")
                    if d_filter <= 1e-9:
                        new["d_filter"] = 0.1 * new["Td"]
                        rec.append(f"  → Vorschlag: **D-Filter** ≈ 0.1·Td: **{new['d_filter']:.3f} min**")
            else:
                # zu träge, aber nicht overshoot-lastig
                new["Kc"] = 1.15 * Kc
                rec.append(f"  → Vorschlag: **Kc erhöhen** (schneller): {Kc:.4f} → **{new['Kc']:.4f}**")

    # 4) Rise time sehr träge (ohne große Überschwinger)
    if rise is not None and tau > 1e-9:
        if rise > 3.0 * tau and (overshoot is None or overshoot < 5):
            rec.append(f"- **Rise Time** ist {rise:.2f} min (> 3·Tau={3*tau:.2f}) und Overshoot klein → Regler eher zu träge.")
            new["Kc"] = max(new["Kc"], 1.2 * Kc)
            rec.append(f"  → Vorschlag: **Kc erhöhen**: {Kc:.4f} → **{new['Kc']:.4f}**")
            if Ti > 1e-9:
                new["Ti"] = 0.85 * Ti
                rec.append(f"  → Vorschlag: **Ti etwas kleiner**: {Ti:.3f} → **{new['Ti']:.3f} min**")

    # fallback
    if not rec:
        rec.append("- Kennzahlen sehen insgesamt stabil aus. Nächster Schritt wäre Feintuning über **Kc ±10%** oder Zielvorgaben (Overshoot/Settling).")

    return rec, new

# =========================================================
# Deadtime (minutes)
# =========================================================
class DeadTimeMin:
    def __init__(self, dead_min: float, dt_min: float, init: float = 0.0):
        dt_min = max(dt_min, 1e-12)
        self.n = int(round(max(dead_min, 0.0) / dt_min))
        self.buf = deque([init] * self.n, maxlen=self.n) if self.n > 0 else None

    def step(self, u: float) -> float:
        if self.n <= 0:
            return u
        self.buf.append(u)
        return self.buf[0]

# =========================================================
# Aspen/dmcplus models in MINUTES
# gain is EU/%OP
# =========================================================
class PT1_Aspen_Min:
    def __init__(self, gain: float, tau_min: float, dead_min: float, dt_min: float, y0: float = 0.0, u0: float = 0.0):
        self.K = float(gain)
        self.tau = max(float(tau_min), 1e-12)
        self.dt = float(dt_min)
        self.y = float(y0)
        self.delay = DeadTimeMin(dead_min, dt_min, init=u0)

    def step(self, u: float) -> float:
        u_d = self.delay.step(float(u))
        dy = (-self.y + self.K * u_d) / self.tau
        self.y += dy * self.dt
        return self.y

class PT2_AspenSecondOrder_Min:
    def __init__(self, gain: float, tau_min: float, damp: float, dead_min: float, dt_min: float, y0: float = 0.0, u0: float = 0.0):
        self.K = float(gain)
        self.tau = max(float(tau_min), 1e-12)
        self.zeta = float(damp)
        self.dt = float(dt_min)
        self.y = float(y0)
        self.ydot = 0.0
        self.delay = DeadTimeMin(dead_min, dt_min, init=u0)

    def step(self, u: float) -> float:
        u_d = self.delay.step(float(u))
        tau = self.tau
        z = self.zeta
        yddot = (self.K/(tau**2))*u_d - (2*z/tau)*self.ydot - (1/(tau**2))*self.y
        self.ydot += yddot * self.dt
        self.y += self.ydot * self.dt
        return self.y

# =========================================================
# Honeywell EqA..EqE PID in MINUTES, PV% domain
# Output is delta OP% around 0; OP0 is handled outside as bias.
# =========================================================
class HoneywellPID_Min_PVpct:
    def __init__(self, eq: str, Kc: float, Ti_min: float, Td_min: float, dt_min: float,
                 reverse: bool = False, d_filter_min: float = 0.0):
        self.eq = eq
        self.Kc = -float(Kc) if reverse else float(Kc)
        self.Ti = max(float(Ti_min), 0.0)
        self.Td = max(float(Td_min), 0.0)
        self.dt = max(float(dt_min), 1e-12)
        self.d_filter = max(float(d_filter_min), 0.0)

        self.i = 0.0
        self.prev_e = 0.0
        self.prev_pv = 0.0
        self.d_f = 0.0

    def _p_sig(self, e, pv_pct):
        if self.eq in ("EqA", "EqB", "EqE"):
            return e
        if self.eq == "EqC":
            return -pv_pct
        if self.eq == "EqD":
            return 0.0
        return e

    def step(self, sp_pct: float, pv_pct: float):
        e = float(sp_pct - pv_pct)

        if self.eq == "EqA":
            use_i = True; d_on_pv = False; use_d = self.Td > 1e-12
        elif self.eq == "EqB":
            use_i = True; d_on_pv = True;  use_d = self.Td > 1e-12
        elif self.eq == "EqC":
            use_i = True; d_on_pv = True;  use_d = self.Td > 1e-12
        elif self.eq == "EqD":
            use_i = True; d_on_pv = False; use_d = False
        elif self.eq == "EqE":
            use_i = False; d_on_pv = False; use_d = False
        else:
            use_i = True; d_on_pv = True;  use_d = self.Td > 1e-12

        p_sig = self._p_sig(e, pv_pct)
        up = self.Kc * p_sig

        ui = 0.0
        if use_i and self.Ti > 1e-12:
            self.i += (self.Kc / self.Ti) * e * self.dt
            ui = self.i

        ud = 0.0
        if use_d:
            if d_on_pv:
                raw = -self.Kc * self.Td * (pv_pct - self.prev_pv) / self.dt
            else:
                raw =  self.Kc * self.Td * (e - self.prev_e) / self.dt

            if self.d_filter > 1e-12:
                a = self.dt / (self.d_filter + self.dt)
                self.d_f += a * (raw - self.d_f)
                ud = self.d_f
            else:
                ud = raw

        self.prev_e = e
        self.prev_pv = float(pv_pct)

        return up + ui + ud

    def bumpless_init(self, sp_pct: float, pv_pct: float):
        e0 = float(sp_pct - pv_pct)
        self.prev_e = e0
        self.prev_pv = float(pv_pct)
        self.d_f = 0.0

        if self.eq == "EqE":
            return
        if self.eq == "EqD":
            self.i = 0.0
            return

        p_sig0 = self._p_sig(e0, pv_pct)
        if self.Ti > 1e-12:
            self.i = -self.Kc * p_sig0
        else:
            self.i = 0.0

# =========================================================
# IMC recommendations in PV% domain
# Convert process gain EU/%OP -> %PV/%OP via PV span
# =========================================================
def imc_lambda(tau, dead, mode):
    if mode == "conservative":
        return 3.0 * tau
    if mode == "normal":
        return max(2.0 * tau, 2.0 * dead)
    if mode == "aggressive":
        return 1.0 * tau
    raise ValueError("mode")

def imc_tune(model_type, gain_eu_per_op, tau, dead, pv_span_eu, mode="normal", controller_type="PI", damp=1.0):
    """
    IMC/SIMC-Tuning für ideale (ISA) PID-Form, Prozessgain in %PV/%OP.
    PT1:  Kc = tau/(K(λ+θ)), Ti = tau
    PT2 (tau²s² + 2ζ·tau·s + 1):
      PID: Kc = 2ζ·tau/(K(λ+θ)), Ti = 2ζ·tau, Td = tau/(2ζ)
      PI : ζ>=1 → Half-Rule (SIMC) auf reale Zeitkonstanten, ζ<1 → PID-Formel ohne D
    """
    lam = imc_lambda(tau, dead, mode)
    Kpct = 0.0 if abs(pv_span_eu) < 1e-12 else (100.0 * gain_eu_per_op / pv_span_eu)  # %PV/%OP
    if abs(Kpct) < 1e-12:
        return 0.0, max(tau, 0.0), 0.0, lam

    z = max(float(damp), 1e-6)
    if model_type == "PT1":
        Kc = tau / (Kpct * (lam + dead)); Ti = tau; Td = 0.0
    elif controller_type == "PID":
        Kc = 2.0 * z * tau / (Kpct * (lam + dead)); Ti = 2.0 * z * tau; Td = tau / (2.0 * z)
    elif z >= 1.0:
        r = np.sqrt(z * z - 1.0)
        t1, t2 = tau * (z + r), tau * (z - r)
        t1_eff, dead_eff = t1 + 0.5 * t2, dead + 0.5 * t2
        Kc = t1_eff / (Kpct * (lam + dead_eff)); Ti = min(t1_eff, 4.0 * (lam + dead_eff)); Td = 0.0
    else:
        Kc = 2.0 * z * tau / (Kpct * (lam + dead)); Ti = 2.0 * z * tau; Td = 0.0

    return Kc, Ti, Td, lam

# =========================================================
# Modell-Identifikation aus Sprungtest (offener Regelkreis)
# Fit von PT1/PT2 + Totzeit an gemessene OP/PV-Daten
# =========================================================
def _expm(A):
    """Matrixexponential (Scaling & Squaring + Taylor), reicht für kleine Matrizen."""
    nrm = np.max(np.sum(np.abs(A), axis=1))
    s = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0 else 0
    As = A / (2.0 ** s)
    E = np.eye(A.shape[0]); term = np.eye(A.shape[0])
    for k in range(1, 20):
        term = term @ As / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E

def simulate_open_loop(model_type, K, tau, dead, damp, t, u_dev):
    """Offener Kreis in Abweichungsgrößen, ZOH-diskretisiert, Totzeit per Interpolation."""
    t = np.asarray(t, float); u_dev = np.asarray(u_dev, float)
    dt = float(np.median(np.diff(t)))
    u_d = np.interp(t - dead, t, u_dev, left=0.0)
    tau = max(tau, 1e-9)
    if model_type == "PT1":
        A = np.array([[-1.0 / tau]]); B = np.array([K / tau])
    else:
        z = max(damp, 1e-6)
        A = np.array([[0.0, 1.0], [-1.0 / tau**2, -2.0 * z / tau]])
        B = np.array([0.0, K / tau**2])
    Ad = _expm(A * dt)
    Bd = np.linalg.solve(A, (Ad - np.eye(len(B))) @ B)
    x = np.zeros(len(B)); y = np.zeros(len(t))
    for k in range(1, len(t)):
        x = Ad @ x + Bd * u_d[k - 1]
        y[k] = x[0]
    return y

def _nelder_mead(f, x0, step, iters=400, tol=1e-10):
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals); pts = [pts[i] for i in order]; vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + tol):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1]); fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0]); vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]

def identify_model(t, op, pv, model_type="PT1", max_points=600):
    """
    Liefert dict(gain, tau, dead, damp, r2, t, pv_meas, pv_fit).
    t in min, op in %, pv in EU. Startwerte = Ruhewerte am Anfang der Messung.
    """
    t = np.asarray(t, float); op = np.asarray(op, float); pv = np.asarray(pv, float)
    ok = np.isfinite(t) & np.isfinite(op) & np.isfinite(pv)
    t, op, pv = t[ok], op[ok], pv[ok]
    idx = np.argsort(t); t, op, pv = t[idx], op[idx], pv[idx]
    if len(t) < 10 or t[-1] <= t[0]:
        raise ValueError("Zu wenige gültige Datenpunkte (mind. 10 benötigt).")

    # auf äquidistantes Raster bringen
    n = int(min(max_points, max(len(t), 50)))
    tg = np.linspace(t[0], t[-1], n)
    opg = np.interp(tg, t, op); pvg = np.interp(tg, t, pv)
    tg = tg - tg[0]

    n0 = max(3, n // 50)
    u0, y0 = float(np.mean(opg[:n0])), float(np.mean(pvg[:n0]))
    du, dy = opg - u0, pvg - y0
    if np.max(np.abs(du)) < 1e-9:
        raise ValueError("OP ändert sich nicht – kein Sprung in den Daten erkennbar.")

    # Startwerte aus Sprungantwort
    n_tail = max(3, n // 10)
    du_end = float(np.mean(du[-n_tail:])) or float(du[np.argmax(np.abs(du))])
    K0 = float(np.mean(dy[-n_tail:])) / du_end if abs(du_end) > 1e-9 else 1.0
    k_step = int(np.argmax(np.abs(du) > 0.5 * np.max(np.abs(du))))
    t_step = tg[k_step]
    dy_end = float(np.mean(dy[-n_tail:]))
    def t_frac(f):
        if abs(dy_end) < 1e-12:
            return None
        hit = np.where((dy / dy_end) >= f)[0]
        hit = hit[hit >= k_step]
        return float(tg[hit[0]]) if len(hit) else None
    t05, t63 = t_frac(0.05), t_frac(0.632)
    span_t = tg[-1]
    dead0 = max((t05 - t_step) if t05 is not None else 0.05 * span_t, 0.0)
    tau0 = max((t63 - t_step - dead0) if t63 is not None else 0.2 * span_t, 0.02 * span_t)
    if model_type == "PT2":
        tau0 *= 0.5

    def unpack(p):
        K = p[0]; tau = np.exp(p[1]); dead = abs(p[2])
        z = np.exp(p[3]) if model_type == "PT2" else 1.0
        return K, tau, dead, z

    def cost(p):
        K, tau, dead, z = unpack(p)
        if dead > span_t or tau > 50 * span_t:
            return 1e30
        e = simulate_open_loop(model_type, K, tau, dead, z, tg, du) - dy
        return float(np.dot(e, e))

    x0 = [K0, np.log(tau0), dead0] + ([0.0] if model_type == "PT2" else [])
    step = [0.3 * abs(K0) + 1e-3, 0.5, 0.1 * span_t + 1e-3] + ([0.5] if model_type == "PT2" else [])
    best, fbest = None, np.inf
    for _ in range(3):  # Neustarts gegen lokale Minima
        x, fx = _nelder_mead(cost, x0 if best is None else best, step)
        if fx < fbest - 1e-12:
            best, fbest = x, fx
        else:
            break

    K, tau, dead, z = unpack(best)
    y_fit = simulate_open_loop(model_type, K, tau, dead, z, tg, du) + y0
    ss_tot = float(np.sum((pvg - np.mean(pvg)) ** 2))
    r2 = 1.0 - fbest / ss_tot if ss_tot > 1e-12 else float("nan")
    return dict(gain=float(K), tau=float(tau), dead=float(dead), damp=float(z), r2=float(r2),
                t=tg, op=opg, pv_meas=pvg, pv_fit=y_fit)

# =========================================================
# Simulation
# OP(t) = clamp(OP0 + PID_delta + OP_dist, OPmin, OPmax)
# Modes:
#  - "SP": SP step, no OP disturbance
#  - "OP": SP constant, OP disturbance step
# =========================================================
def simulate_case(
    model_type: str,
    gain_eu_per_op: float, tau_min: float, dead_min: float, damp: float,
    pv_lrv: float, pv_urv: float,
    op_min: float, op_max: float,
    eq: str, Kc: float, Ti_min: float, Td_min: float, reverse: bool, d_filter_min: float,
    dt_min: float, t_end_min: float,
    test_mode: str,                 # "SP" or "OP"
    sp0_eu: float, sp_step_eu: float,
    op0_pct: float, op_step_pct: float,
    t_step_min: float
):
    dt_min = max(float(dt_min), 1e-12)
    n = int(t_end_min / dt_min) + 1
    t = np.linspace(0, t_end_min, n)

    sp = np.ones(n) * float(sp0_eu)
    op_dist = np.zeros(n)

    if test_mode == "SP":
        sp[t >= float(t_step_min)] = float(sp0_eu) + float(sp_step_eu)
    else:
        op_dist[t >= float(t_step_min)] = float(op_step_pct)

    pv0 = float(sp0_eu)
    op0 = clamp(float(op0_pct), float(op_min), float(op_max))

    if model_type == "PT1":
        proc = PT1_Aspen_Min(gain=gain_eu_per_op, tau_min=tau_min, dead_min=dead_min, dt_min=dt_min, y0=pv0, u0=op0)
    else:
        proc = PT2_AspenSecondOrder_Min(gain=gain_eu_per_op, tau_min=tau_min, damp=damp, dead_min=dead_min, dt_min=dt_min, y0=pv0, u0=op0)

    pid = HoneywellPID_Min_PVpct(eq=eq, Kc=Kc, Ti_min=Ti_min, Td_min=Td_min, dt_min=dt_min, reverse=reverse, d_filter_min=d_filter_min)

    sp0_pct = eu_to_pct(sp0_eu, pv_lrv, pv_urv)
    pv0_pct = eu_to_pct(pv0,    pv_lrv, pv_urv)
    pid.bumpless_init(sp0_pct, pv0_pct)

    pv = np.zeros(n); op = np.zeros(n)
    pv[0] = pv0; op[0] = op0

    for k in range(1, n):
        sp_pct = eu_to_pct(sp[k], pv_lrv, pv_urv)
        pv_pct = eu_to_pct(pv[k-1], pv_lrv, pv_urv)

        du = pid.step(sp_pct, pv_pct)
        op_cmd = op0 + du + op_dist[k]
        op[k] = clamp(op_cmd, op_min, op_max)
        # Anti-Windup (Back-Calculation): Integrator nicht über OP-Grenzen hinauslaufen lassen
        if op[k] != op_cmd:
            pid.i += op[k] - op_cmd

        pv[k] = proc.step(op[k])

    return t, sp, pv, op

# =========================================================
# Plot (dual axis, OP green, PV thicker)
# =========================================================
def make_plot(t, sp, pv, op, title, op_min, op_max):
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=170)

    # SP/PV (EU)
    ax.step(t, sp, where="post", label="SP [EU]", linewidth=2.0)
    ax.plot(t, pv, label="PV [EU]", linewidth=3.0)  # PV thicker
    ax.set_xlabel("t [min]")
    ax.set_ylabel("PV / SP [EU]")
    ax.grid(True, alpha=0.3)
    ax.set_title(title)

    # Auto-zoom EU
    y_min = float(min(np.min(sp), np.min(pv)))
    y_max = float(max(np.max(sp), np.max(pv)))
    pad = max(0.5, 0.08 * (y_max - y_min + 1e-9))
    ax.set_ylim(y_min - pad, y_max + pad)

    # OP (%), right axis, auto-scale and green
    ax2 = ax.twinx()
    ax2.plot(t, op, label="OP [%]", linewidth=2.0, color="green")
    ax2.set_ylabel("OP [%]")

    op_lo = float(np.min(op)); op_hi = float(np.max(op))
    span = max(1e-6, op_hi - op_lo)
    pad2 = max(1.0, 0.10 * span)
    lo = max(float(op_min), op_lo - pad2)
    hi = min(float(op_max), op_hi + pad2)
    if hi - lo < 2.0:
        mid = 0.5 * (hi + lo)
        lo = max(float(op_min), mid - 1.5)
        hi = min(float(op_max), mid + 1.5)
    ax2.set_ylim(lo, hi)

    # legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")

    return fig

# =========================================================
# Streamlit App
# =========================================================
st.set_page_config(layout="wide", page_title="PID Tuning Simulator")
st.title("PID Tuning Simulator")

EQS = ["EqA", "EqB", "EqC", "EqD", "EqE"]
PID_FIELDS = ["eq", "reverse", "Kc", "Ti", "Td", "d_filter"]
PID_DEFAULT = dict(eq="EqB", reverse=False, Kc=0.5, Ti=12.0, Td=0.0, d_filter=0.0)

def ss_init(key, default):
    if key not in st.session_state:
        st.session_state[key] = default

# Prozess-Widgets (mit Keys, damit Identifikation/IMC sie setzen können)
for k, v in dict(p_model="PT2", p_gain=1.954, p_tau=6.0, p_dead=1.0, p_damp=1.0,
                 imc_mode="normal", imc_ctrl="PI").items():
    ss_init(k, v)
for side in ("before", "after"):
    for f in PID_FIELDS:
        ss_init(f"{side}_{f}", PID_DEFAULT[f])
ss_init("imc_last", "")
ss_init("sim", None)
ss_init("apply_msg", "")

def get_pid(side):
    return {f: st.session_state[f"{side}_{f}"] for f in PID_FIELDS}

def set_pid(side, params):
    for f in PID_FIELDS:
        if f in params:
            st.session_state[f"{side}_{f}"] = params[f]

# ---------- Callbacks (laufen vor dem Neuaufbau der Seite) ----------
def cb_copy(src_side, dst_side):
    set_pid(dst_side, get_pid(src_side))

def cb_imc():
    ss = st.session_state
    Kc, Ti, Td, lam = imc_tune(
        model_type=ss.p_model, gain_eu_per_op=float(ss.p_gain), tau=float(ss.p_tau), dead=float(ss.p_dead),
        pv_span_eu=float(ss.pv_urv - ss.pv_lrv), mode=ss.imc_mode, controller_type=ss.imc_ctrl,
        damp=float(ss.p_damp),
    )
    set_pid("after", dict(Kc=float(Kc), Ti=float(Ti), Td=float(Td)))
    ss.imc_last = f"IMC({ss.imc_mode},{ss.imc_ctrl}): λ={lam:.3f} min | Kc={Kc:.4f} | Ti={Ti:.4f} | Td={Td:.4f}"

def cb_apply_suggestion(suggested):
    set_pid("after", suggested)
    st.session_state.apply_msg = "Vorschlag übernommen – bitte erneut simulieren."

def cb_apply_ident(res, model_type):
    ss = st.session_state
    ss.p_model = model_type
    ss.p_gain = float(res["gain"])
    ss.p_tau = float(res["tau"])
    ss.p_dead = float(res["dead"])
    if model_type == "PT2":
        ss.p_damp = float(res["damp"])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Prozess (dmcplus)")
    model_type = st.selectbox("Modell", ["PT1", "PT2"], key="p_model")
    gain = st.number_input("Gain (EU/%OP)", format="%.6f", key="p_gain")
    tau  = st.number_input("Tau (min)", format="%.6f", min_value=1e-6, key="p_tau")
    dead = st.number_input("Deadtime (min)", format="%.6f", min_value=0.0, key="p_dead")
    damp = st.number_input("Damp ζ (nur PT2)", format="%.6f", min_value=1e-6, key="p_damp",
                           disabled=(model_type != "PT2"))

    st.header("Ranges (DCS)")
    pv_lrv = st.number_input("PV LRV (EU)", value=0.0, format="%.6f", key="pv_lrv")
    pv_urv = st.number_input("PV URV (EU)", value=200.0, format="%.6f", key="pv_urv")
    op_min = st.number_input("OP Min (%)", value=0.0, format="%.3f")
    op_max = st.number_input("OP Max (%)", value=100.0, format="%.3f")

    st.header("Arbeitspunkt")
    sp0 = st.number_input("SP0 (EU)", value=102.0, format="%.6f")
    op0 = st.number_input("OP0 (%)", value=52.0, format="%.6f")
    op0_auto = st.checkbox("OP0 aus SP0/Gain schätzen", value=True)

    st.header("Test")
    test_mode = st.selectbox("Modus", ["SP (Servo)", "OP (Disturbance)"], index=0)
    if test_mode.startswith("SP"):
        sp_step = st.number_input("SP Step (EU)", value=1.0, format="%.6f")
        op_step = 0.0
    else:
        op_step = st.number_input("OP Step (%)", value=1.0, format="%.6f")
        sp_step = 0.0
    t_step = st.number_input("t_step (min)", value=1.0, format="%.6f")

    st.header("Simulation")
    dt = st.number_input("dt (min)", value=0.01, format="%.6f")
    t_end = st.number_input("t_end (min)", value=30.0, format="%.3f")

    st.divider()
    st.subheader("IMC → Nachher")
    st.selectbox("Aggressivität", ["conservative", "normal", "aggressive"], key="imc_mode")
    st.selectbox("PI / PID", ["PI", "PID"], key="imc_ctrl")
    col_imc1, col_imc2 = st.columns(2)
    with col_imc1:
        st.button("IMC berechnen", on_click=cb_imc)
    with col_imc2:
        do_sim = st.button("Simulieren", type="primary")

tab_sim, tab_ident = st.tabs(["Regler-Tuning", "Modell aus Sprungtest identifizieren"])

# =========================================================
# Tab 1: Tuning
# =========================================================
with tab_sim:
    c1, c2, c3 = st.columns([1, 1, 1])
    for col, side, label in ((c1, "before", "vorher"), (c2, "after", "nachher")):
        with col:
            st.subheader(f"PID {label}")
            st.selectbox(f"EQ ({label})", EQS, key=f"{side}_eq")
            st.checkbox(f"Reverse ({label})", key=f"{side}_reverse")
            st.number_input(f"Kc ({label})", format="%.6f", key=f"{side}_Kc")
            st.number_input(f"Ti (min) ({label})", format="%.6f", min_value=0.0, key=f"{side}_Ti")
            st.number_input(f"Td (min) ({label})", format="%.6f", min_value=0.0, key=f"{side}_Td")
            st.number_input(f"D-Filter (min) ({label})", format="%.6f", min_value=0.0, key=f"{side}_d_filter")
    with c3:
        st.subheader("Tools")
        b1, b2 = st.columns(2)
        with b1:
            st.button("Vorher → Nachher", on_click=cb_copy, args=("before", "after"))
        with b2:
            st.button("Nachher → Vorher", on_click=cb_copy, args=("after", "before"))
        if st.session_state.imc_last:
            st.caption(st.session_state.imc_last)
        if st.session_state.apply_msg:
            st.success(st.session_state.apply_msg)
            st.session_state.apply_msg = ""

    # --- Simulation ausführen und Ergebnis im Session-State ablegen ---
    if do_sim:
        if abs(pv_urv - pv_lrv) < 1e-9:
            st.error("PV URV und LRV dürfen nicht gleich sein.")
        elif dt <= 0 or t_end <= 0 or dt >= t_end:
            st.error("dt und t_end müssen > 0 sein und dt < t_end.")
        else:
            op0_used = float(op0)
            if op0_auto:
                if abs(gain) < 1e-12:
                    st.warning("Gain ist 0 → OP0 aus SP0/Gain nicht möglich. OP0 bleibt wie eingegeben.")
                else:
                    op0_used = clamp(float(sp0) / float(gain), float(op_min), float(op_max))

            mode = "SP" if test_mode.startswith("SP") else "OP"
            common = dict(
                model_type=model_type, gain_eu_per_op=float(gain), tau_min=float(tau), dead_min=float(dead),
                damp=float(damp) if model_type == "PT2" else 0.0,
                pv_lrv=float(pv_lrv), pv_urv=float(pv_urv), op_min=float(op_min), op_max=float(op_max),
                dt_min=float(dt), t_end_min=float(t_end), test_mode=mode,
                sp0_eu=float(sp0), sp_step_eu=float(sp_step), op0_pct=op0_used, op_step_pct=float(op_step),
                t_step_min=float(t_step),
            )
            results = {}
            for side in ("before", "after"):
                p = get_pid(side)
                results[side] = simulate_case(
                    **common, eq=p["eq"], Kc=float(p["Kc"]), Ti_min=float(p["Ti"]), Td_min=float(p["Td"]),
                    reverse=bool(p["reverse"]), d_filter_min=float(p["d_filter"]),
                )
            metric_fn = metrics_servo if mode == "SP" else metrics_disturbance
            st.session_state.sim = dict(
                mode=mode, op_min=float(op_min), op_max=float(op_max),
                model_type=model_type, tau=float(tau), dead=float(dead),
                results=results, params={s: get_pid(s) for s in ("before", "after")},
                metrics={s: metric_fn(*results[s], t_step_min=float(t_step), band=0.02) for s in results},
            )

    sim = st.session_state.sim
    if sim is None:
        st.info("Links in der Sidebar **IMC berechnen** oder **Simulieren** drücken.")
    else:
        pcol1, pcol2 = st.columns([1, 1], gap="large")
        for col, side, label in ((pcol1, "before", "Vorher"), (pcol2, "after", "Nachher")):
            with col:
                st.subheader(f"Trend: {label}")
                fig = make_plot(*sim["results"][side], f"PID Regler {label.lower()}", sim["op_min"], sim["op_max"])
                st.pyplot(fig, clear_figure=True, use_container_width=True)
                plt.close(fig)

        m1, m2 = sim["metrics"]["before"], sim["metrics"]["after"]
        rows = []
        for k in m1:
            nd = 2 if ("OP" in k or "Overshoot" in k) else 3
            rows.append([k, fmt(m1.get(k), nd), fmt(m2.get(k), nd)])
        st.subheader("Kennzahlen (Vorher vs. Nachher)")
        st.table({"Kennzahl": [r[0] for r in rows],
                  "Vorher":   [r[1] for r in rows],
                  "Nachher":  [r[2] for r in rows]})

        # CSV-Export der Trends
        t_, sp_a, pv_a, op_a = sim["results"]["before"]
        _, _, pv_b, op_b = sim["results"]["after"]
        csv = "t_min;SP_EU;PV_vorher_EU;OP_vorher_pct;PV_nachher_EU;OP_nachher_pct\n" + "\n".join(
            f"{a:.4f};{b:.6f};{c:.6f};{d:.4f};{e:.6f};{f:.4f}"
            for a, b, c, d, e, f in zip(t_, sp_a, pv_a, op_a, pv_b, op_b)
        )
        st.download_button("Trends als CSV herunterladen", csv, file_name="pid_simulation.csv", mime="text/csv")

        st.subheader("Auswertung & konkrete Vorschläge (für Nachher)")
        if sim["mode"] != "SP":
            st.caption("Die Vorschlagsregeln sind für den SP-Sprung (Servo) ausgelegt – im Disturbance-Modus sind sie nur eingeschränkt aussagekräftig.")
        rec_lines, suggested = suggest_pid_changes(
            model_type=sim["model_type"], tau=sim["tau"], dead=sim["dead"],
            after_params=sim["params"]["after"], m_after=m2,
        )
        st.markdown("\n".join(rec_lines))
        a1, a2 = st.columns([1, 2])
        with a1:
            st.button("Vorschlag übernehmen (Nachher)", on_click=cb_apply_suggestion, args=(suggested,))
        with a2:
            st.caption(
                f"Vorschlag: EQ={suggested['eq']}, Kc={suggested['Kc']:.4f}, Ti={suggested['Ti']:.3f} min, "
                f"Td={suggested['Td']:.3f} min, D-Filter={suggested['d_filter']:.3f} min"
            )

# =========================================================
# Tab 2: Modell-Identifikation
# =========================================================
with tab_ident:
    st.markdown(
        "Lade die Daten eines **Sprungtests im Handbetrieb** (offener Regelkreis) als CSV hoch – "
        "z. B. einen Export aus dem DCS-Historian. Benötigt werden Zeit, OP und PV. "
        "Der Prozess sollte zu Beginn in Ruhe sein. Das gefittete Modell kann direkt in die Sidebar übernommen werden."
    )
    up = st.file_uploader("CSV-Datei", type=["csv", "txt"])
    i1, i2, i3 = st.columns(3)
    with i1:
        sep_opt = st.selectbox("Trennzeichen", ["auto", ";", ",", "Tab"])
    with i2:
        dec_opt = st.selectbox("Dezimalzeichen", [".", ","])
    with i3:
        t_unit = st.selectbox("Zeiteinheit der Zeitspalte", ["min", "s", "h", "Zeitstempel"])

    if up is not None:
        import pandas as pd
        try:
            sep = {"auto": None, ";": ";", ",": ",", "Tab": "\t"}[sep_opt]
            df = pd.read_csv(up, sep=sep, engine="python", decimal=dec_opt)
        except Exception as ex:
            st.error(f"CSV konnte nicht gelesen werden: {ex}")
            df = None

        if df is not None and len(df.columns) >= 3:
            st.dataframe(df.head(10), use_container_width=True)
            cols = list(df.columns)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                c_t = st.selectbox("Zeit-Spalte", cols, index=0)
            with k2:
                c_op = st.selectbox("OP-Spalte (%)", cols, index=min(1, len(cols) - 1))
            with k3:
                c_pv = st.selectbox("PV-Spalte (EU)", cols, index=min(2, len(cols) - 1))
            with k4:
                id_model = st.selectbox("Modellansatz", ["PT1", "PT2", "beide vergleichen"])

            if st.button("Modell identifizieren", type="primary"):
                try:
                    if t_unit == "Zeitstempel":
                        ts = pd.to_datetime(df[c_t], dayfirst=True)
                        t_min = ((ts - ts.iloc[0]).dt.total_seconds() / 60.0).to_numpy()
                    else:
                        t_min = pd.to_numeric(df[c_t], errors="coerce").to_numpy(float) * \
                            {"min": 1.0, "s": 1.0 / 60.0, "h": 60.0}[t_unit]
                    op_d = pd.to_numeric(df[c_op], errors="coerce").to_numpy(float)
                    pv_d = pd.to_numeric(df[c_pv], errors="coerce").to_numpy(float)
                    models = ["PT1", "PT2"] if id_model == "beide vergleichen" else [id_model]
                    with st.spinner("Fitte Modell…"):
                        st.session_state.ident = {m: identify_model(t_min, op_d, pv_d, m) for m in models}
                except Exception as ex:
                    st.session_state.ident = None
                    st.error(f"Identifikation fehlgeschlagen: {ex}")
        elif df is not None:
            st.error("Die Datei braucht mindestens 3 Spalten (Zeit, OP, PV).")

    ident = st.session_state.get("ident")
    if ident:
        fig, ax = plt.subplots(figsize=(13.5, 5.5), dpi=150)
        first = next(iter(ident.values()))
        ax.plot(first["t"], first["pv_meas"], label="PV gemessen", linewidth=3.0, color="black", alpha=0.6)
        for m, res in ident.items():
            ax.plot(res["t"], res["pv_fit"], "--", linewidth=2.0, label=f"{m}-Modell (R²={res['r2']:.4f})")
        ax.set_xlabel("t [min]"); ax.set_ylabel("PV [EU]"); ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(first["t"], first["op"], color="green", linewidth=1.5, label="OP [%]")
        ax2.set_ylabel("OP [%]")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="best")
        st.pyplot(fig, clear_figure=True, use_container_width=True)
        plt.close(fig)

        rcols = st.columns(len(ident))
        for col, (m, res) in zip(rcols, ident.items()):
            with col:
                st.markdown(f"**{m}-Modell**")
                lines = [f"- Gain: **{res['gain']:.4f} EU/%OP**",
                         f"- Tau: **{res['tau']:.3f} min**",
                         f"- Totzeit: **{res['dead']:.3f} min**"]
                if m == "PT2":
                    lines.append(f"- Dämpfung ζ: **{res['damp']:.3f}**")
                    if res["damp"] > 1.0:
                        r = np.sqrt(res["damp"] ** 2 - 1.0)
                        T1, T2 = res["tau"] * (res["damp"] + r), res["tau"] * (res["damp"] - r)
                        lines.append(f"- entspricht 2 Verzögerungen: T1={T1:.3f} min, T2={T2:.3f} min")
                        if T2 < 0.05 * T1:
                            lines.append("- ζ ≫ 1 → Prozess ist praktisch **PT1** (PT1-Modell verwenden)")
                lines.append(f"- Fit-Güte R²: **{res['r2']:.4f}**")
                st.markdown("\n".join(lines))
                if res["r2"] < 0.9:
                    st.warning("Fit eher schlecht – Daten prüfen (Störungen, Rauschen, kein sauberer Sprung?).")
                st.button(f"{m}-Modell in Sidebar übernehmen", key=f"apply_{m}",
                          on_click=cb_apply_ident, args=(res, m))
