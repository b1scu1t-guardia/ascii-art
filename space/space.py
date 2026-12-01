import math
import os
import sys
import time

print("art by lucas_de\\/", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 1100, 840
RH = H
FONT_SIZE = 7
FPS_RECORD = 30
DURATION = 64.0
WATERMARK = "lucas_de\\/"
RAMP = ".'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
FOC = 0.95 * RH           # focal length in pixels
GROUND = -1.0

RECORD = "--record" in sys.argv
OUT_DIR = "frames_space"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("space.py")
MONO = "consolas,menlo,dejavusansmono,liberationmono,couriernew"
font = pygame.font.SysFont(MONO, FONT_SIZE, bold=True)
font_big = pygame.font.SysFont(MONO, 40, bold=True)
font_small = pygame.font.SysFont(MONO, 14, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, RH // ch
font_code = pygame.font.SysFont(MONO, 11)
font_hud = pygame.font.SysFont(MONO, 10, bold=True)

# ------------------------------------------------------------------ timeline (s)
WM_END = 3.0
FADE_IN = (2.4, 5.5)
RISE = (13.5, 17.0)                 # the knight pushes up off his knee
POWER = (27.5, 30.0, 36.0, 38.0)    # sword charges: magic circle, lightning, floating debris
BEAM = (31.0, 31.5, 36.0, 37.0)     # light pillar into the sky
SHOCK = 31.2                        # shockwave across the grass
COMBO = (40.0, 46.6)                # sword combo with trails, sparks and air slashes
HITS = (40.75, 42.4, 44.8)          # moments each strike lands
TURN = (47.0, 48.8)
WALK = (48.8, 53.2)                 # walks towards the waterfall
GIANT = (49.0, 61.0)                # giant planet rises behind the cliff
FADE_OUT = (60.5, 62.6)

CYAN = np.array([0.1, 0.95, 1.0])
BLUE = np.array([0.15, 0.4, 1.0])
FUCHSIA = np.array([1.0, 0.12, 0.8])
VIOLET = np.array([0.62, 0.2, 1.0])
WHITE = np.array([1.0, 1.0, 1.0])
GOLD = np.array([0.86, 0.7, 0.42])
STEEL = np.array([0.76, 0.78, 0.82])
MAIL = np.array([0.42, 0.44, 0.5])
CRIMSON = np.array([0.62, 0.04, 0.12])
NAVY = np.array([0.06, 0.09, 0.28])
LEATHER = np.array([0.32, 0.17, 0.08])
FOG = np.array([0.5, 0.58, 0.72])


# ------------------------------------------------------------------ math helpers
def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def sms(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * k * (k * (k * 6 - 15) + 10)


def fs(a, b, x):
    return float(ss(a, b, x))


def bump(a, b, c, d, x):
    return fs(a, b, x) * (1 - fs(c, d, x))


def norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def unit(n, g):
    return norm(g.normal(size=(n, 3)))


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def frame(T):
    T = norm(T)
    ref = np.where(np.abs(T[:, 1:2]) > 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    b1 = norm(np.cross(T, ref))
    return T, b1, np.cross(T, b1)


def ground_y(x, z):
    return GROUND + 0.04 * np.sin(x * 1.3) * np.cos(z * 1.1)


class Part:
    """a batch of points: position, normal, colour, glow, specular, fog amount, char class"""
    __slots__ = ("p", "n", "c", "g", "s", "f", "k")

    def __init__(self, p, n, c, g=0.0, s=0.0, f=1.0, k=0):
        m = len(p)
        self.p = p
        self.n = np.broadcast_to(np.asarray(n, float), (m, 3))
        self.c = np.broadcast_to(np.asarray(c, float), (m, 3))
        self.g = np.broadcast_to(np.asarray(g, float), (m,))
        self.s = np.broadcast_to(np.asarray(s, float), (m,))
        self.f = np.broadcast_to(np.asarray(f, float), (m,))
        self.k = np.broadcast_to(np.asarray(k, int), (m,))


# ------------------------------------------------------------------ camera (Catmull-Rom through keys)
CAM_KEYS = [
    (0.0, (0.4, 0.3, 8.0), (0.0, -0.3, 0.0)),
    (6.0, (0.8, -0.25, 3.6), (0.0, -0.4, 0.0)),
    (12.0, (0.95, -0.4, 2.25), (0.0, -0.45, 0.1)),
    (17.0, (1.4, -0.2, 2.4), (0.0, 0.1, 0.0)),
    (22.0, (-1.9, 0.05, 1.95), (0.0, 0.25, 0.0)),
    (27.0, (-1.7, -0.45, 3.0), (0.0, 0.3, 0.0)),
    (31.0, (0.4, -0.8, 2.6), (0.0, 1.3, 0.0)),
    (35.0, (0.7, 0.4, 4.6), (0.0, 7.0, -10.0)),
    (39.0, (0.1, 1.4, 6.2), (-4.0, 9.0, -30.0)),
    (43.0, (2.2, 0.1, 2.9), (0.0, 0.05, 0.2)),
    (47.0, (-1.3, 0.2, 2.8), (0.0, 0.05, 0.0)),
    (52.5, (0.5, 0.45, 2.6), (0.0, 0.6, -3.0)),
    (57.0, (0.0, 2.2, 7.5), (0.0, 1.8, -10.0)),
    (64.0, (0.0, 3.4, 11.0), (0.0, 2.2, -10.0)),
]
CK_T = np.array([k[0] for k in CAM_KEYS])
CK_E = np.array([k[1] for k in CAM_KEYS], float)
CK_A = np.array([k[2] for k in CAM_KEYS], float)


def spline(T, P, t):
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
    t0, t1 = T[i], T[i + 1]
    u = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    h = t1 - t0

    def tang(j):
        a, b = max(j - 1, 0), min(j + 1, len(T) - 1)
        m = (P[b] - P[a]) / (T[b] - T[a]) * h
        # cap the tangent so a far-away neighbour key cannot make the path overshoot
        near = min(np.linalg.norm(P[j] - P[a]) if a != j else np.inf, np.linalg.norm(P[b] - P[j]) if b != j else np.inf)
        lim = 1.2 * min(near, np.linalg.norm(P[i + 1] - P[i]))
        ln = np.linalg.norm(m)
        return m * (lim / ln) if ln > lim > 0 else m

    m0, m1 = tang(i), tang(i + 1)
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * P[i] + (u ** 3 - 2 * u ** 2 + u) * m0
            + (-2 * u ** 3 + 3 * u ** 2) * P[i + 1] + (u ** 3 - u ** 2) * m1)


def shake(t):
    a = 0.0
    for h in HITS:
        if t > h:
            a += 0.035 * math.exp(-(t - h) / 0.18)
    if t > BEAM[0]:
        a += 0.05 * math.exp(-(t - BEAM[0]) / 0.5) + 0.008 * bump(*BEAM, t)
    return a * np.array([math.sin(t * 91), math.sin(t * 77 + 1), math.sin(t * 63 + 2)])


def camera(t):
    eye = spline(CK_T, CK_E, t) + shake(t)
    tgt = spline(CK_T, CK_A, t)
    fwd = norm(tgt - eye)
    right = norm(np.cross(fwd, [0.0, 1.0, 0.0]))
    up = np.cross(right, fwd)
    return eye, np.stack([right, up, fwd])


# ------------------------------------------------------------------ knight poses
BASE = dict(py=-0.03, pz=0.0, lean=0.02, twist=0.0, hp=0.0, hy=0.0, yaw=0.0,
            rsp=0.15, rsr=0.12, re=0.35, lsp=0.35, lsr=0.1, le=0.9,
            rhp=0.0, rhr=0.04, rk=0.05, lhp=0.0, lhr=0.04, lk=0.05,
            sw=(0.12, -0.75, 0.65), shn=(-0.4, 0.0, 1.0))


def pose(src=None, **kw):
    d = dict(BASE if src is None else src)
    d.update(kw)
    return d


KNEEL = pose(py=-0.42, lean=0.22, hp=0.55, rsp=0.45, rsr=-0.25, re=1.35, lsp=0.45, lsr=-0.25, le=1.35,
             rhp=0.15, rk=1.62, lhp=1.3, lk=1.4, sw=(0.0, -1.0, 0.1), shn=(-1.0, 0.0, 0.25))
PUSH = pose(KNEEL, py=-0.24, lean=0.45, hp=0.15, rhp=-0.2, rk=0.95, lhp=0.95, lk=0.95)
STAND = pose()
LOOKUP = pose(hp=-0.5, hy=0.3, lean=-0.04)
GUARD = pose(py=-0.12, lean=0.12, twist=-0.15, rsp=0.9, rsr=0.25, re=0.7, sw=(-0.35, 0.7, 0.62),
             lsp=1.1, lsr=0.05, le=1.0, shn=(-0.15, 0.05, 1.0),
             rhp=-0.25, rk=0.25, rhr=0.1, lhp=0.45, lk=0.55, lhr=0.12, hp=-0.05)
RAISE = pose(py=-0.05, lean=-0.08, rsp=2.95, rsr=0.18, re=0.08, sw=(0.05, 1.0, 0.08),
             lsp=0.6, lsr=0.25, le=0.8, shn=(-0.5, 0.0, 1.0), rhp=0.1, lhp=-0.1, hp=-0.45)
WIND = pose(GUARD, rsp=2.4, rsr=0.6, re=1.4, sw=(0.5, 0.55, -0.65), twist=0.45, lean=-0.05, hy=0.25)
STRIKE = pose(GUARD, rsp=0.75, rsr=-0.45, re=0.1, sw=(-0.7, -0.35, 0.62), twist=-0.55, lean=0.3, py=-0.2,
              pz=0.18, rhp=0.5, rk=0.6, lhp=-0.3, lk=0.3, hy=-0.2)
WIND2 = pose(GUARD, rsp=1.6, rsr=-0.7, re=1.2, sw=(-0.75, 0.3, -0.55), twist=-0.6, hy=-0.3)
STRIKE2 = pose(GUARD, rsp=1.2, rsr=0.7, re=0.1, sw=(0.85, 0.05, 0.5), twist=0.5, lean=0.2, pz=0.1, hy=0.25)
COIL = pose(GUARD, rsp=1.1, rsr=0.15, re=1.6, sw=(0.0, 0.1, 1.0), lean=0.0, pz=-0.08)
THRUST = pose(GUARD, rsp=1.45, rsr=0.05, re=0.05, sw=(0.0, 0.05, 1.0), lean=0.28, py=-0.2, pz=0.25,
              lhp=0.6, lk=0.7)
FACE = pose(yaw=math.pi, hp=-0.3)

# (time, pose, easing of the segment that ends here)  s=smooth  o=snap with overshoot
POSE_KEYS = [(0.0, KNEEL, "s"), (RISE[0], KNEEL, "s"), (15.0, PUSH, "s"), (RISE[1], STAND, "s"),
             (18.5, LOOKUP, "s"), (23.0, LOOKUP, "s"), (24.5, STAND, "s"), (26.5, GUARD, "s"),
             (28.5, GUARD, "s"), (30.5, RAISE, "s"), (37.5, RAISE, "s"), (39.5, GUARD, "s"),
             (40.4, WIND, "s"), (HITS[0], STRIKE, "o"), (41.5, STRIKE, "s"), (42.1, WIND2, "s"),
             (HITS[1], STRIKE2, "o"), (43.2, STRIKE2, "s"), (43.9, GUARD, "s"), (44.45, COIL, "s"),
             (HITS[2], THRUST, "o"), (45.5, THRUST, "s"), (46.4, GUARD, "s"), (TURN[0], STAND, "s"),
             (TURN[1], FACE, "s"), (DURATION, FACE, "s")]
PK_T = np.array([k[0] for k in POSE_KEYS])


def ease(kind, u):
    if kind == "o":
        c1 = 1.9
        v = 1 - (1 - u) ** 2.2
        return 1 + (c1 + 1) * (v - 1) ** 3 + c1 * (v - 1) ** 2
    return u * u * u * (u * (u * 6 - 15) + 10)


def pose_at(t):
    i = int(np.clip(np.searchsorted(PK_T, t, side="right") - 1, 0, len(PK_T) - 2))
    a, b = POSE_KEYS[i][1], POSE_KEYS[i + 1][1]
    u = min(max((t - PK_T[i]) / (PK_T[i + 1] - PK_T[i]), 0.0), 1.0)
    u = ease(POSE_KEYS[i + 1][2], u)
    out = {k: np.asarray(a[k], float) + (np.asarray(b[k], float) - np.asarray(a[k], float)) * u for k in a}
    br = math.sin(t * 1.8)
    out["py"] = out["py"] + 0.008 * br
    out["rsp"] = out["rsp"] + 0.02 * br
    out["lsp"] = out["lsp"] + 0.02 * br
    # walking gait towards the waterfall
    wk = bump(WALK[0], WALK[0] + 0.5, WALK[1] - 0.5, WALK[1], t)
    dist = 1.4 * float(sms(WALK[0], WALK[1], t))
    if wk > 0:
        ph = dist / 0.72 * 2 * math.pi

        def mix(k, v):
            return out[k] + (v - out[k]) * wk
        out["rhp"] = mix("rhp", 0.38 * math.sin(ph))
        out["lhp"] = mix("lhp", -0.38 * math.sin(ph))
        out["rk"] = mix("rk", 0.1 + 0.6 * max(0.0, math.cos(ph)))
        out["lk"] = mix("lk", 0.1 + 0.6 * max(0.0, -math.cos(ph)))
        out["py"] = mix("py", -0.06 + 0.035 * abs(math.cos(ph)))
        out["lsp"] = mix("lsp", 0.35 + 0.3 * math.sin(ph))
        out["rsp"] = mix("rsp", 0.15 - 0.15 * math.sin(ph))
        out["twist"] = out["twist"] + 0.08 * math.sin(ph) * wk
        out["lean"] = out["lean"] + 0.06 * wk
    out["dist"] = dist
    # the head follows the blade during the combo
    cw_ = bump(COMBO[0], COMBO[0] + 0.3, COMBO[1] - 0.5, COMBO[1], t)
    out["hy"] = out["hy"] + 0.25 * float(norm(out["sw"])[0]) * cw_
    return out


def limb(p, r):
    return np.array([math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p), math.sin(p)])


def skeleton(t):
    P = pose_at(t)
    Y = roty(float(P["yaw"]))
    Rt = roty(float(P["twist"])) @ rotx(float(P["lean"]))
    pelvis = np.array([0.0, float(P["py"]), float(P["pz"])])
    J = {}

    def up_body(v):
        return pelvis + Rt @ np.asarray(v, float)

    for side, s in (("r", 1.0), ("l", -1.0)):
        hip = pelvis + np.array([0.12 * s, -0.05, 0.0])
        hp_, hr_, k_ = float(P[side + "hp"]), float(P[side + "hr"]) * s, float(P[side + "k"])
        knee = hip + limb(hp_, hr_) * 0.42
        ankle = knee + limb(hp_ - k_, hr_) * 0.42
        sh = up_body([0.23 * s, 0.5, 0.0])
        sp_, sr_, e_ = float(P[side + "sp"]), float(P[side + "sr"]) * s, float(P[side + "e"])
        elbow = sh + Rt @ limb(sp_, sr_) * 0.3
        hand = elbow + Rt @ limb(sp_ + e_, sr_) * 0.28
        J.update({side + "hip": hip, side + "knee": knee, side + "ankle": ankle,
                  side + "sh": sh, side + "elbow": elbow, side + "hand": hand})
    J["pelvis"] = pelvis
    J["chest"] = up_body([0, 0.3, 0.02])
    J["neck"] = up_body([0, 0.58, 0])
    Rh = Rt @ roty(float(P["hy"])) @ rotx(float(P["hp"]))
    J["head"] = J["neck"] + Rh @ np.array([0, 0.13, 0.01])
    J["sw"] = norm(np.asarray(P["sw"], float))
    J["shn"] = norm(Rt @ np.asarray(P["shn"], float))
    root = Y @ np.array([0, 0, float(P["dist"])])
    for k in list(J):
        J[k] = Y @ J[k]
        if k not in ("sw", "shn"):
            J[k] = J[k] + root
    J["Y"], J["RtW"], J["RhW"] = Y, Y @ Rt, Y @ Rh
    J["root"] = root
    return J


def sword_seg(t):
    J = skeleton(t)
    return J["rhand"], J["sw"]


# ------------------------------------------------------------------ knight geometry
SPEC = [("helm", 3200), ("visor", 1440), ("plume", 1280), ("gorget", 720), ("chest", 4160), ("back", 1440),
        ("abdomen", 1600), ("belt", 640), ("skirt", 1760), ("rpaul", 1280), ("lpaul", 1280),
        ("ruarm", 800), ("luarm", 800), ("rcouter", 320), ("lcouter", 320), ("rfarm", 800), ("lfarm", 800),
        ("rcuff", 352), ("lcuff", 352), ("rgaunt", 416), ("lgaunt", 416), ("rfing", 512), ("lfing", 352),
        ("rthigh", 1200), ("lthigh", 1200), ("rpoley", 416), ("lpoley", 416), ("rshin", 1040), ("lshin", 1040),
        ("rboot", 640), ("lboot", 640), ("cape", 4750), ("blade", 1520), ("guard", 320), ("grip", 224),
        ("pommel", 224), ("shield", 2720)]
SL = {}
_o = 0
for _name, _n in SPEC:
    SL[_name] = slice(_o, _o + _n)
    _o += _n
NK = _o
gk = np.random.default_rng(11)
KD = unit(NK, gk)
KS = gk.uniform(-0.18, 1.18, NK)
KT = gk.random(NK) * 2 * math.pi
KU = gk.random(NK)
KV = gk.random(NK)
KN = gk.random(NK)
_a = gk.uniform(-0.22, 0.22, NK * 3)
_b = gk.uniform(-0.34, 0.25, NK * 3)
_in = (_b > -0.02) | (np.abs(_a) < 0.22 * np.sqrt(np.clip((_b + 0.34) / 0.32, 0, 1)))
_nsh = SL["shield"].stop - SL["shield"].start
SH_A, SH_B = _a[_in][:_nsh], _b[_in][:_nsh]
SH_SCR = gk.random(_nsh) < 0.03


def ell(name, c, r, M):
    d = KD[SL[name]]
    return c + (d * r) @ M.T, norm((d / r) @ M.T), d


def capsule(name, a, b, r0, r1):
    s = KS[SL[name]]
    th = KT[SL[name]]
    L = np.linalg.norm(b - a) + 1e-9
    T = (b - a) / L
    r = r0 + (r1 - r0) * np.clip(s, 0, 1)
    k0 = np.clip(s / 0.18, -1, 0)
    k1 = np.clip((s - 1) / 0.18, 0, 1)
    along = np.where(s < 0, r0 * k0, np.where(s > 1, L + r1 * k1, s * L))
    kk = np.where(s < 0, k0, k1)
    rad = r * np.sqrt(1 - kk ** 2)
    _, b1, b2 = frame(np.tile(T, (len(s), 1)))
    radial = np.cos(th)[:, None] * b1 + np.sin(th)[:, None] * b2
    p = a + T * along[:, None] + radial * rad[:, None]
    n = norm(radial * np.sqrt(1 - kk ** 2)[:, None] + T * kk[:, None])
    return p, n, radial


def plate_or_mail(name, radial, out_dir, plate_col, thresh=-0.15):
    plate = radial @ out_dir > thresh
    sl = SL[name]
    grain = 0.35 + 0.65 * np.abs(np.sin(KS[sl] * 150) * np.sin(KT[sl] * 26 + KS[sl] * 40))
    return np.where(plate[:, None], plate_col, MAIL * grain[:, None]), np.where(plate, 1.2, 0.35)


def knight(t):
    J = skeleton(t)
    RtW, RhW, Y = J["RtW"], J["RhW"], J["Y"]
    pw = float(bump(*POWER, t)) + 0.45 * bump(COMBO[0], COMBO[0] + 0.5, COMBO[1] - 0.6, COMBO[1], t)
    fwd = RtW @ np.array([0, 0, 1.0])
    side_v = RtW @ np.array([1.0, 0, 0])
    up_v = RtW @ np.array([0, 1.0, 0])
    parts = []

    def add(p, n, c, g=0.0, s=1.0, k=0):
        parts.append(Part(p, n, c, g, s, 1.0, k))

    def lon_of(d):
        return np.arctan2(d[:, 0], d[:, 2])

    # bascinet helmet: dome, gold crest, rim, then a pointed visor with eye slit and breaths
    p, n, d = ell("helm", J["head"], np.array([0.115, 0.14, 0.13]), RhW)
    c = np.tile(STEEL, (len(p), 1))
    c[(np.abs(d[:, 0]) < 0.06) & (d[:, 1] > -0.1)] = GOLD
    c[np.abs(d[:, 1] + 0.55) < 0.06] = STEEL * 0.55
    c[(np.abs(d[:, 1] + 0.42) < 0.05) & ((lon_of(d) * 5 / math.pi) % 1 < 0.12)] = GOLD * 1.2
    add(p, n, c, 0, 1.3)
    p, n, d = ell("visor", J["head"] + RhW @ np.array([0, -0.02, 0.07]), np.array([0.098, 0.088, 0.1]), RhW)
    front = d[:, 2] > -0.1
    p, n, d = p[front], n[front], d[front]
    c = np.tile(STEEL * 1.05, (len(p), 1))
    slit = np.abs(d[:, 1] - 0.3) < 0.08
    breaths = (d[:, 1] < -0.05) & (d[:, 1] > -0.6) & (d[:, 0] > 0.15) & ((d[:, 1] * 9) % 1 < 0.35)
    c[slit | breaths] = 0.04
    g = np.zeros(len(p))
    eyes = slit & (np.abs(np.abs(d[:, 0]) - 0.35) < 0.18)
    c[eyes] = CYAN * (0.08 + 0.92 * pw)
    g[eyes] = 1.6 * pw
    c[(np.abs(d[:, 0]) < 0.08) & (d[:, 2] > 0.6)] = STEEL * 1.25
    add(p, n, c, g, 1.4)
    # plume
    q = KU[SL["plume"]]
    loc = np.stack([0.05 * np.sin(t * 3 + q * 4) * q, 0.14 + 0.07 * np.sin(np.pi * q) - 0.45 * q ** 1.6,
                    -0.02 - 0.32 * q], -1)
    cen = J["head"] + loc @ RhW.T
    T = RhW @ np.array([0, -0.2, -1.0])
    _, b1, b2 = frame(np.tile(T, (len(q), 1)))
    th = KT[SL["plume"]]
    radial = np.cos(th)[:, None] * b1 + np.sin(th)[:, None] * b2
    feather = 0.7 + 0.3 * np.sin(th * 5 + q * 40)
    add(cen + radial * (0.05 * (1 - 0.5 * q) * feather)[:, None], radial,
        CRIMSON * (0.75 + 0.5 * feather)[:, None], 0, 0.1)
    # gorget, breastplate with ridge, plackart line, gold emblem and rivets, backplate
    p, n, _ = capsule("gorget", J["neck"] - up_v * 0.05, J["neck"] + up_v * 0.04, 0.078, 0.066)
    ring = (((p - J["neck"]) @ up_v) * 40) % 1 < 0.2
    add(p, n, np.where(ring[:, None], STEEL * 0.5, STEEL * 0.9), 0, 1.0)
    br = 1 + 0.02 * math.sin(t * 1.8)
    p, n, d = ell("chest", J["chest"], np.array([0.21 * br, 0.24, 0.14 * br]), RtW)
    keep = d[:, 2] > -0.2
    p, n, d = p[keep], n[keep], d[keep]
    c = np.tile(STEEL, (len(p), 1))
    c[np.abs(d[:, 0]) < 0.04] = STEEL * 1.2
    c[np.abs(d[:, 1] + 0.38) < 0.035] = STEEL * 0.45
    emblem = (d[:, 2] > 0.6) & (((np.abs(d[:, 0]) < 0.06) & (np.abs(d[:, 1] - 0.1) < 0.4))
                                | ((np.abs(d[:, 1] - 0.25) < 0.06) & (np.abs(d[:, 0]) < 0.28)))
    c[emblem] = GOLD
    c[(np.abs(d[:, 1] - 0.62) < 0.05) & ((lon_of(d) * 6 / math.pi) % 1 < 0.12)] = GOLD * 1.25
    add(p, n, c, 0, 1.4)
    p, n, d = ell("back", J["chest"] - fwd * 0.02, np.array([0.205, 0.23, 0.13]), RtW)
    keep = d[:, 2] < -0.1
    add(p[keep], n[keep], STEEL * 0.85, 0, 1.0)
    p, n, _ = capsule("abdomen", J["pelvis"] + up_v * 0.02, J["chest"] - up_v * 0.12, 0.16, 0.17)
    lame = (((p - J["pelvis"]) @ up_v) * 22) % 1 < 0.16
    add(p, n, np.where(lame[:, None], STEEL * 0.4, STEEL * 0.92), 0, 1.1)
    s = KS[SL["belt"]]
    th = KT[SL["belt"]]
    ringp = np.stack([0.178 * np.cos(th), 0.035 * (s - 0.5), 0.142 * np.sin(th)], -1)
    pb = J["pelvis"] + (ringp + np.array([0, 0.03, 0])) @ RtW.T
    buckle = np.abs(th - math.pi / 2) < 0.22
    c = np.where(buckle[:, None], GOLD, LEATHER * (0.8 + 0.2 * np.sin(th * 30))[:, None])
    add(pb, norm(ringp * np.array([1, 0, 1])) @ RtW.T, c, 0, np.where(buckle, 1.5, 0.3))
    s = KU[SL["skirt"]]
    th = KT[SL["skirt"]]
    rad = 0.18 + 0.065 * s
    loc = np.stack([rad * np.cos(th), -0.24 * s, rad * 0.85 * np.sin(th)], -1)
    band = (s * 5) % 1 < 0.13
    edge = (s * 5) % 1 > 0.93
    c = np.where(band[:, None], STEEL * 0.4, np.where(edge[:, None], GOLD * 0.9, STEEL))
    add(J["pelvis"] + loc @ RtW.T, norm(loc * np.array([1, 0.3, 1])) @ RtW.T, c, 0, 1.1)
    # arms and legs
    for sd, sgn in (("r", 1), ("l", -1)):
        out_v = side_v * sgn
        M = RtW @ rotz(-0.35 * sgn)
        p, n, d = ell(sd + "paul", J[sd + "sh"] + RtW @ np.array([0.02 * sgn, 0.03, 0]), np.array([0.125, 0.095, 0.125]), M)
        c = np.tile(STEEL, (len(p), 1))
        c[((d[:, 1] + 1) * 3.2) % 1 < 0.09] = STEEL * 0.4
        c[d[:, 1] < -0.55] = GOLD
        c[(np.abs(d[:, 1] - 0.1) < 0.05) & ((lon_of(d) * 5 / math.pi) % 1 < 0.1)] = GOLD * 1.25
        add(p, n, c, 0, 1.4)
        p, n, radial = capsule(sd + "uarm", J[sd + "sh"], J[sd + "elbow"], 0.058, 0.05)
        c, sp = plate_or_mail(sd + "uarm", radial, out_v, STEEL * 0.92)
        add(p, n, c, 0, sp)
        p, n, d = ell(sd + "couter", J[sd + "elbow"] + out_v * 0.01, np.array([0.068, 0.068, 0.068]), np.eye(3))
        add(p, n, np.where((d @ out_v > 0.6)[:, None], GOLD, STEEL), 0, 1.4)
        p, n, _ = capsule(sd + "farm", J[sd + "elbow"], J[sd + "hand"], 0.05, 0.045)
        add(p, n, STEEL * 0.92, 0, 1.2)
        fd = norm(J[sd + "hand"] - J[sd + "elbow"])
        p, n, _ = capsule(sd + "cuff", J[sd + "hand"] - fd * 0.07, J[sd + "hand"] - fd * 0.01, 0.052, 0.066)
        add(p, n, STEEL * 1.05, 0, 1.4)
        p, n, d = ell(sd + "gaunt", J[sd + "hand"] + fd * 0.02, np.array([0.05, 0.055, 0.05]), np.eye(3))
        add(p, n, np.where(((d[:, 1] * 6) % 1 < 0.2)[:, None], STEEL * 0.45, STEEL * 0.8), 0, 1.0)
        p, n, radial = capsule(sd + "thigh", J[sd + "hip"], J[sd + "knee"], 0.088, 0.072)
        c, sp = plate_or_mail(sd + "thigh", radial, Y @ np.array([0, 0, 1.0]), STEEL * 0.9, -0.3)
        add(p, n, c, 0, sp)
        p, n, d = ell(sd + "poley", J[sd + "knee"] + Y @ np.array([0, 0, 0.03]), np.array([0.075, 0.072, 0.07]), Y)
        add(p, n, np.where((np.abs(d[:, 1]) < 0.12)[:, None], GOLD, STEEL), 0, 1.4)
        p, n, radial = capsule(sd + "shin", J[sd + "knee"], J[sd + "ankle"], 0.068, 0.055)
        add(p, n, np.where((np.abs(radial @ out_v) > 0.92)[:, None], STEEL * 0.55, STEEL * 0.95), 0, 1.3)
        p, n, d = ell(sd + "boot", J[sd + "ankle"] + Y @ np.array([0, -0.04, 0.06]), np.array([0.06, 0.05, 0.135]), Y)
        add(p, n, np.where(((d[:, 2] * 5) % 1 < 0.15)[:, None], STEEL * 0.4, STEEL * 0.78), 0, 1.1)
    # fingers wrapped around the sword grip, left fist on the shield strap
    hand, sw = J["rhand"], J["sw"]
    _, b1, b2 = frame(sw[None, :])
    idx = SL["rfing"]
    k = (KU[idx] * 4).astype(int)
    a = KT[idx] * 0.85
    cen = hand + sw[None, :] * (0.036 * (k - 1.5))[:, None]
    rad = 0.03 + 0.008 * KD[idx, 0]
    p = cen + (np.cos(a)[:, None] * b1 + np.sin(a)[:, None] * b2) * rad[:, None]
    add(p, norm(p - cen), np.where(((KU[idx] * 4) % 1 < 0.12)[:, None], STEEL * 0.4, STEEL * 0.85), 0, 1.0)
    p, n, d = ell("lfing", J["lhand"] + norm(J["lhand"] - J["lelbow"]) * 0.05, np.array([0.045, 0.04, 0.045]), np.eye(3))
    add(p, n, STEEL * 0.8, 0, 1.0)
    # cape: crimson outside, navy lining, gold trim, ragged hem, resting on the grass
    u, v = KU[SL["cape"]], KV[SL["cape"]]
    sidek = np.sign(KD[SL["cape"], 0])
    back = RtW @ np.array([0, 0, -1.0])
    top = J["lsh"] + (J["rsh"] - J["lsh"]) * u[:, None] + back * 0.14 + np.array([0, -0.02, 0])
    vmax = 1 - 0.07 * np.abs(np.sin(u * 23)) - 0.035 * np.abs(np.sin(u * 61))
    vv = v * vmax
    wind = 0.13 + 0.08 * math.sin(t * 0.7) + 0.05 * math.sin(t * 1.9)
    wav = np.sin(vv * 5 - t * 3.2 + u * 3) + 0.4 * np.sin(vv * 11 - t * 5.1 + u * 7)
    p = (top + side_v * ((u - 0.5) * 0.38 * vv + 0.05 * np.sin(vv * 4 - t * 2.5 + u * 2) * vv)[:, None]
         + np.array([0, -1.2, 0]) * vv[:, None] + back * (0.1 * vv + wind * vv ** 1.3 + 0.05 * wav * vv)[:, None])
    floor = ground_y(p[:, 0], p[:, 2]) + 0.02
    under = np.maximum(floor - p[:, 1], 0)
    p[:, 1] += under
    p += back * under[:, None]
    n = norm(-back + side_v * (0.35 * np.cos(vv * 5 - t * 3.2 + u * 3))[:, None])
    p = p + n * (0.007 * sidek)[:, None]
    fold = 0.55 + 0.45 * (0.5 + 0.25 * wav)
    trim = (u < 0.03) | (u > 0.97) | (v > 0.965)
    c = np.where((sidek > 0)[:, None], CRIMSON, NAVY) * fold[:, None]
    c[trim] = GOLD * 0.9
    add(p, n * sidek[:, None], c, 0, np.where(trim, 1.0, 0.12))
    # sword: blade with fuller and runes, curved quillons, wrapped grip, pommel gem
    perp = norm(np.cross(sw, Y @ np.array([0, 0, 1.0])) + 1e-4 * np.array([1.0, 0, 0]))
    flat = np.cross(sw, perp)
    q = KU[SL["blade"]]
    wv = 2 * KV[SL["blade"]] - 1
    wdt = 0.043 * (1 - 0.85 * q ** 4)
    fsg = np.sign(KD[SL["blade"], 0])
    pb = hand + sw * (0.12 + 0.9 * q)[:, None] + perp * (wdt * wv)[:, None] + flat * (0.004 * fsg)[:, None]
    fuller = (np.abs(wv) < 0.25) & (q < 0.75)
    runes = fuller & ((q * 30) % 1 < 0.55) & (np.sin(q * 173) > -0.2)
    cb = np.where(fuller[:, None], STEEL * 0.55, STEEL * 0.95)
    cb = cb * (1 - pw) + (CYAN * 0.6 + 0.4) * pw
    cb[runes] = cb[runes] * (1 - pw) + FUCHSIA * pw
    add(pb, flat[None, :] * fsg[:, None], cb, 1.1 * pw + runes * 0.8 * pw, 1.0)
    qg = KU[SL["guard"]] * 2 - 1
    pg = hand + sw * (0.1 + 0.05 * qg ** 2)[:, None] + perp * (0.2 * qg)[:, None] + KD[SL["guard"]] * 0.016
    add(pg, KD[SL["guard"]], GOLD, 0.2 * pw, 1.6)
    p, n, _ = capsule("grip", hand - sw * 0.1, hand + sw * 0.09, 0.021, 0.021)
    wrap = (((p - hand) @ sw) * 90) % 1 < 0.45
    add(p, n, np.where(wrap[:, None], LEATHER, LEATHER * 0.5), 0, 0.2)
    p, n, d = ell("pommel", hand - sw * 0.135, np.array([0.032, 0.032, 0.032]), np.eye(3))
    gem = d @ flat > 0.5
    add(p, n, np.where(gem[:, None], CYAN, GOLD), np.where(gem, 0.6 + pw, 0.2 * pw), 1.6)
    # shield: blue field, silver cross, gold boss, gold rim with rivets, scratches
    nS = J["shn"]
    upw = norm(np.array([0, 1.0, 0]) - nS * nS[1])
    aS = np.cross(upw, nS)
    cen = (J["lelbow"] + J["lhand"]) / 2 + nS * 0.06
    a, b = SH_A, SH_B
    bulge = 0.05 * (1 - (a / 0.22) ** 2)
    p = cen + aS * a[:, None] + upw * b[:, None] + nS * bulge[:, None]
    n = norm(nS + aS * (a / 0.22 * 0.35)[:, None])
    edge = (np.abs(a) > 0.195) | (b > 0.225) | ((b < -0.02) & (np.abs(a) > 0.2 * np.sqrt(np.clip((b + 0.34) / 0.32, 0, 1)) - 0.025))
    crossm = (np.abs(a) < 0.03) | (np.abs(b - 0.06) < 0.03)
    boss = a ** 2 + (b - 0.06) ** 2 < 0.05 ** 2
    c = np.where(edge[:, None], GOLD, np.where(crossm[:, None], np.array([0.86, 0.9, 0.97]), np.array([0.1, 0.17, 0.45])))
    c[boss] = GOLD * 1.2
    c[edge & (((a + b) * 45) % 1 < 0.15)] = WHITE * 0.95
    scr = SH_SCR & ~edge
    c[scr] = c[scr] * 1.8 + 0.1
    add(p, n, c, 0.0, np.where(edge | boss, 1.6, 0.8))
    return parts, J, pw


# ------------------------------------------------------------------ scenery: grass, flowers, rocks, mushrooms, fireflies
gs = np.random.default_rng(21)
NBL = 2800
BX = gs.uniform(-5.5, 5.5, NBL)
BZ = gs.uniform(-2.9, 4.8, NBL)
_keep = ~((np.abs(BX) < 1.5) & (BZ < -1.95))
BX, BZ = BX[_keep], BZ[_keep]
NBL = len(BX)
BH = gs.uniform(0.07, 0.24, NBL)
BPH = gs.uniform(0, 2 * math.pi, NBL)
GREENS = np.array([[0.16, 0.42, 0.2], [0.24, 0.48, 0.18], [0.1, 0.38, 0.26], [0.3, 0.46, 0.16]])
GCOL = GREENS[gs.integers(0, 4, NBL)] * gs.uniform(0.6, 1.15, NBL)[:, None]
FLOWER = gs.random(NBL) < 0.012
FLCOL = np.array([WHITE * 0.9, np.array([0.95, 0.85, 0.4])])[gs.integers(0, 2, NBL)]
NPOP = 1300
PX = gs.uniform(-5.0, 5.0, NPOP)
PZ = np.concatenate([gs.uniform(-2.0, 4.6, NPOP - 300), gs.uniform(-2.9, -1.95, 300)])
PX = np.where((np.abs(PX) < 1.5) & (PZ < -1.95), PX + np.sign(PX + 1e-3) * 1.6, PX)
PH = gs.uniform(0.14, 0.34, NPOP)
PPH = gs.uniform(0, 2 * math.pi, NPOP)
POP_RED = np.array([0.85, 0.07, 0.06]) * gs.uniform(0.7, 1.15, NPOP)[:, None]
_pk = 12
_pa = np.tile(np.linspace(0, 2 * math.pi, _pk, endpoint=False), NPOP)
_pr = np.tile(np.where(np.arange(_pk) < 2, 0.0, 1.0), NPOP) * gs.uniform(0.6, 1.0, NPOP * _pk)
_pi = np.repeat(np.arange(NPOP), _pk)
FR = np.linspace(0.2, 1.0, 5)
NSOIL = 2200
SX = gs.uniform(-5.5, 5.5, NSOIL)
SZ = gs.uniform(-2.9, 4.8, NSOIL)
SCOL = np.array([0.07, 0.14, 0.07]) * gs.uniform(0.6, 1.3, NSOIL)[:, None]

ROCKS = [(-2.3, 0.6, 0.35), (2.6, -0.8, 0.45), (-3.6, -1.9, 0.5), (3.4, 1.7, 0.3), (-1.6, 2.6, 0.22),
         (1.5, -2.1, 0.28), (4.2, -2.2, 0.55)]
_rc = np.array(ROCKS)
NRK = 2600
RK_I = gs.integers(0, len(ROCKS), NRK)
RK_D = unit(NRK, gs)
_lump = 1 + 0.25 * np.sin(RK_D[:, 0] * 5 + RK_I) * np.sin(RK_D[:, 2] * 4) + 0.12 * np.sin(RK_D[:, 1] * 9)
RK_P = np.stack([_rc[RK_I, 0], ground_y(_rc[RK_I, 0], _rc[RK_I, 1]) + _rc[RK_I, 2] * 0.35, _rc[RK_I, 1]], -1) \
    + RK_D * (_rc[RK_I, 2] * _lump)[:, None] * np.array([1, 0.65, 1])
RK_C = np.where((RK_D[:, 1] > 0.45)[:, None], np.array([0.2, 0.5, 0.25]), np.array([0.38, 0.38, 0.44]))
RK_C = RK_C * (0.7 + 0.3 * np.sin(RK_D[:, 0] * 13 + RK_D[:, 1] * 7))[:, None]
_vis = RK_P[:, 1] > GROUND - 0.02
RK_P, RK_D, RK_C = RK_P[_vis], RK_D[_vis], RK_C[_vis]

NMU = 34
_mx = np.concatenate([gs.uniform(-3.2, 3.2, 22), _rc[gs.integers(0, len(ROCKS), 12), 0] + gs.uniform(-0.5, 0.5, 12)])
_mz = np.concatenate([gs.uniform(-2.9, -2.3, 22), _rc[gs.integers(0, len(ROCKS), 12), 1] + gs.uniform(-0.5, 0.5, 12)])
MU_X = np.where((np.abs(_mx) < 1.5) & (_mz < -1.9), _mx + np.sign(_mx + 1e-3) * 1.7, _mx)
MU_Z = _mz
MU_S = gs.uniform(0.04, 0.09, NMU)
MU_C = np.array([CYAN, VIOLET, FUCHSIA, BLUE])[gs.integers(0, 4, NMU)]
MU_PH = gs.uniform(0, 6.28, NMU)
MPER = 50
_mi = np.repeat(np.arange(NMU), MPER)
_md = unit(NMU * MPER, gs)
_cap = np.arange(NMU * MPER) % MPER < 34

NFF = 180
FF_P = np.stack([gs.uniform(-4, 4, NFF), gs.uniform(-0.95, 0.3, NFF), gs.uniform(-2.8, 3.5, NFF)], -1)
FF_PH = gs.uniform(0, 6.28, (NFF, 3))


def grass(t):
    wind = 0.2 * np.sin(t * 1.6 + BX * 0.9 + BZ * 0.6 + BPH * 0.3) + 0.12 + 0.05 * np.sin(t * 4.1 + BX * 3)
    lean = np.stack([wind, np.zeros(NBL), 0.3 * wind], -1)
    dt = t - SHOCK
    if 0 < dt < 3.5:
        rad = np.hypot(BX, BZ)
        push = 1.5 * np.exp(-((rad - dt * 3.6) / 0.5) ** 2) * (1 - dt / 3.5)
        lean += np.stack([BX / (rad + 1e-3), np.zeros(NBL), BZ / (rad + 1e-3)], -1) * push[:, None]
    base = np.stack([BX, ground_y(BX, BZ), BZ], -1)
    f = FR[None, :, None]
    h = BH[:, None, None]
    p = (base[:, None, :] + np.array([0, 1.0, 0]) * h * f + lean[:, None, :] * h * f ** 2).reshape(-1, 3)
    m = len(FR)
    c = np.repeat(GCOL, m, 0) * np.tile(0.5 + 0.6 * FR, NBL)[:, None]
    c = c + np.tile((FR > 0.9) * 0.12, NBL)[:, None] * np.array([1.0, 1.0, 0.3])
    g = np.zeros(len(p))
    tips = np.zeros(NBL * m, bool)
    tips[m - 1::m] = True
    tips[m - 2::m] = True
    fl = np.repeat(FLOWER, m) & tips
    c[fl] = np.repeat(FLCOL, m, 0)[fl]
    g[fl] = 0.8 + 0.3 * np.sin(t * 3 + np.repeat(BPH, m)[fl])
    parts = [Part(p, (0, 1.0, 0.3), c, g, 0.1, 1.0, np.where(fl, 5, 1))]
    # red poppies: a cup of petals with a dark centre on a thin stem
    sway = 0.06 * np.sin(t * 1.6 + PX * 0.9 + PZ * 0.6 + PPH) + 0.03
    if 0 < dt < 3.5:
        rad = np.hypot(PX, PZ)
        sway = sway + 0.25 * np.exp(-((rad - dt * 3.6) / 0.5) ** 2) * (1 - dt / 3.5)
    top = np.stack([PX + sway, ground_y(PX, PZ) + PH, PZ + 0.3 * sway], -1)
    sz = 0.034 + 0.01 * np.sin(PPH * 3)
    ring = np.stack([np.cos(_pa) * _pr, 0.35 * _pr ** 2, np.sin(_pa) * _pr], -1) * sz[_pi, None]
    ph_ = top[_pi] + ring
    pc = np.where((_pr < 0.05)[:, None], np.array([0.06, 0.04, 0.05]), POP_RED[_pi] * (0.7 + 0.3 * _pr)[:, None])
    q = np.linspace(0.15, 0.9, 3)
    stem = (np.stack([PX, ground_y(PX, PZ), PZ], -1)[:, None, :] * (1 - q[None, :, None])
            + top[:, None, :] * q[None, :, None]).reshape(-1, 3)
    parts += [Part(ph_, norm(ring + np.array([0, 0.05, 0])), pc, 0.08, 0.2, 1.0, 0),
              Part(stem, (0, 1.0, 0.3), np.array([0.14, 0.32, 0.12]), 0, 0, 1.0, 1),
             Part(np.stack([SX, ground_y(SX, SZ), SZ], -1), (0, 1.0, 0), SCOL, 0, 0, 1.0, 1),
             Part(RK_P, RK_D, RK_C, 0, 0.15, 1.0, 0)]
    s = MU_S[_mi]
    pulse = 0.6 + 0.4 * np.sin(t * 1.7 + MU_PH[_mi])
    gy = ground_y(MU_X[_mi], MU_Z[_mi])
    pcap = np.stack([MU_X[_mi], gy + 1.6 * s, MU_Z[_mi]], -1) + _md * s[:, None] * np.array([1.2, 0.55, 1.2])
    pst = np.stack([MU_X[_mi] + _md[:, 0] * 0.15 * s, gy + np.abs(_md[:, 1]) * 1.5 * s, MU_Z[_mi] + _md[:, 2] * 0.15 * s], -1)
    p = np.where(_cap[:, None], pcap, pst)
    c = np.where(_cap[:, None], MU_C[_mi] * (0.6 + 0.6 * pulse)[:, None], np.array([0.75, 0.8, 0.7]))
    parts.append(Part(p, _md, c, np.where(_cap, 0.9 * pulse, 0.1), 0.2, 0.7, 0))
    fp = FF_P + 0.35 * np.sin(t * np.array([0.5, 0.7, 0.4]) + FF_PH)
    blink = np.maximum(np.sin(t * 2.3 + FF_PH[:, 0] * 3), 0) ** 3
    parts.append(Part(fp, (0, 0, 1.0), np.array([0.85, 1.0, 0.35]) * (0.2 + blink)[:, None], 1.4 * blink, 0, 0.3, 4))
    return parts


# ------------------------------------------------------------------ cliff, crystals, ivy, waterfall, pool
CLIFF_PLANE = -3.4
CLIFF_TOP = 2.65
NCL = 10000
CLX = gs.uniform(-5.8, 5.8, NCL)
CLY = gs.uniform(-1.0, 2.75, NCL)


def cliff_z(x, y):
    nz = (0.18 * np.sin(x * 2.1 + y * 1.3) + 0.12 * np.sin(y * 3.7 - x * 0.7) + 0.06 * np.sin(x * 7 + y * 5)
          + 0.03 * np.sin(x * 17 - y * 11))
    notch = -0.35 * np.exp(-(x / 0.75) ** 4)
    return -3.4 + 0.07 * x ** 2 + nz + notch


def cliff_normal(x, y):
    e = 1e-3
    dzdx = (cliff_z(x + e, y) - cliff_z(x - e, y)) / (2 * e)
    dzdy = (cliff_z(x, y + e) - cliff_z(x, y - e)) / (2 * e)
    return norm(np.stack([-dzdx, -dzdy, np.ones_like(x)], -1))


CL_P = np.stack([CLX, CLY, cliff_z(CLX, CLY)], -1)
CL_N = cliff_normal(CLX, CLY)
_strata = 0.65 + 0.35 * np.sin(CLY * 11 + 0.8 * np.sin(CLX * 2.3)) * np.sin(CLX * 4 + CLY * 3)
CL_C = np.array([0.42, 0.42, 0.5]) * _strata[:, None]
CL_C = CL_C + np.array([0.06, 0.02, 0.0]) * (np.sin(CLX * 1.7 + CLY * 2.9) > 0.6)[:, None]
_moss = (CL_N[:, 1] > 0.22) | (CLY > 2.5) | (np.sin(CLX * 6 + CLY * 4) * np.sin(CLY * 7) > 0.75)
CL_C[_moss] = np.array([0.22, 0.6, 0.3]) * (0.7 + 0.3 * _strata[_moss])[:, None]
CL_C[CLY < -0.85] *= 0.6

CRYS = [(-2.6, 0.4), (-1.9, 1.7), (2.1, 0.9), (3.1, -0.2), (-3.9, -0.5), (1.4, 2.0), (4.3, 1.1), (-1.2, -0.6), (2.6, -0.7)]
NCR = 2400
_ci = gs.integers(0, len(CRYS), NCR)
_cs = gs.integers(0, 5, NCR)
_cr = np.array(CRYS)
CR_COLS = np.array([CYAN, VIOLET, FUCHSIA, BLUE, CYAN, VIOLET, FUCHSIA, BLUE, CYAN])
_bx, _by = _cr[_ci, 0], _cr[_ci, 1]
_bz = cliff_z(_bx, _by)
_bn = cliff_normal(_bx, _by)
_tilt = np.random.default_rng(5).normal(size=(len(CRYS), 5, 3)) * 0.45
_ax = norm(_bn + _tilt[_ci, _cs])
_len = 0.18 + 0.07 * _cs + 0.05 * np.sin(_ci * 3.0)
CR_H = np.sqrt(gs.random(NCR))
_, _b1, _b2 = frame(_ax)
_th = gs.random(NCR) * 2 * math.pi
_facet = np.round(_th / (math.pi / 3)) * (math.pi / 3)
_rad = (0.045 + 0.012 * _cs) * (1 - CR_H)
_fd = np.cos(_th)[:, None] * _b1 + np.sin(_th)[:, None] * _b2
CR_P = np.stack([_bx, _by, _bz], -1) + _ax * (_len * CR_H)[:, None] + _fd * _rad[:, None]
CR_N = norm(np.cos(_facet)[:, None] * _b1 + np.sin(_facet)[:, None] * _b2 + _ax * 0.3)
CR_C = CR_COLS[_ci] * (0.55 + 0.45 * CR_H)[:, None] + 0.25 * (CR_H > 0.9)[:, None]
CR_PH = _ci * 1.3

NIV = 1800
_iv = gs.integers(0, 16, NIV)
IV_X0 = gs.uniform(-5.2, 5.2, 16)
IV_X0 = np.where(np.abs(IV_X0) < 0.9, IV_X0 + 1.4 * np.sign(IV_X0 + 1e-3), IV_X0)
IV_L = gs.uniform(0.6, 2.0, 16)
IV_Q = gs.random(NIV)
IV_LEAF = gs.random(NIV) < 0.45
IV_O = gs.normal(size=(NIV, 3)) * 0.035

NWF = 6500
WSTR = gs.integers(0, 22, NWF)
WOFF = np.linspace(-1, 1, 22)[WSTR] + gs.normal(size=NWF) * 0.025
WSTR_B = gs.uniform(0.5, 1.0, 22)[WSTR]
WPH = gs.random(NWF)
WSP = gs.uniform(0.45, 0.62, NWF)
NSP = 1600
SPD = norm(gs.normal(size=(NSP, 3)) * np.array([1, 0.2, 0.6]))
SPPH = gs.random(NSP)
NPOOL = 2200
PR = np.sqrt(gs.random(NPOOL))
PA = gs.random(NPOOL) * 2 * math.pi
WF_Z = float(cliff_z(0, 2.4)) + 0.1


def scenery(t):
    parts = [Part(CL_P, CL_N, CL_C, 0, 0.1, 1.0, 0)]
    pulse = 0.6 + 0.4 * np.sin(t * 1.3 + CR_PH)
    parts.append(Part(CR_P, CR_N, CR_C * (0.8 + 0.4 * pulse)[:, None], 0.35 + 0.5 * pulse * CR_H, 1.6, 0.6, 0))
    x0 = IV_X0[_iv]
    y = 2.72 - IV_L[_iv] * IV_Q
    x = x0 + 0.06 * np.sin(t * 1.1 + IV_Q * 4 + _iv) * IV_Q
    p = np.stack([x, y, cliff_z(x, y) + 0.06], -1) + IV_O * IV_LEAF[:, None]
    c = np.where(IV_LEAF[:, None], np.array([0.25, 0.72, 0.3]), np.array([0.2, 0.35, 0.15]))
    parts.append(Part(p, (0, 0.3, 1.0), c * (0.7 + 0.3 * np.sin(IV_Q * 30))[:, None], 0, 0.2, 1.0, 1))
    f = (t * WSP + WPH) % 1
    y = 2.5 - 3.5 * f ** 1.5
    x = WOFF * 0.56 * (1 + 0.3 * f) + 0.02 * np.sin(f * 20 + WOFF * 7)
    p = np.stack([x, np.maximum(y, GROUND + 0.02), WF_Z + 0.35 * f ** 0.7], -1)
    streak = (0.35 + 0.65 * np.maximum(np.sin(WOFF * 40 + f * 5), 0) ** 2) * WSTR_B
    foam = (f < 0.06) | (y < GROUND + 0.35)
    c = (CYAN * 0.35 + 0.65) * streak[:, None]
    c[foam] = WHITE
    parts.append(Part(p, (0, 0, 1.0), c, 0.5 * streak + 0.5 * foam, 0.6, 0.6, 2))
    fs_ = (t * 0.8 + SPPH) % 1
    base = np.array([0.0, GROUND + 0.02, WF_Z + 0.32])
    p = base + SPD * np.array([1.2, 0, 0.9]) * fs_[:, None] + np.array([0, 1.0, 0]) * (fs_ - fs_ ** 2)[:, None]
    parts.append(Part(p, (0, 0, 1.0), np.array([0.85, 0.95, 1.0]) * (1 - fs_)[:, None], 0.35 * (1 - fs_), 0, 0.8, 3))
    r = PR
    rip = 0.012 * np.sin(r * 26 - t * 5) + 0.006 * np.sin(PA * 7 + t * 2)
    px_ = np.sin(PA) * r * 1.45
    p = np.stack([px_, GROUND + 0.01 + rip, -2.45 + np.cos(PA) * r * 0.55], -1)
    hl = 0.5 + 0.5 * np.sin(r * 26 - t * 5)
    refl = np.exp(-(px_ / 0.3) ** 2)
    c = np.array([0.06, 0.28, 0.45]) + np.array([0.4, 0.6, 0.7]) * (hl ** 6)[:, None] + (CYAN * 0.3) * refl[:, None]
    parts.append(Part(p, norm(np.stack([0 * r, np.ones(NPOOL), 0.4 * np.cos(r * 26 - t * 5)], -1)), c,
                      0.1 * hl ** 6 + 0.2 * refl, 0.8, 1.0, 2))
    return parts


NMIST = 2200
MX = gs.uniform(-7, 7, NMIST)
MZ = gs.uniform(-3.3, 6, NMIST)
MY = GROUND + 0.04 + 0.5 * gs.random(NMIST) ** 2
MPH = gs.random(NMIST) * 2 * math.pi


def mist(t, dens):
    x = (MX + t * 0.18 + 7) % 14 - 7
    y = MY + 0.05 * np.sin(t * 0.6 + MPH)
    z = MZ + 0.08 * np.sin(t * 0.4 + MPH * 2)
    dt = t - SHOCK
    if 0 < dt < 6:
        rad = np.hypot(x, z) + 1e-3
        push = 2.4 * float(ss(0, 2.5, dt)) * (1 - float(ss(3.5, 6, dt))) * np.exp(-rad / 3)
        x = x + x / rad * push
        z = z + z / rad * push
    b = (0.25 + 0.3 * np.sin(t * 0.5 + MPH) ** 2) * dens
    tint = FOG + np.array([0.0, 0.05, 0.1]) * np.sin(MPH)[:, None]
    return [Part(np.stack([x, y, z], -1), (0, 0, 1.0), tint * b[:, None], 0.0, 0, 0.0, 3)]


# ------------------------------------------------------------------ sky: stars, nebulae, aurora, planets
gp = np.random.default_rng(31)
NST = 1800
_d = unit(NST, gp)
_d[:, 1] = np.abs(_d[:, 1]) * 0.95 + 0.02
ST_P = norm(_d) * 140
ST_B = gp.random(NST) ** 2
ST_PH = gp.uniform(0, 2 * math.pi, NST)
ST_C = np.array([WHITE, WHITE, WHITE, CYAN * 0.5 + 0.5, FUCHSIA * 0.5 + 0.5, VIOLET * 0.5 + 0.5,
                 GOLD * 0.5 + 0.5])[gp.integers(0, 7, NST)]
NEB = [((-0.35, 0.55, -1.0), VIOLET, 0.22), ((0.5, 0.4, -1.0), FUCHSIA, 0.16), ((0.05, 0.75, -0.8), BLUE, 0.2),
       ((-0.75, 0.3, -0.7), CYAN * 0.7, 0.14)]
NNEB = 2800
_ni = gp.integers(0, len(NEB), NNEB)
_nc = norm(np.array([n[0] for n in NEB], float))
_ns = np.array([n[2] for n in NEB])
NEB_P = norm(_nc[_ni] + gp.normal(size=(NNEB, 3)) * _ns[_ni, None] * np.array([1.4, 0.7, 1.0])) * 130
NEB_C = np.array([n[1] for n in NEB])[_ni] * (0.25 + 0.2 * gp.random(NNEB))[:, None]
NAU = 3200
AU_U = gp.random(NAU)
AU_V = gp.random(NAU) ** 0.7
AU_R = gp.integers(0, 3, NAU)
LIGHT = norm(np.array([-0.5, 0.8, 0.45]))
LIGHT2 = norm(np.array([0.6, 0.35, -0.75]))
D1 = unit(4200, gp)
NRG = 4200
RR = 1.45 + 0.8 * gp.random(NRG)
RR = np.where((RR > 1.78) & (RR < 1.84), RR + 0.07, RR)
RR = np.where((RR > 2.08) & (RR < 2.1), RR + 0.03, RR)
RA = gp.random(NRG) * 2 * math.pi
RL = 0.5 + 0.5 * np.sin(RR * 40) ** 2 * (0.7 + 0.3 * np.sin(RR * 9))
RCOL = np.where((RR < 1.75)[:, None], CYAN * 0.5 + 0.5, np.where((RR < 2.05)[:, None], WHITE * 0.95, VIOLET * 0.5 + 0.5))
H1 = unit(1400, gp)
D2 = unit(2200, gp)
CRT = unit(28, gp)
CRT_R = gp.uniform(0.08, 0.3, 28)
D3 = unit(3200, gp)
H3 = unit(1200, gp)
D4 = unit(1100, gp)
T1 = rotz(0.35) @ rotx(0.42)
L1 = T1.T @ LIGHT
_lat1 = np.arcsin(np.clip(D1[:, 1], -1, 1))
_hit = -D1[:, 1] / (L1[1] if abs(L1[1]) > 1e-3 else 1e-3)
_hp = D1 + L1 * _hit[:, None]
_hr = np.hypot(_hp[:, 0], _hp[:, 2])
RING_SHADOW = (_hit > 0) & (_hr > 1.45) & (_hr < 2.25)
_cmin = (np.arccos(np.clip(D2 @ CRT.T, -1, 1)) / CRT_R).min(1)
MOON_C = np.where((_cmin < 0.8)[:, None], 0.42, np.where((_cmin < 1.05)[:, None], 1.0, 0.75)) * np.array([0.9, 0.92, 1.0])
MOON_C = MOON_C * (0.85 + 0.15 * np.sin(D2[:, 0] * 23) * np.sin(D2[:, 1] * 19))[:, None]


def halo(Hd, center, radius, eye, col, strength):
    v = norm(eye - center)
    rim = np.clip(1 - np.abs(Hd @ v), 0, 1) ** 4
    return Part(center + Hd * radius * 1.04, Hd, col[None, :] * (rim * strength)[:, None], rim * strength, 0, 0.1, 3)


def sky(t, eye, beam, flash):
    parts = []
    lift = 1 + 1.5 * flash
    tw = 0.6 + 0.4 * np.sin(t * (2 + 3 * ST_B) + ST_PH)
    parts.append(Part(ST_P + eye, -norm(ST_P), ST_C * ((0.3 + 0.7 * ST_B) * tw * lift)[:, None], 0.5 * ST_B * tw, 0, 0.2, 4))
    parts.append(Part(NEB_P + eye * 0.9, -norm(NEB_P), NEB_C * (0.85 + 0.15 * math.sin(t * 0.3)) * lift, 0.18, 0, 0.25, 3))
    # aurora curtains
    az = -0.9 + 1.8 * AU_U + 0.06 * np.sin(AU_U * 9 + t * 0.4 + AU_R * 2) + (AU_R - 1) * 0.12
    el = 0.22 + 0.05 * AU_R + 0.05 * np.sin(AU_U * 5 + t * 0.3) + 0.28 * AU_V
    dirv = norm(np.stack([np.sin(az), el, -np.cos(az)], -1))
    sh = (0.5 + 0.5 * np.sin(AU_U * 40 - t * 1.5 + AU_R * 3)) * (1 - AU_V) ** 1.3
    col = np.array([0.2, 1.0, 0.5]) * (1 - AU_V[:, None]) + CYAN * 0.6 * AU_V[:, None] + FUCHSIA * (AU_V[:, None] ** 3)
    parts.append(Part(dirv * 120 + eye, (0, 0, 1.0), col * (0.4 * sh * lift)[:, None], 0.3 * sh, 0, 0.2, 3))
    # ringed planet: turbulent bands, storm, ring shadow on the globe, planet shadow on the rings, halo
    C1 = np.array([-20.0, 17.0, -48.0])
    Rp = 6.0
    lon = np.arctan2(D1[:, 2], D1[:, 0]) + t * 0.05
    turb = np.sin(_lat1 * 22 + 0.8 * np.sin(lon * 3 + _lat1 * 9) + 0.3 * np.sin(lon * 11))
    band = 0.5 + 0.5 * np.sin(_lat1 * 14 + 0.6 * turb)
    c = VIOLET * band[:, None] + FUCHSIA * (1 - band[:, None]) * 0.85 + np.array([1.0, 0.75, 0.6]) * 0.25 * (turb > 0.7)[:, None]
    c = c * (0.6 + 0.4 * np.cos(_lat1))[:, None]
    storm = ((_lat1 + 0.35) / 0.08) ** 2 + ((np.angle(np.exp(1j * (lon - 2.0)))) / 0.25) ** 2 < 1
    c[storm] = WHITE * 0.95
    c[RING_SHADOW] *= 0.3
    parts.append(Part(C1 + (D1 * Rp) @ T1.T, D1 @ T1.T, c, 0.08, 0.25, 0.15, 0))
    parts.append(halo(H1, C1, Rp, eye, VIOLET * 0.6 + FUCHSIA * 0.4, 0.9))
    a = RA + t * 0.2 / RR ** 1.5
    pr = (np.stack([RR * np.cos(a), 0 * a, RR * np.sin(a)], -1) * Rp) @ T1.T
    along = pr @ LIGHT
    rshadow = (along < 0) & (np.linalg.norm(pr - along[:, None] * LIGHT, axis=1) < Rp)
    c = RCOL * RL[:, None] * (1 + 0.9 * beam)
    c[rshadow] *= 0.15
    parts.append(Part(C1 + pr, T1 @ np.array([0, 1.0, 0]), c, (0.25 + 0.6 * beam) * ~rshadow, 0, 0.15, 0))
    # cratered moon and a small rust planet with an ice cap
    parts.append(Part(np.array([22.0, 13.0, -40.0]) + D2 * 2.6, D2, MOON_C, 0.04, 0.1, 0.15, 0))
    lat4 = np.arcsin(np.clip(D4[:, 1], -1, 1))
    c = np.array([0.85, 0.35, 0.2]) * (0.7 + 0.3 * np.sin(lat4 * 9 + np.sin(D4[:, 0] * 7)))[:, None]
    c[lat4 > 1.05] = WHITE * 0.95
    parts.append(Part(np.array([9.0, 24.0, -62.0]) + D4 * 1.8, D4, c, 0.05, 0.1, 0.15, 0))
    # giant neon planet rising behind the cliff, with a spiral storm and night-side lightning
    rise = float(sms(*GIANT, t))
    if rise > 0:
        C3 = np.array([4.0, -40.0 + 46.0 * rise, -95.0])
        dl = D3 @ roty(t * 0.08).T
        lat = np.arcsin(np.clip(dl[:, 1], -1, 1))
        lon = np.arctan2(dl[:, 2], dl[:, 0])
        sw_ = 0.5 + 0.5 * np.sin(lat * 9 + 1.4 * np.sin(lon * 2 + lat * 3) + 0.4 * np.sin(lon * 7))
        c = BLUE * (0.5 + 0.5 * sw_[:, None]) + CYAN * 0.35 * sw_[:, None]
        est = ((lat - 0.3) / 0.12) ** 2 + (np.angle(np.exp(1j * (lon - 1.0))) / 0.3) ** 2
        spiral = est < 1
        c[spiral] = c[spiral] * 0.4 + WHITE * 0.6 * (0.5 + 0.5 * np.sin(np.sqrt(est[spiral]) * 12 - t * 2))[:, None]
        g = np.full(len(D3), 0.1)
        night = D3 @ LIGHT < -0.2
        flick = (np.sin(dl[:, 0] * 31 + int(t * 9) * 1.7) * np.sin(dl[:, 2] * 27 + int(t * 9)) > 0.93) & night
        c[flick] = VIOLET * 0.4 + WHITE * 0.6
        g[flick] = 1.2
        parts.append(Part(C3 + D3 * 26, D3, c, g, 0.2, 0.12, 0))
        parts.append(halo(H3, C3, 26, eye, FUCHSIA * 0.7 + CYAN * 0.3, 1.0))
    # shooting stars
    for off in (0.0, 1.55):
        k = int((t + off) / 3.1)
        s = ((t + off) % 3.1) / 0.7
        if s < 1:
            g = np.random.default_rng(k + 100 + int(off * 10))
            d0 = norm(np.array([g.uniform(-1, 1), g.uniform(0.25, 0.7), g.uniform(-1, -0.3)]))
            d1 = norm(d0 + np.array([g.uniform(0.2, 0.4) * g.choice([-1, 1]), -0.12, 0.05]))
            q = np.linspace(0, 1, 50)[:, None]
            head = d0 + (d1 - d0) * s
            p = norm(head - (d1 - d0) * 0.28 * q) * 120 + eye
            col = (WHITE * (1 - q) + CYAN * q) * (1 - q) * (1 - 0.5 * s)
            parts.append(Part(p, (0, 0, 1.0), col, 1.0 * (1 - q[:, 0]), 0, 0.1, 4))
    return parts


# ------------------------------------------------------------------ sword magic and combat effects
gm = np.random.default_rng(41)
NSPK = 900
SPK_PH = gm.random(NSPK)
SPK_CI = gm.random(NSPK) < 0.5
NBEAM = 2200
BM_Q = gm.random(NBEAM)
BM_J = gm.normal(size=(NBEAM, 2))
NHX = 900
HX_Q = gm.random(NHX)
HX_S = gm.integers(0, 2, NHX)
NRING = 1000
RG_A = gm.random(NRING) * 2 * math.pi
NDUST = 900
DU_A = gm.random(NDUST) * 2 * math.pi
DU_R = gm.uniform(0.6, 6, NDUST)
DU_V = gm.normal(size=(NDUST, 3)) * np.array([0.4, 0.5, 0.4]) + np.array([0, 1.1, 0])
NDEB = 380
DB_A = gm.random(NDEB) * 2 * math.pi
DB_R = gm.uniform(0.5, 1.7, NDEB)
DB_H = gm.uniform(0.3, 1.9, NDEB)
DB_D = unit(NDEB, gm)
NCIR = 2600
CI_K = gm.random(NCIR)
NSPARK = 320
SP_V = norm(gm.normal(size=(NSPARK, 3))) * gm.uniform(0.6, 2.4, NSPARK)[:, None]
NSLASH = 500
SL_Q = gm.random(NSLASH)
RUNES = "ΣΨΩΔΞΦΛΠ"


def lightning(a, b, seed, n=48, rough=0.12):
    g = np.random.default_rng(seed)
    pts = np.array([a, b], float)
    amp = rough
    for _ in range(4):
        mid = (pts[:-1] + pts[1:]) / 2 + g.normal(size=(len(pts) - 1, 3)) * amp
        out = np.empty((len(pts) * 2 - 1, 3))
        out[0::2], out[1::2] = pts, mid
        pts = out
        amp *= 0.55
    seg = np.linspace(0, len(pts) - 1, n)
    i = np.minimum(seg.astype(int), len(pts) - 2)
    f = (seg - i)[:, None]
    return pts[i] * (1 - f) + pts[i + 1] * f


def magic(t, J, pw):
    parts = []
    hand, sw, root = J["rhand"], J["sw"], J["root"]
    gy = GROUND + 0.03
    charge = bump(*POWER, t)
    if charge > 0.01:
        # magic circle: two rotating rings, a band of runes and a counter-rotating hexagram
        sc = float(sms(POWER[0], POWER[0] + 1.2, t))
        grp = (CI_K * 5).astype(int)
        fr = (CI_K * 5) % 1
        ang = fr * 2 * math.pi + np.where(grp <= 1, t * 0.5, -t * 0.35)
        rr = np.select([grp == 0, grp == 1], [1.2, 0.97], 1.07) * sc
        p = np.stack([rr * np.cos(ang), np.full(NCIR, gy), rr * np.sin(ang)], -1)
        hexm = grp >= 3
        u = ((grp[hexm] - 3) + fr[hexm]) / 2 * 6
        k = u.astype(int) % 6
        f = u % 1
        v0 = (k % 3) * 2 * math.pi / 3 + (k >= 3) * math.pi / 3 - t * 0.7
        v1 = v0 + 2 * math.pi / 3
        ph = (np.stack([np.cos(v0), np.sin(v0)], -1) * (1 - f[:, None]) + np.stack([np.cos(v1), np.sin(v1)], -1) * f[:, None]) * 0.95 * sc
        p[hexm, 0], p[hexm, 2] = ph[:, 0], ph[:, 1]
        p[:, 0] += root[0]
        p[:, 2] += root[2]
        col = np.where((grp % 2 == 0)[:, None], CYAN, FUCHSIA) * charge
        parts.append(Part(p, (0, 1.0, 0), col, 1.1 * charge, 0, 0.2, np.where(grp == 2, 6, 5)))
        # sparks spiralling up the blade
        q = (t * 0.7 + SPK_PH) % 1
        a = q * 14 + t * 6 + SPK_PH * 6
        _, b1, b2 = frame(np.tile(sw, (NSPK, 1)))
        rad = 0.07 + 0.1 * q
        p = hand + sw * (0.15 + 1.0 * q)[:, None] + (np.cos(a)[:, None] * b1 + np.sin(a)[:, None] * b2) * rad[:, None]
        parts.append(Part(p, (0, 0, 1.0), np.where(SPK_CI[:, None], CYAN, FUCHSIA) * pw, 1.2 * pw * (1 - q), 0, 0.3, 5))
        # crackling lightning around the blade
        seed = int(t * 16)
        pts = []
        for j in range(6):
            g = np.random.default_rng(seed * 10 + j)
            a0 = hand + sw * g.uniform(0.2, 1.0)
            b0 = a0 + norm(g.normal(size=3)) * g.uniform(0.2, 0.5) + sw * g.uniform(-0.2, 0.3)
            pts.append(lightning(a0, b0, seed * 10 + j))
        parts.append(Part(np.concatenate(pts), (0, 0, 1.0), (VIOLET * 0.5 + 0.5) * charge, 1.5 * charge, 0, 0.2, 5))
    # rocks floating up around the knight, falling back after the beam
    if POWER[0] < t < BEAM[3] + 1.0:
        lift = float(sms(POWER[0], POWER[0] + 2.5, t))
        drop = max(0.0, t - BEAM[3])
        ang = DB_A + t * 0.6 / DB_R
        y = np.maximum(gy + DB_H * lift + 0.05 * np.sin(t * 2 + DB_A * 5) - 4.9 * drop ** 2, gy)
        p = np.stack([root[0] + DB_R * np.cos(ang), y, root[2] + DB_R * np.sin(ang)], -1) + DB_D * 0.025
        c = np.array([0.45, 0.45, 0.5]) + CYAN * 0.35 * (DB_D[:, 1] > 0.3)[:, None] * charge
        parts.append(Part(p, DB_D, c, 0.3 * charge, 0.2, 0.8, 0))
    b = bump(*BEAM, t)
    if b > 0.01:
        tip = hand + sw * 1.0
        h = BM_Q ** 2 * 70
        width = (0.035 + 0.06 * BM_Q) * (0.7 + 0.3 * math.sin(t * 30))
        p = np.stack([tip[0] + BM_J[:, 0] * width, tip[1] + h, tip[2] + BM_J[:, 1] * width], -1)
        pulse = np.exp(-((((BM_Q - t * 0.8) % 0.25) - 0.12) / 0.03) ** 2)
        c = (WHITE * 0.6 + CYAN * 0.4) * (b * (0.7 + 0.6 * pulse))[:, None]
        parts.append(Part(p, (0, 0, 1.0), c, 1.7 * b, 0, 0.05, 0))
        hq = HX_Q ** 1.5 * 25
        a = hq * 2.2 - t * 8 + HX_S * math.pi
        rad = 0.18 + 0.05 * hq ** 0.5
        p = np.stack([tip[0] + rad * np.cos(a), tip[1] + hq, tip[2] + rad * np.sin(a)], -1)
        parts.append(Part(p, (0, 0, 1.0), np.where((HX_S == 0)[:, None], FUCHSIA, CYAN) * b, 1.2 * b, 0, 0.05, 5))
        a = np.linspace(0, 2 * math.pi, 90)
        rings = []
        for j in range(6):
            hy = (t * 6 + j * 2.5) % 15
            r_ = 0.25 + 0.04 * hy
            rings.append(np.stack([tip[0] + r_ * np.cos(a), tip[1] + hy + 0 * a, tip[2] + r_ * np.sin(a)], -1))
        parts.append(Part(np.concatenate(rings), (0, 0, 1.0), CYAN * 0.7 * b + 0.3 * b, 1.0 * b, 0, 0.05, 5))
    dt = t - SHOCK
    if 0 < dt < 3.0:
        R = dt * 3.6
        xs, zs = R * np.cos(RG_A), R * np.sin(RG_A)
        p = np.stack([xs, ground_y(xs, zs) + 0.03, zs], -1)
        v = 1 - dt / 3.0
        parts.append(Part(p, (0, 1.0, 0), (CYAN * 0.8 + WHITE * 0.2) * v, 1.3 * v, 0, 0.3, 5))
        parts.append(Part(p * np.array([0.93, 1, 0.93]), (0, 1.0, 0), FUCHSIA * v * 0.7, 0.8 * v, 0, 0.3, 5))
    if 0 < dt < 4.5:
        t0 = DU_R / 3.6
        a = np.maximum(dt - t0, 0)
        live = (dt > t0) & (a < 1.6)
        if live.any():
            x = DU_R * np.cos(DU_A) + DU_V[:, 0] * a + np.cos(DU_A) * a * 0.8
            z = DU_R * np.sin(DU_A) + DU_V[:, 2] * a + np.sin(DU_A) * a * 0.8
            y = ground_y(x, z) + DU_V[:, 1] * a - 1.5 * a ** 2
            p = np.stack([x, np.maximum(y, GROUND), z], -1)[live]
            parts.append(Part(p, (0, 1.0, 0), np.array([0.55, 0.48, 0.4]) * (1 - a[live] / 1.6)[:, None], 0.0, 0, 0.8, 3))
    # combo: blade trails, spark bursts and flying crescent slashes
    tr = bump(COMBO[0], COMBO[0] + 0.3, COMBO[1] - 0.4, COMBO[1], t)
    if tr > 0.01:
        pts, cols, gl = [], [], []
        q = np.linspace(0.15, 1.02, 140)[:, None]
        for k in range(1, 11):
            hh, s_ = sword_seg(t - 0.022 * k)
            pts.append(hh + s_ * q)
            v = tr * (1 - k / 11)
            cols.append(np.tile((CYAN * (1 - k / 11) + VIOLET * (k / 11)) * 0.75 * v + 0.25 * v, (140, 1)))
            gl.append(np.full(140, 0.9 * v))
        parts.append(Part(np.concatenate(pts), (0, 0, 1.0), np.concatenate(cols), np.concatenate(gl), 0, 0.3, 5))
    for h in HITS:
        a = t - h
        if 0 < a < 1.0:
            hh, s_ = sword_seg(h)
            if a < 0.9:
                age = a / 0.9
                p = hh + s_ * 0.95 + SP_V * a + np.array([0, -4.0, 0]) * a ** 2
                c = (WHITE * (1 - age) + GOLD * age + np.array([1.0, 0.3, 0.1]) * age ** 2) * (1 - age)
                parts.append(Part(p, (0, 0, 1.0), c, 1.4 * (1 - age), 0, 0.4, 5))
            hp_, sp_ = sword_seg(h - 0.08)
            travel = J["Y"] @ np.array([0, 0, 1.0])
            swing = norm(s_ - sp_ + 1e-4)
            cen = hh + s_ * 0.5 + travel * (a * 5.0)
            ang = (SL_Q - 0.5) * 2.2
            rad = 0.7 + 0.5 * a
            p = cen + (np.cos(ang)[:, None] * travel * 0.35 + np.sin(ang)[:, None] * swing) * rad
            v = (1 - a) * (1 - np.abs(SL_Q - 0.5) * 1.6)
            parts.append(Part(p, (0, 0, 1.0), (CYAN * 0.7 + WHITE * 0.3) * v[:, None], 1.2 * v, 0, 0.3, 5))
    return parts


# ------------------------------------------------------------------ renderer
RAMP_ARR = np.array(list(RAMP))
CLS_CHARS = [None, np.array(list("\"',;'`")), np.array(list("|!:|'")), np.array(list(".:~.")),
             np.array(list("*+.")), np.array(list("*+x#o")), np.array(list(RUNES))]


def fog_density(t):
    return (0.15 + 0.22 * (1 - fs(3, 12, t)) - 0.11 * bump(31.2, 32.5, 37.0, 41.0, t)
            + 0.2 * fs(58, 63, t))


def rasterize(t):
    eye, R = camera(t)
    dens = fog_density(t)
    beam = bump(*BEAM, t)
    flash = math.exp(-(t - BEAM[0]) / 0.45) if t > BEAM[0] else 0.0
    kparts, J, pw = knight(t)
    nk = sum(len(p.p) for p in kparts)
    parts = (kparts + grass(t) + scenery(t) + mist(t, dens / 0.37 + 0.3) + sky(t, eye, beam, flash)
             + magic(t, J, pw))
    pos = np.concatenate([p.p for p in parts])
    rel = pos - eye
    cam = rel @ R.T
    z = cam[:, 2]
    fgk = np.concatenate([p.f for p in parts])
    ok = z > 0.12
    dz = rel[:, 2]
    dist_all = np.linalg.norm(rel, axis=1)
    y_at_cliff = eye[1] + rel[:, 1] * (CLIFF_PLANE - eye[2]) / np.where(dz < -1e-6, dz, -1e-6)
    hidden = np.where(dz < -1e-6, y_at_cliff < CLIFF_TOP, rel[:, 1] / (dist_all + 1e-9) < 0.12)
    ok &= ~((fgk < 0.35) & (dist_all > 12) & hidden)
    zc = np.maximum(z, 0.12)
    cc = np.floor((W / 2 + cam[:, 0] / zc * FOC) / cw).astype(int)
    rr = np.floor((RH / 2 - cam[:, 1] / zc * FOC) / ch).astype(int)
    ok &= (cc >= 0) & (cc < COLS) & (rr >= 0) & (rr < ROWS)
    idx = np.nonzero(ok)[0]
    ids = rr[idx] * COLS + cc[idx]
    order = np.argsort(z[idx], kind="stable")
    uid, first = np.unique(ids[order], return_index=True)
    w = idx[order[first]]

    nrm = np.concatenate([p.n for p in parts])[w]
    col = np.concatenate([p.c for p in parts])[w]
    glow = np.concatenate([p.g for p in parts])[w]
    spk = np.concatenate([p.s for p in parts])[w]
    cls = np.concatenate([p.k for p in parts])[w]
    V = norm(-rel[w])
    n = np.where((np.sum(nrm * V, 1) < 0)[:, None], -nrm, nrm)
    diff = np.maximum(n @ LIGHT, 0)
    spec = np.maximum(np.sum(n * norm(LIGHT + V), 1), 0) ** 30 * spk
    rim = (1 - np.abs(np.sum(n * V, 1))) ** 3
    bounce = np.maximum(-n[:, 1], 0) * 0.15
    swl = np.zeros(len(w))
    if pw > 0.05:
        dsw = np.linalg.norm(pos[w] - (J["rhand"] + J["sw"] * 0.6), axis=1)
        swl = pw * 0.4 * np.exp(-dsw / 0.5)
    lum = 0.28 + 0.85 * diff + 0.55 * spec + 0.3 * rim + glow + bounce + swl
    kn = w < nk
    if kn.any():
        backl = np.maximum(n[kn] @ LIGHT2, 0) ** 1.5
        grain = 0.8 + 0.4 * np.modf(np.sin(w[kn] * 12.9898) * 43758.5453)[0].__abs__()
        lum[kn] = (0.1 + 1.1 * diff[kn] + 0.75 * spec[kn] + 0.6 * backl + 0.15 * rim[kn]
                   + glow[kn] + swl[kn]) * grain
    fogf = (1 - np.exp(-dens * dist_all[w])) * fgk[w]
    rgb = (col * lum[:, None] + (spec * 0.45)[:, None] + (rim * 0.25)[:, None] * np.array([0.5, 0.7, 1.0])
           + (bounce * 0.5)[:, None] * np.array([0.3, 0.5, 1.0]) + swl[:, None] * CYAN * 0.6)
    rgb = rgb * (1 - 0.85 * fogf[:, None]) + FOG * (0.3 * fogf)[:, None]
    lumt = np.clip(lum * (0.3 + 0.7 * col.max(1)) * (1 - 0.85 * fogf) + 0.15 * fogf, 0, 1)
    fade = fs(*FADE_IN, t) * (1 - fs(*FADE_OUT, t))
    rgb = (rgb + 0.25 * flash) * fade
    lumt = lumt * fade

    N_ = ROWS * COLS
    Lg, Cg, Dg = np.zeros(N_), np.zeros((N_, 3)), np.full(N_, 1e3)
    Kg, Pg = np.zeros(N_, int), np.zeros(N_, int)
    Lg[uid], Cg[uid], Dg[uid], Kg[uid], Pg[uid] = lumt, rgb, np.log(z[w]), cls, w
    sh = (ROWS, COLS)
    return Lg.reshape(sh), Cg.reshape(sh + (3,)), Dg.reshape(sh), Kg.reshape(sh), Pg.reshape(sh)


def edge_chars(solid, D):
    F = np.where(solid, D, 1e3)
    Fp = np.pad(F, 1, constant_values=1e3)
    nbs = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(F - nb) for nb in nbs], axis=0)
    edge = solid & (jump > 0.12) & (F <= np.min(nbs, axis=0) + 0.02)
    gx = Fp[1:-1, 2:] - Fp[1:-1, :-2]
    gy = Fp[2:, 1:-1] - Fp[:-2, 1:-1]
    a = np.degrees(np.arctan2(-np.clip(gx, -1, 1) / cw, -np.clip(gy, -1, 1) / ch)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, ech


# ------------------------------------------------------------------ text overlays
glyph_cache = {}


def glyph(c, rgb, f=font):
    key = (c, rgb, id(f))
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = f.render(c, True, rgb)
    return s


def big_text(t, gen):
    out = []
    bw, bh = font_big.size("M")
    x0 = W // 2 - bw * len(WATERMARK) // 2
    y0 = RH // 2 - bh // 2
    blink = (t * 2.2) % 1 < 0.55
    base = (220, 235, 255)
    if t < 0.3:
        if blink:
            out.append(("_", x0, y0, base))
    elif t < 1.7:
        n = min(len(WATERMARK), int((t - 0.3) / 1.2 * len(WATERMARK)) + 1)
        for i, c in enumerate(WATERMARK[:n]):
            if t - 0.3 - i * 1.2 / len(WATERMARK) < 0.15:
                c = GLITCH[gen.integers(len(GLITCH))]
            out.append((c, x0 + i * bw, y0, base))
        out.append(("_", x0 + n * bw, y0, base))
    elif t < 2.4:
        for i, c in enumerate(WATERMARK + ("_" if blink else "")):
            pulse = 0.75 + 0.25 * math.sin(t * 12 + i)
            out.append((c, x0 + i * bw, y0, (int(80 * pulse), int(230 * pulse), 255)))
    elif t < WM_END:
        f = 1 - (t - 2.4) / (WM_END - 2.4)
        for i, c in enumerate(WATERMARK):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, x0 + i * bw + int(gen.normal() * 8 * (1 - f)), y0, (int(v * 0.4), int(v * 0.9), v)))
    elif t > FADE_OUT[1] - 0.3:
        a = fs(FADE_OUT[1] - 0.3, FADE_OUT[1] + 0.3, t)
        n = min(len(WATERMARK), int((t - FADE_OUT[1] + 0.3) / 0.7 * len(WATERMARK)) + 1)
        for i, c in enumerate(WATERMARK[:n] + ("_" if blink else "")):
            out.append((c, x0 + i * bw, y0, (int(220 * a), int(235 * a), int(255 * a))))
    return out


# ------------------------------------------------------------------ glitch bursts
GLITCH_AT = [WM_END, RISE[1], POWER[0], BEAM[0], *HITS, TURN[0], 53.5, FADE_OUT[0]]


def glitch_amount(t):
    g = 0.0
    for ti in GLITCH_AT:
        if t >= ti:
            g += math.exp(-(t - ti) / 0.32)
    k = int(t / 3.7)
    gk_ = np.random.default_rng(k + 7)
    t0 = k * 3.7 + gk_.uniform(0.5, 3.0)
    if t0 <= t < t0 + 0.12:
        g += 0.45
    return min(g, 1.0)


def glitch(surf, t, g):
    arr = pygame.surfarray.pixels3d(surf)
    rg = np.random.default_rng(int(t * 24))
    dx = int(2 + 12 * g)
    arr[:, :, 0] = np.roll(arr[:, :, 0].copy(), -dx, axis=0)
    arr[:, :, 2] = np.roll(arr[:, :, 2].copy(), dx, axis=0)
    hgt = arr.shape[1]
    for _ in range(int(3 + 14 * g)):
        y0 = int(rg.integers(0, hgt - 4))
        h = int(rg.integers(3, 6 + int(40 * g)))
        shift = int(rg.normal() * 70 * g)
        band = arr[:, y0:y0 + h]
        band[:] = np.roll(band.copy(), shift, axis=0)
    for _ in range(int(1 + 4 * g)):
        y0 = int(rg.integers(0, hgt - 4))
        h = int(rg.integers(4, 10 + int(50 * g)))
        x0 = int(rg.integers(0, arr.shape[0] // 2))
        band = arr[x0:, y0:y0 + h].astype(np.float32)
        smear = np.maximum.accumulate(band, axis=0) * 0.82
        tint = np.array([[[rg.uniform(0.3, 1.0), rg.uniform(0.6, 1.2), rg.uniform(0.6, 1.3)]]], np.float32)
        arr[x0:, y0:y0 + h] = np.clip(np.maximum(band, smear * tint), 0, 255).astype(np.uint8)
    del arr


HEX = "0123456789ABCDEF"
HUD_WORDS = ["SYNC", "F1", "LINK", "VOID", "ARMOR.OK", "BLADE", "CORE", "SIGNAL", "ORBIT", "FRAME", "LOCK",
             "DRIFT", "NOISE", "PULSE", "GRID"]
SEQ_LABELS = [(0, "BOOT"), (3, "VIGIL"), (13.5, "AWAKEN"), (17, "SKYWARD"), (24.5, "GUARD"), (27.5, "CHARGE"),
              (31, "ASCENSION"), (35, "COSMOS"), (39.5, "DUEL"), (47, "PILGRIM"), (53.5, "HORIZON"), (60.5, "FADE")]
_hud_cache = {}


def hud_text(s_, col, f=None):
    f = f or font_hud
    key = (s_, col, id(f))
    if key not in _hud_cache:
        _hud_cache[key] = f.render(s_, True, col)
    return _hud_cache[key]


def hud(t, g, frame_i):
    out = []
    dim = (120, 128, 140)
    idx = max(i for i, (ts, _) in enumerate(SEQ_LABELS) if ts <= t)
    out.append((hud_text(f"SEQ {idx:02d} // {SEQ_LABELS[idx][1]}", dim), (10, 8)))
    m, sec = divmod(t, 60)
    out.append((hud_text(f"T+{int(m):02d}:{sec:05.2f}", dim), (W - 92, 8)))
    out.append((hud_text(f"F{frame_i:05d}", (90, 96, 108)), (W - 60, 22)))
    J = skeleton(t)
    rp = J["root"]
    out.append((hud_text(f"POS {rp[0]:+.2f} {rp[1]:+.2f} {rp[2]:+.2f}", (90, 96, 108)), (10, RH - 18)))
    if g > 0.12:
        rg = np.random.default_rng(int(t * 14))
        for _ in range(int(4 + 14 * g)):
            kind = rg.integers(0, 3)
            if kind == 0:
                s_ = "".join(HEX[i] for i in rg.integers(0, 16, rg.integers(4, 10)))
            elif kind == 1:
                s_ = HUD_WORDS[rg.integers(len(HUD_WORDS))] + " " + str(rg.integers(10, 9999))
            else:
                s_ = HUD_WORDS[rg.integers(len(HUD_WORDS))]
            v = int(150 + 105 * rg.random())
            out.append((hud_text(s_, (v, v, v)), (int(rg.integers(4, W - 90)), int(rg.integers(4, RH - 14)))))
        if g > 0.45 and rg.random() < 0.6:
            word = ["lucas_de\\/", "SYNC", "VOID"][rg.integers(3)]
            out.append((hud_text(word, (40, 70, 255), font_big), (int(rg.integers(0, W - 200)), int(rg.integers(40, RH - 80)))))
    return out


def signature():
    sw, shh = font_small.size(WATERMARK)
    return [(glyph(WATERMARK, (70, 90, 110), font_small), (W - sw - 12, H - shh - 8))]


def render(t, gen, frame_i=0, fps=30):
    screen.fill((0, 0, 0))
    blits = []
    Lg, Cg, Dg, Kg, Pg = rasterize(t)
    filled = Lg > 0.025
    solid = filled & (Kg == 0)
    edge, ech = edge_chars(solid, Dg)
    chars = RAMP_ARR[np.clip((np.clip(Lg, 0, 1) ** 0.85 * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
    chars = np.where(edge, ech, chars)
    for k in range(1, 7):
        m = Kg == k
        if m.any():
            arr = CLS_CHARS[k]
            if k in (3, 4):
                pick = np.clip((Lg * len(arr) * 1.4).astype(int), 0, len(arr) - 1)
                pick = len(arr) - 1 - pick if k == 4 else pick
            elif k == 6:
                pick = (Pg + int(t * 3)) % len(arr)
            else:
                pick = Pg % len(arr)
            chars = np.where(m, arr[pick], chars)
    colr = np.where(edge[..., None], Cg * 1.2 + 0.04, Cg)
    colr = (np.clip(colr, 0, 1) * 255 // 8 * 8).astype(int)
    rs, cs = np.nonzero(filled)
    for r_, c_, chh, rgb in zip(rs.tolist(), cs.tolist(), chars[rs, cs].tolist(), colr[rs, cs].tolist()):
        if rgb[0] == 0 and rgb[1] == 0 and rgb[2] == 0:
            continue
        blits.append((glyph(chh, tuple(rgb)), (c_ * cw, r_ * ch)))
    for c, x, y, rgb in big_text(t, gen):
        blits.append((glyph(c, rgb, font_big), (x, y)))
    screen.blits(blits, doreturn=False)
    view = screen.subsurface((0, 0, W, RH))
    for div in (5, 16):
        small = pygame.transform.smoothscale(view, (W // div, RH // div))
        view.blit(pygame.transform.smoothscale(small, (W, RH)), (0, 0), special_flags=pygame.BLEND_ADD)
    g = glitch_amount(t)
    if g > 0.03:
        glitch(view, t, g)
    if t > WM_END * 0.9:
        screen.blits(hud(t, g, frame_i), doreturn=False)


def main():
    gen = np.random.default_rng(5)
    start = time.perf_counter()
    frame_i = 0
    clock = pygame.time.Clock()
    last = time.perf_counter()
    fps_avg, fps_shown = 30.0, 30
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = frame_i / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        render(t, gen, frame_i, fps_shown)
        pygame.display.flip()
        now = time.perf_counter()
        if not RECORD:
            fps_avg = fps_avg * 0.9 + 0.1 / max(now - last, 1e-3)
            fps_shown = int(round(fps_avg))
        last = now
        if RECORD:
            pygame.image.save(screen, f"{OUT_DIR}/f_{frame_i:04d}.png")
            if frame_i + 1 >= int(DURATION * FPS_RECORD):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame_i += 1


if __name__ == "__main__":
    main()
