import math
import os
import sys
import time

print("art by lucas_de\\/", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 760, 900
FONT_SIZE = 7
FPS_RECORD = 30
DURATION = 24.0            # seamless loop
WATERMARK = "lucas_de\\/"
RAMP = ".'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
FOC = 1.05 * H
GROUND = -1.0

RECORD = "--record" in sys.argv
OUT_DIR = "frames_knight"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("knight.py")
MONO = "consolas,menlo,dejavusansmono,liberationmono,couriernew"
font = pygame.font.SysFont(MONO, FONT_SIZE, bold=True)
font_small = pygame.font.SysFont(MONO, 12, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

STEEL = np.array([0.8, 0.81, 0.84])
MAIL = np.array([0.62, 0.63, 0.66])
CLOTH = np.array([0.72, 0.7, 0.66])
LEATHER = np.array([0.3, 0.2, 0.14])
BLOOD = np.array([0.62, 0.02, 0.04])
WOOD = np.array([0.42, 0.3, 0.2])
WHITE = np.array([1.0, 1.0, 1.0])


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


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
    return GROUND + 0.03 * np.sin(x * 1.3) * np.cos(z * 1.1)


class Part:
    """a batch of points: position, normal, colour, glow, specular, knight flag, char class"""
    __slots__ = ("p", "n", "c", "g", "s", "kn", "k")

    def __init__(self, p, n, c, g=0.0, s=0.0, kn=False, k=0):
        m = len(p)
        self.p = p
        self.n = np.broadcast_to(np.asarray(n, float), (m, 3))
        self.c = np.broadcast_to(np.asarray(c, float), (m, 3))
        self.g = np.broadcast_to(np.asarray(g, float), (m,))
        self.s = np.broadcast_to(np.asarray(s, float), (m,))
        self.kn = np.broadcast_to(np.asarray(kn, bool), (m,))
        self.k = np.broadcast_to(np.asarray(k, int), (m,))


# ------------------------------------------------------------------ camera: slow seamless drift around the knight
def camera(t):
    a = 2 * math.pi * t / DURATION
    ang = 0.55 + 0.1 * math.sin(a)
    dist = 2.85 + 0.08 * math.sin(2 * a)
    eye = np.array([math.sin(ang) * dist, -0.05 + 0.04 * math.sin(a + 1), math.cos(ang) * dist])
    tgt = np.array([0.0, -0.42, 0.05])
    fwd = norm(tgt - eye)
    right = norm(np.cross(fwd, [0.0, 1.0, 0.0]))
    up = np.cross(right, fwd)
    return eye, np.stack([right, up, fwd])


# ------------------------------------------------------------------ kneeling pose
# the knight faces +z; his right side is +x. Right knee up, left knee on the ground,
# left hand on the pommel of the planted sword, right forearm resting on the raised knee.
POSE = dict(py=-0.43, lean=0.24, twist=-0.18, hp=0.62, hy=-0.25,
            rsp=0.72, rsr=-0.02, re=0.35, lsp=1.15, lsr=-0.35, le=0.55,
            rhp=1.28, rhr=0.12, rk=1.42, lhp=0.12, lhr=0.06, lk=1.62)


def limb(p, r):
    return np.array([math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p), math.sin(p)])


def skeleton(t):
    P = dict(POSE)
    br = math.sin(2 * math.pi * t / 4.0)                  # slow, laboured breathing
    sway = math.sin(2 * math.pi * t / DURATION)
    P["py"] += 0.006 * br
    P["lean"] += 0.015 * br + 0.01 * sway
    P["hp"] += 0.03 * br
    P["hy"] += 0.04 * sway
    P["rsp"] += 0.02 * br
    Rt = roty(P["twist"]) @ rotx(P["lean"])
    pelvis = np.array([0.0, P["py"], 0.0])
    J = {"Rt": Rt, "br": br}

    def up_body(v):
        return pelvis + Rt @ np.asarray(v, float)

    for side, s in (("r", 1.0), ("l", -1.0)):
        hip = pelvis + np.array([0.12 * s, -0.05, 0.0])
        knee = hip + limb(P[side + "hp"], P[side + "hr"] * s) * 0.42
        ankle = knee + limb(P[side + "hp"] - P[side + "k"], P[side + "hr"] * s) * 0.42
        sh = up_body([0.22 * s, 0.5, 0.0])
        elbow = sh + Rt @ limb(P[side + "sp"], P[side + "sr"] * s) * 0.3
        hand = elbow + Rt @ limb(P[side + "sp"] + P[side + "e"], P[side + "sr"] * s) * 0.28
        J.update({side + "hip": hip, side + "knee": knee, side + "ankle": ankle,
                  side + "sh": sh, side + "elbow": elbow, side + "hand": hand})
    J["pelvis"] = pelvis
    J["chest"] = up_body([0, 0.3, 0.02])
    J["neck"] = up_body([0, 0.58, 0])
    Rh = Rt @ roty(P["hy"]) @ rotx(P["hp"])
    J["Rh"] = Rh
    J["head"] = J["neck"] + Rh @ np.array([0, 0.13, 0.02])
    return J


# ------------------------------------------------------------------ knight geometry (fixed per-point parameters)
SPEC = [("helm", 2400), ("coif", 3200), ("mantle", 3600), ("torso", 5200), ("belt", 700), ("skirt", 5200),
        ("ruarm", 1300), ("luarm", 1300), ("rfarm", 1200), ("lfarm", 1200), ("rgaunt", 600), ("lgaunt", 600),
        ("rthigh", 2200), ("lthigh", 2200), ("rpoley", 500), ("lpoley", 500), ("rshin", 1700), ("lshin", 1700),
        ("rboot", 900), ("lboot", 900), ("blade", 2600), ("guard", 400), ("grip", 300), ("pommel", 300),
        ("arrow", 500), ("fletch", 300), ("blood", 900)]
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


def mail_tex(a, b):
    """interlocking ring pattern from two surface coordinates"""
    return 0.62 + 0.38 * np.abs(np.sin(a) * np.sin(b + 0.5 * a))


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
    return p, n, s * L, th


def knight(t):
    J = skeleton(t)
    Rt, Rh = J["Rt"], J["Rh"]
    up_v, fwd, side_v = Rt @ np.array([0, 1.0, 0]), Rt @ np.array([0, 0, 1.0]), Rt @ np.array([1.0, 0, 0])
    parts = []

    def add(p, n, c, s=0.6, g=0.0):
        parts.append(Part(p, n, c, g, s, True, 0))

    def lon_lat(d):
        return np.arctan2(d[:, 0], d[:, 2]), np.arcsin(np.clip(d[:, 1], -1, 1))

    # kettle helm over a mail coif, face opening dark
    p, n, d = ell("helm", J["head"] + Rh @ np.array([0, 0.035, 0]), np.array([0.125, 0.11, 0.135]), Rh)
    lo, la = lon_lat(d)
    keep = la > -0.15
    c = np.tile(STEEL, (len(p), 1))
    c[np.abs(la + 0.1) < 0.07] = STEEL * 0.55
    c[np.abs(lo) < 0.06] = STEEL * 1.15
    add(p[keep], n[keep], c[keep], 1.3)
    p, n, d = ell("coif", J["head"] - Rh @ np.array([0, 0.03, 0]), np.array([0.12, 0.15, 0.13]), Rh)
    lo, la = lon_lat(d)
    face = (d[:, 2] > 0.55) & (la > -0.45) & (la < 0.35)
    c = MAIL * mail_tex(lo * 34, la * 30)[:, None]
    c[face] = 0.03
    add(p, n, c, 0.35)
    # mail mantle around the neck and shoulders
    p, n, d = ell("mantle", J["neck"] - up_v * 0.06, np.array([0.27, 0.13, 0.19]), Rt)
    lo, la = lon_lat(d)
    keep = la > -0.2
    c = MAIL * mail_tex(lo * 40, la * 24)[:, None]
    add(p[keep], n[keep], c[keep], 0.35)
    # torso: mail hauberk under a cloth surcoat with deep folds
    p, n, d = ell("torso", J["chest"] - up_v * 0.05, np.array([0.205, 0.3, 0.145]) * (1 + 0.012 * J["br"]), Rt)
    lo, la = lon_lat(d)
    surcoat = np.abs(lo) < 1.25
    folds = 0.62 + 0.38 * np.sin(lo * 9 + 1.5 * np.sin(la * 4)) ** 2
    c = np.where(surcoat[:, None], CLOTH * folds[:, None], MAIL * mail_tex(lo * 40, la * 40)[:, None])
    add(p, n, c, 0.25)
    s = KS[SL["belt"]]
    th = KT[SL["belt"]]
    loc = np.stack([0.19 * np.cos(th), 0.03 * (s - 0.5), 0.15 * np.sin(th)], -1)
    buckle = np.abs(th - math.pi / 2) < 0.18
    add(J["pelvis"] + (loc + np.array([0, 0.06, 0])) @ Rt.T, norm(loc * np.array([1, 0, 1])) @ Rt.T,
        np.where(buckle[:, None], STEEL, LEATHER), 0.4)
    # surcoat skirt: drapes over the raised right thigh, falls to the ground on the left
    u, v = KU[SL["skirt"]], KV[SL["skirt"]]
    ang = u * 2 * math.pi
    top = J["pelvis"] + (np.stack([0.19 * np.sin(ang), np.full_like(u, 0.04), 0.15 * np.cos(ang)], -1)) @ Rt.T
    rthigh_dir = norm(J["rknee"] - J["rhip"])
    front_r = np.clip(np.cos(ang - 0.5), 0, 1) ** 2
    drop = np.array([0, -1.0, 0]) * (1 - front_r)[:, None] + rthigh_dir * front_r[:, None]
    outward = norm((np.stack([np.sin(ang), 0 * u, np.cos(ang)], -1)) @ Rt.T)
    length = 0.5 - 0.06 * front_r
    p = top + drop * (v * length)[:, None] + outward * (0.08 * v + 0.02 * np.sin(ang * 14) * v)[:, None]
    p[:, 1] = np.maximum(p[:, 1], ground_y(p[:, 0], p[:, 2]) + 0.01)
    folds = 0.55 + 0.45 * np.sin(ang * 14 + v * 2) ** 2
    hem = v > 0.95
    c = CLOTH * folds[:, None]
    c[hem] = CLOTH * 0.45
    add(p, norm(outward + drop * 0.2), c, 0.2)
    # arms (mail), gauntlets
    for sd, sgn in (("r", 1), ("l", -1)):
        p, n, a, th = capsule(sd + "uarm", J[sd + "sh"], J[sd + "elbow"], 0.065, 0.055)
        add(p, n, MAIL * mail_tex(a * 160, th * 7)[:, None], 0.35)
        p, n, a, th = capsule(sd + "farm", J[sd + "elbow"], J[sd + "hand"], 0.055, 0.05)
        add(p, n, MAIL * mail_tex(a * 160, th * 7)[:, None], 0.35)
        fd = norm(J[sd + "hand"] - J[sd + "elbow"])
        p, n, d = ell(sd + "gaunt", J[sd + "hand"] + fd * 0.03, np.array([0.055, 0.06, 0.055]), np.eye(3))
        add(p, n, LEATHER * 1.4 * (0.7 + 0.3 * (d[:, 1] > 0))[:, None], 0.3)
        # legs: mail chausses, steel knee cops, boots
        p, n, a, th = capsule(sd + "thigh", J[sd + "hip"], J[sd + "knee"], 0.09, 0.075)
        add(p, n, MAIL * mail_tex(a * 160, th * 8)[:, None], 0.35)
        p, n, d = ell(sd + "poley", J[sd + "knee"] + np.array([0, 0.0, 0.035]) @ Rt.T, np.array([0.075, 0.075, 0.07]), Rt)
        add(p, n, STEEL * (0.8 + 0.2 * (np.abs(d[:, 1]) > 0.3))[:, None], 1.3)
        p, n, a, th = capsule(sd + "shin", J[sd + "knee"], J[sd + "ankle"], 0.07, 0.058)
        add(p, n, MAIL * mail_tex(a * 160, th * 8)[:, None], 0.35)
        p, n, d = ell(sd + "boot", J[sd + "ankle"] + np.array([0, -0.035, 0.06]) @ Rt.T, np.array([0.065, 0.055, 0.14]), Rt)
        add(p, n, LEATHER * 1.2, 0.3)
    # longsword planted point-down, the left hand on the pommel
    hand = J["lhand"]
    sw = norm(np.array([0.02, -1.0, 0.06]))
    perp = norm(np.cross(sw, np.array([0, 0, 1.0])))
    flat = np.cross(sw, perp)
    q = KU[SL["blade"]]
    wv = 2 * KV[SL["blade"]] - 1
    wdt = 0.045 * (1 - 0.85 * q ** 5)
    fsg = np.sign(KD[SL["blade"], 0])
    blen = (hand[1] + 0.14 - GROUND + 0.1)
    pb = hand + sw * (0.14 + blen * q)[:, None] + perp * (wdt * wv)[:, None] + flat * (0.005 * fsg)[:, None]
    fuller = (np.abs(wv) < 0.22) & (q < 0.8)
    cb = np.where(fuller[:, None], STEEL * 0.6, STEEL * (0.9 + 0.1 * np.abs(wv))[:, None])
    add(pb, flat[None, :] * fsg[:, None], cb, 1.6)
    qg = KU[SL["guard"]] * 2 - 1
    add(hand + sw * (0.12 + 0.02 * qg ** 2)[:, None] + perp * (0.2 * qg)[:, None] + KD[SL["guard"]] * 0.017,
        KD[SL["guard"]], STEEL, 1.4)
    p, n, a, th = capsule("grip", hand - sw * 0.02, hand + sw * 0.11, 0.022, 0.022)
    add(p, n, LEATHER * (0.6 + 0.4 * ((a * 80) % 1 < 0.5))[:, None], 0.2)
    p, n, d = ell("pommel", hand - sw * 0.05, np.array([0.035, 0.035, 0.035]), np.eye(3))
    add(p, n, STEEL, 1.5)
    # arrow lodged in the right shoulder blade, blood running down the back
    entry = J["chest"] + Rt @ np.array([0.11, 0.1, -0.15])
    adir = norm(Rt @ np.array([0.45, 0.55, -0.7]))
    q = KU[SL["arrow"]]
    th = KT[SL["arrow"]]
    _, b1, b2 = frame(adir[None, :])
    shaft = entry + adir * (q * 0.62)[:, None] + (np.cos(th)[:, None] * b1 + np.sin(th)[:, None] * b2) * 0.014
    add(shaft, norm(np.cos(th)[:, None] * b1 + np.sin(th)[:, None] * b2), WOOD, 0.3)
    q = KU[SL["fletch"]]
    vane = (KV[SL["fletch"]] * 3).astype(int)
    va = vane * 2 * math.pi / 3 + 0.4
    vd = np.cos(va)[:, None] * b1 + np.sin(va)[:, None] * b2
    hgt = 0.04 * np.sin(np.pi * q) * KD[SL["fletch"], 1].__abs__()
    p = entry + adir * (0.5 + 0.12 * q)[:, None] + vd * hgt[:, None]
    add(p, vd, np.array([0.55, 0.06, 0.06]), 0.1)
    q = KU[SL["blood"]]
    trail = entry + Rt @ np.array([0, 0, -0.012]) + (np.stack([0.018 * np.sin(q * 11), -0.55 * q, -0.04 * q + 0.03 * q ** 2], -1)) @ Rt.T
    trail += (KD[SL["blood"]] * np.array([0.012, 0.004, 0.004])) * (1 - 0.6 * q)[:, None]
    drip = 0.6 + 0.4 * np.exp(-(((q - (t * 0.09) % 1) % 1) / 0.04) ** 2)
    add(trail, -fwd, BLOOD * drip[:, None], 0.8, 0.12)
    return parts, J


# ------------------------------------------------------------------ poppy field, grass, sky
gs = np.random.default_rng(21)


def field_pts(n, zmin, zmax, xspan):
    z = zmax - (zmax - zmin) * gs.random(n) ** 2.6
    x = gs.uniform(-1, 1, n) * (xspan + 0.35 * np.abs(z)) + 0.8
    return x, z


NBL = 9000
BX, BZ = field_pts(NBL, -14.0, 2.3, 2.6)
BH = gs.uniform(0.1, 0.34, NBL)
BPH = gs.uniform(0, 2 * math.pi, NBL)
GCOL = np.array([[0.2, 0.5, 0.24], [0.3, 0.55, 0.2], [0.14, 0.44, 0.3]])[gs.integers(0, 3, NBL)] * gs.uniform(0.6, 1.2, NBL)[:, None]
FR = np.linspace(0.2, 1.0, 5)
NPOP = 3600
PX, PZ = field_pts(NPOP, -14.0, 2.3, 2.6)
_near = (np.abs(PX) < 0.45) & (np.abs(PZ) < 0.55)
PX = np.where(_near, PX + np.sign(PX + 1e-3) * 0.5, PX)
PH = gs.uniform(0.18, 0.42, NPOP)
PPH = gs.uniform(0, 2 * math.pi, NPOP)
POP_RED = np.array([0.88, 0.07, 0.07]) * gs.uniform(0.6, 1.15, NPOP)[:, None]
_pk = 14
_pa = np.tile(np.linspace(0, 2 * math.pi, _pk, endpoint=False), NPOP)
_pr = np.tile(np.where(np.arange(_pk) < 2, 0.0, 1.0), NPOP) * gs.uniform(0.55, 1.0, NPOP * _pk)
_pi = np.repeat(np.arange(NPOP), _pk)
NSOIL = 6000
SX, SZ = field_pts(NSOIL, -14.0, 2.3, 2.6)
NPET = 60
PET0 = np.stack([gs.uniform(-3, 3, NPET), gs.uniform(-0.9, 0.6, NPET), gs.uniform(-3, 2, NPET)], -1)
PET_PH = gs.uniform(0, 6.28, (NPET, 3))
NST = 900
_d = unit(NST, gs)
_d[:, 1] = np.abs(_d[:, 1]) * 0.9 + 0.03
ST_P = norm(_d) * 140
ST_B = gs.random(NST) ** 3
ST_PH = gs.uniform(0, 6.28, NST)


def field(t):
    a = 2 * math.pi * t / DURATION
    wind = 0.16 * np.sin(a * 3 + BX * 0.9 + BZ * 0.6 + BPH * 0.3) + 0.08
    base = np.stack([BX, ground_y(BX, BZ), BZ], -1)
    lean = np.stack([wind, 0 * wind, 0.3 * wind], -1)
    f = FR[None, :, None]
    h = BH[:, None, None]
    p = (base[:, None, :] + np.array([0, 1.0, 0]) * h * f + lean[:, None, :] * h * f ** 2).reshape(-1, 3)
    c = np.repeat(GCOL, len(FR), 0) * np.tile(0.5 + 0.6 * FR, NBL)[:, None]
    parts = [Part(p, (0, 1.0, 0.3), c, 0, 0.05, False, 1),
             Part(np.stack([SX, ground_y(SX, SZ), SZ], -1), (0, 1.0, 0), np.array([0.05, 0.1, 0.05]), 0, 0, False, 1)]
    sway = 0.05 * np.sin(a * 3 + PX * 0.9 + PZ * 0.6 + PPH) + 0.02
    top = np.stack([PX + sway, ground_y(PX, PZ) + PH, PZ + 0.3 * sway], -1)
    sz = 0.07 + 0.02 * np.sin(PPH * 3)
    ring = np.stack([np.cos(_pa) * _pr, 0.35 * _pr ** 2, np.sin(_pa) * _pr], -1) * sz[_pi, None]
    pc = np.where((_pr < 0.05)[:, None], np.array([0.05, 0.03, 0.04]), POP_RED[_pi] * (0.65 + 0.35 * _pr)[:, None])
    parts.append(Part(top[_pi] + ring, norm(ring + np.array([0, 0.05, 0])), pc, 0.05, 0.15, False, 0))
    q = np.linspace(0.15, 0.9, 3)
    stem = (np.stack([PX, ground_y(PX, PZ), PZ], -1)[:, None, :] * (1 - q[None, :, None])
            + top[:, None, :] * q[None, :, None]).reshape(-1, 3)
    parts.append(Part(stem, (0, 1.0, 0.3), np.array([0.12, 0.28, 0.1]), 0, 0, False, 1))
    # a few petals drifting on the wind
    pp = PET0 + np.stack([((t * 0.25 + PET_PH[:, 0]) % 6) - 3 + 0 * PET0[:, 0], 0.15 * np.sin(a * 4 + PET_PH[:, 1]),
                          0.2 * np.sin(a * 2 + PET_PH[:, 2])], -1) * np.array([1, 1, 1])
    pp[:, 0] = PET0[:, 0] + ((t * 0.25 + PET_PH[:, 0]) % 6) - 3
    parts.append(Part(pp, (0, 0, 1.0), np.array([0.9, 0.1, 0.08]), 0.2, 0, False, 0))
    tw = 0.55 + 0.45 * np.sin(t * (1.5 + 3 * ST_B) + ST_PH)
    parts.append(Part(ST_P, -norm(ST_P), WHITE * ((0.25 + 0.75 * ST_B) * tw)[:, None], 0.4 * ST_B, 0, False, 4))
    return parts


# ------------------------------------------------------------------ renderer
LIGHT = norm(np.array([-0.2, 0.8, 0.68]))
LIGHT2 = norm(np.array([0.7, 0.3, -0.65]))
RAMP_ARR = np.array(list(RAMP))
CLS_CHARS = [None, np.array(list("\"',;'`.")), None, None, np.array(list("*+.."))]


def rasterize(t):
    eye, R = camera(t)
    kparts, J = knight(t)
    parts = kparts + field(t)
    pos = np.concatenate([p.p for p in parts])
    rel = pos - eye
    cam = rel @ R.T
    z = cam[:, 2]
    ok = z > 0.12
    zc = np.maximum(z, 0.12)
    cc = np.floor((W / 2 + cam[:, 0] / zc * FOC) / cw).astype(int)
    rr = np.floor((H * 0.46 - cam[:, 1] / zc * FOC) / ch).astype(int)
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
    kn = np.concatenate([p.kn for p in parts])[w]
    cls = np.concatenate([p.k for p in parts])[w]
    V = norm(-rel[w])
    n = np.where((np.sum(nrm * V, 1) < 0)[:, None], -nrm, nrm)
    diff = np.maximum(n @ LIGHT, 0)
    spec = np.maximum(np.sum(n * norm(LIGHT + V), 1), 0) ** 28 * spk
    back = np.maximum(n @ LIGHT2, 0) ** 1.5
    rim = (1 - np.abs(np.sum(n * V, 1))) ** 3
    grain = 0.9 + 0.2 * np.abs(np.modf(np.sin(w * 12.9898) * 43758.5453)[0])
    lum = np.where(kn, (0.1 + 1.3 * diff + 0.8 * spec + 0.6 * back + 0.15 * rim) * grain,
                   0.25 + 0.75 * diff + 0.2 * spec) + glow
    dist = np.linalg.norm(rel[w], axis=1)
    fog = np.where(cls == 4, 0.0, 1 - np.exp(-0.05 * dist))
    rgb = (col * lum[:, None] + (spec * 0.4)[:, None] + (back * 0.18 * kn)[:, None] * np.array([0.7, 0.8, 1.0]))
    rgb = rgb * (1 - 0.8 * fog[:, None])
    lumt = np.clip(lum * np.where(kn, 0.95, 0.35 + 0.65 * col.max(1)) * (1 - 0.8 * fog), 0, 1)
    fade = float(ss(0.0, 0.8, t)) if RECORD else 1.0
    N_ = ROWS * COLS
    Lg, Cg, Dg = np.zeros(N_), np.zeros((N_, 3)), np.full(N_, 1e3)
    Kg, Pg = np.zeros(N_, int), np.zeros(N_, int)
    Lg[uid], Cg[uid], Dg[uid], Kg[uid], Pg[uid] = lumt * fade, rgb * fade, np.log(z[w]), cls, w
    sh = (ROWS, COLS)
    return Lg.reshape(sh), Cg.reshape(sh + (3,)), Dg.reshape(sh), Kg.reshape(sh), Pg.reshape(sh)


def edge_chars(solid, D):
    F = np.where(solid, D, 1e3)
    Fp = np.pad(F, 1, constant_values=1e3)
    nbs = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(F - nb) for nb in nbs], axis=0)
    edge = solid & (jump > 0.15) & (F <= np.min(nbs, axis=0) + 0.02)
    gx = Fp[1:-1, 2:] - Fp[1:-1, :-2]
    gy = Fp[2:, 1:-1] - Fp[:-2, 1:-1]
    a = np.degrees(np.arctan2(-np.clip(gx, -1, 1) / cw, -np.clip(gy, -1, 1) / ch)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, ech


glyph_cache = {}


def glyph(c, rgb, f=font):
    key = (c, rgb, id(f))
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = f.render(c, True, rgb)
    return s


def render(t):
    screen.fill((0, 0, 0))
    Lg, Cg, Dg, Kg, Pg = rasterize(t)
    filled = Lg > 0.02
    edge, ech = edge_chars(filled & (Kg == 0), Dg)
    chars = RAMP_ARR[np.clip((np.clip(Lg, 0, 1) ** 0.8 * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
    chars = np.where(edge, ech, chars)
    m = Kg == 1
    chars = np.where(m, CLS_CHARS[1][Pg % len(CLS_CHARS[1])], chars)
    m = Kg == 4
    arr = CLS_CHARS[4]
    chars = np.where(m, arr[np.clip(((1 - Lg) * len(arr)).astype(int), 0, len(arr) - 1)], chars)
    colr = (np.clip(np.where(edge[..., None], Cg * 1.15 + 0.03, Cg), 0, 1) * 255 // 8 * 8).astype(int)
    rs, cs = np.nonzero(filled)
    blits = []
    for r_, c_, chh, rgb in zip(rs.tolist(), cs.tolist(), chars[rs, cs].tolist(), colr[rs, cs].tolist()):
        if rgb[0] == 0 and rgb[1] == 0 and rgb[2] == 0:
            continue
        blits.append((glyph(chh, tuple(rgb)), (c_ * cw, r_ * ch)))
    screen.blits(blits, doreturn=False)
    small = pygame.transform.smoothscale(screen, (W // 6, H // 6))
    screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)
    # slight chromatic fringe: red pushed right, blue pushed left
    arr = pygame.surfarray.pixels3d(screen)
    arr[:, :, 0] = np.maximum(arr[:, :, 0], np.roll(arr[:, :, 0], 2, axis=0))
    arr[:, :, 2] = np.roll(arr[:, :, 2], -1, axis=0)
    del arr
    sw_, sh_ = font_small.size(WATERMARK)
    screen.blit(font_small.render(WATERMARK, True, (70, 76, 88)), (W - sw_ - 10, H - sh_ - 8))


def main():
    start = time.perf_counter()
    frame_i = 0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
        t = frame_i / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        render(t)
        pygame.display.flip()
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
