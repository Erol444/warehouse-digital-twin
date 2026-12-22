"""Blender digital twin. Every dimension/position below was read from the calibrated rectifications (work/*.jpg).
Run: blender -b -P s10_build.py"""

import json
import math
import os
import random

import bpy
from mathutils import Matrix, Vector

random.seed(7)
HERE = os.getcwd()
CAL = json.load(open(HERE + "/estimates.json"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
COL = {}


def col(n):
    if n not in COL:
        COL[n] = bpy.data.collections.new(n)
        scn.collection.children.link(COL[n])
    return COL[n]


# ---------------------------------------------------------------- materials
def mat(
    n,
    rgb,
    rough=0.6,
    metal=0.0,
    tex=None,
    bump=0.0,
    scale=8.0,
    var=0.12,
    emit=0,
    alpha=1,
):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    T = m.node_tree
    b = T.nodes["Principled BSDF"]
    m.diffuse_color = (*rgb, 1)
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    if emit:
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = emit
    if tex:
        co = (
            T.nodes.new("ShaderNodeNewGeometry")
            if tex == "noise"
            else T.nodes.new("ShaderNodeTexCoord")
        )
        N = T.nodes.new("ShaderNodeTexNoise")
        N.inputs["Scale"].default_value = scale
        N.inputs["Detail"].default_value = 6
        if tex == "grain":
            mp = T.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (9, 9, 0.6)
            T.links.new(co.outputs["Object"], mp.inputs[0])
            T.links.new(mp.outputs[0], N.inputs["Vector"])
        else:
            T.links.new(co.outputs["Position"], N.inputs["Vector"])
        r = T.nodes.new("ShaderNodeMapRange")
        r.inputs[1].default_value = 0.3
        r.inputs[2].default_value = 0.7
        r.inputs[3].default_value = 1 - var
        r.inputs[4].default_value = 1 + var
        mx = T.nodes.new("ShaderNodeVectorMath")
        mx.operation = "SCALE"
        mx.inputs[0].default_value = rgb
        T.links.new(N.outputs[0], r.inputs[0])
        T.links.new(r.outputs[0], mx.inputs["Scale"])
        T.links.new(mx.outputs[0], b.inputs["Base Color"])
        if bump:
            B = T.nodes.new("ShaderNodeBump")
            B.inputs["Strength"].default_value = bump
            T.links.new(N.outputs[0], B.inputs["Height"])
            T.links.new(B.outputs[0], b.inputs["Normal"])
    return m


M = dict(
    floor=mat("Concrete", (0.17, 0.165, 0.16), 0.42, tex="noise", scale=0.35, var=0.22),
    wall=mat("Cladding", (0.52, 0.53, 0.54), 0.55, 0.1),
    dado=mat("Dado", (0.55, 0.56, 0.57), 0.7),
    stripe=mat("BlueStripe", (0.02, 0.09, 0.28), 0.5),
    steel=mat("GreySteel", (0.36, 0.38, 0.40), 0.45, 0.3),
    clere=mat("Clerestory", (0.85, 0.9, 0.95), 0.3, emit=0.5),
    upr=mat("RackBlue", (0.015, 0.06, 0.16), 0.45, 0.2),
    beam=mat("RackOrange", (0.55, 0.055, 0.012), 0.42, 0.1),
    deck=mat("DarkDeck", (0.03, 0.032, 0.042), 0.5),
    yel=mat("SafetyYellow", (0.85, 0.45, 0.02), 0.45),
    blk=mat("Black", (0.012, 0.012, 0.014), 0.45),
    white=mat("White", (0.75, 0.76, 0.77), 0.45),
    wood=mat("PalletWood", (0.52, 0.31, 0.14), 0.75, tex="grain", scale=3, var=0.25),
    crate=mat("CrateWood", (0.50, 0.29, 0.12), 0.7, tex="grain", scale=4, var=0.3),
    blue=mat("ConveyorBlue", (0.02, 0.10, 0.42), 0.4, 0.1),
    roll=mat("Rollers", (0.55, 0.57, 0.6), 0.28, 0.85),
    belt=mat("ConveyorBed", (0.42, 0.44, 0.47), 0.35, 0.6),
    shelf=mat("ShelfBlue", (0.02, 0.09, 0.25), 0.45, 0.15),
    red=mat("Red", (0.5, 0.012, 0.015), 0.4),
    rail=mat("RailOrange", (0.55, 0.09, 0.03), 0.45),
    org=mat("Orange", (0.75, 0.14, 0.02), 0.45),
    green=mat("Green", (0.01, 0.16, 0.05), 0.5),
    teal=mat("MachineTeal", (0.02, 0.13, 0.2), 0.4, 0.2),
    roof=mat("OfficeRoof", (0.06, 0.063, 0.07), 0.22, 0.6),
    pane=mat("OfficePanel", (0.42, 0.46, 0.52), 0.3, 0.1),
    frame=mat("OfficeFrame", (0.02, 0.022, 0.028), 0.4, 0.3),
    mdeck=mat("MezzDeck", (0.5, 0.51, 0.53), 0.4, 0.3),
    drum=mat("DrumBlue", (0.02, 0.14, 0.42), 0.35),
    line=mat("LineYellow", (0.8, 0.43, 0.03), 0.6),
    lblue=mat("LineBlue", (0.25, 0.55, 0.72), 0.6),
    lgrn=mat("LineGreen", (0.15, 0.55, 0.38), 0.6),
    lwht=mat("LineWhite", (0.7, 0.7, 0.7), 0.6),
    sign=mat("SignNavy", (0.01, 0.035, 0.09), 0.5),
    desk=mat("Desk", (0.55, 0.33, 0.15), 0.5),
    tape=mat("Tape", (0.66, 0.52, 0.35), 0.35),
    label=mat("Label", (0.82, 0.82, 0.8), 0.6),
    dark=mat("TrailerDark", (0.05, 0.05, 0.055), 0.8),
    lamp=mat("Lamp", (1, 0.97, 0.9), 0.3, emit=6),
)
M["fl"] = mat("ForkliftYellow", (0.8, 0.38, 0.01), 0.35)
CART = [
    mat(f"Carton{i}", c, 0.72, tex="noise", scale=1.3, var=0.10)
    for i, c in enumerate(
        [
            (0.43, 0.235, 0.10),
            (0.37, 0.195, 0.08),
            (0.49, 0.28, 0.13),
            (0.33, 0.175, 0.075),
        ]
    )
]
TOTE = [M["yel"], M["green"], M["white"], CART[0], M["stripe"]]
# corrugated cladding bump
T = M["wall"].node_tree
g = T.nodes.new("ShaderNodeNewGeometry")
s = T.nodes.new("ShaderNodeSeparateXYZ")
a = T.nodes.new("ShaderNodeMath")
a.operation = "ADD"
k = T.nodes.new("ShaderNodeMath")
k.operation = "MULTIPLY"
k.inputs[1].default_value = 15
si = T.nodes.new("ShaderNodeMath")
si.operation = "SINE"
bp = T.nodes.new("ShaderNodeBump")
bp.inputs["Strength"].default_value = 0.7
bp.inputs["Distance"].default_value = 0.08
for x, y in (
    (g.outputs["Position"], s.inputs[0]),
    (s.outputs[0], a.inputs[0]),
    (s.outputs[1], a.inputs[1]),
    (a.outputs[0], k.inputs[0]),
    (k.outputs[0], si.inputs[0]),
    (si.outputs[0], bp.inputs["Height"]),
    (bp.outputs[0], T.nodes["Principled BSDF"].inputs["Normal"]),
):
    T.links.new(x, y)


# ---------------------------------------------------------------- mesh batching
class Batch:
    def __init__(s, name, c):
        s.n, s.c, s.v, s.f, s.m, s.ms = name, c, [], [], [], []

    def _m(s, m):
        if m not in s.ms:
            s.ms.append(m)
        return s.ms.index(m)

    def box(s, x0, y0, z0, x1, y1, z1, m, rot=0, piv=None):
        P = [
            (x, y, z)
            for z in (z0, z1)
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        ]
        if rot:
            c, d = math.cos(rot), math.sin(rot)
            px, py = piv or ((x0 + x1) / 2, (y0 + y1) / 2)
            P = [
                (px + (x - px) * c - (y - py) * d, py + (x - px) * d + (y - py) * c, z)
                for x, y, z in P
            ]
        s.hexa(P, m)
        return s

    def hexa(s, P, m):
        b = len(s.v)
        s.v += P
        i = s._m(M[m] if isinstance(m, str) else m)
        for f in (
            (3, 2, 1, 0),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ):
            s.f.append([b + q for q in f])
            s.m.append(i)

    def bar(s, p, q, w, m):
        p, q = Vector(p), Vector(q)
        d = (q - p).normalized()
        u = (
            d.cross(
                Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
            ).normalized()
            * w
            / 2
        )
        v = d.cross(u).normalized() * w / 2
        s.hexa(
            [
                tuple(e + a * u + b * v)
                for e in (p, q)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ],
            m,
        )

    def cyl(s, x, y, z0, z1, r, m, n=14, ax=None):
        b = len(s.v)
        i = s._m(M[m] if isinstance(m, str) else m)
        A = [
            (math.cos(2 * math.pi * t / n) * r, math.sin(2 * math.pi * t / n) * r)
            for t in range(n)
        ]
        for z in (z0, z1):
            s.v += (
                [(x + p, y + q, z) for p, q in A]
                if ax is None
                else [
                    tuple(
                        Vector((x, y, 0))
                        + Vector((0, 0, ax[3]))
                        + Vector(ax[:3]) * z
                        + Vector(ax[:3]).cross(Vector((0, 0, 1))) * p
                        + Vector((0, 0, q))
                    )
                    for p, q in A
                ]
            )
        for t in range(n):
            s.f.append([b + t, b + (t + 1) % n, b + n + (t + 1) % n, b + n + t])
            s.m.append(i)
        s.f += [[b + t for t in range(n)][::-1], [b + n + t for t in range(n)]]
        s.m += [i, i]

    def done(s, bevel=0):
        me = bpy.data.meshes.new(s.n)
        me.from_pydata(s.v, [], s.f)
        for m in s.ms:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", s.m)
        me.update()
        o = bpy.data.objects.new(s.n, me)
        col(s.c).objects.link(o)
        if bevel:
            b = o.modifiers.new("Bevel", "BEVEL")
            b.width = bevel
            b.segments = 1
        return o


def proto(name, fn):
    b = Batch(name, "_tmp")
    fn(b)
    o = b.done()
    me = o.data
    bpy.data.objects.remove(o)
    return me


def inst(me, name, c, loc, scale=(1, 1, 1), rz=0):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    o.scale = scale
    o.rotation_euler = (0, 0, rz)
    col(c).objects.link(o)
    return o


def carton(m, lab):
    def f(b):
        b.box(-0.49, -0.49, 0, 0.49, 0.49, 0.985, m)
        b.box(-0.495, -0.05, 0.2, 0.495, 0.05, 0.99, "tape")
        if lab:
            b.box(0.12, -0.496, 0.5, 0.38, -0.4, 0.8, "label")
            b.box(-0.38, 0.4, 0.5, -0.12, 0.496, 0.8, "label")
            b.box(-0.36, -0.494, 0.18, -0.08, -0.4, 0.26, "blk")

    return f


CB = [proto(f"carton_{i}_{l}", carton(CART[i], l)) for i in range(4) for l in (0, 1)]


def crate(b):
    b.box(-0.49, -0.48, 0, 0.49, 0.48, 1, "crate")
    for z in (0.03, 0.93):
        b.box(-0.5, -0.5, z, 0.5, 0.5, z + 0.05, "wood")
    for x in (-0.25, 0, 0.25):
        b.box(x - 0.008, -0.486, 0.08, x + 0.008, 0.486, 0.93, "blk")


CRATE = proto("crate", crate)


def pal(b, z=0.0):
    for y in (-0.45, 0, 0.45):
        b.box(-0.5, y - 0.05, z + 0.02, 0.5, y + 0.05, z + 0.11, "wood")
    for i in range(7):
        x = -0.5 + i * 1 / 7 + 0.012
        b.box(x, -0.5, z + 0.11, x + 0.119, 0.5, z + 0.14, "wood")
    for x in (-0.47, 0, 0.47):
        b.box(x - 0.06, -0.5, z, x + 0.06 if x < 0.47 else 0.5, 0.5, z + 0.02, "wood")


PAL = proto("pallet", pal)
# ---------------------------------------------------------------- building shell
X0, X1, Y0, Y1 = -51.25, 55.9, -57.9, 49.64
ZW, ZC = 8.0, 9.6
b = Batch("Floor_slab", "Floor")
b.box(X0 - 0.4, Y0 - 0.4, -0.3, X1 + 0.4, Y1 + 0.4, 0, "floor")
b.done()
b = Batch("Slab_joints", "Floor")
for i in range(1, 20):
    x = X0 + i * 5.4
    x < X1 and b.box(x - 0.012, Y0, 0, x + 0.012, Y1, 0.002, "blk")
    y = Y0 + i * 5.4
    y < Y1 and b.box(X0, y - 0.012, 0, X1, y + 0.012, 0.002, "blk")
b.done()
cx = [-51.2, -41.5, -30.3, -19.3, -8.7, 2.1, 12.9, 23.8, 34.4, 45.4, 55.8]
cy = [-57.8, -47.4, -36.6, -25.9, -14.9, -4.4, 6.6, 17.3, 28.3, 38.9, 49.5]
DOCK = {1: 33.3, 2: 28.9, 3: 21.6, 4: 16.4, 5: -30.8, 6: -35.7, 7: -42.6, 8: -47.4}


def wallrun(side):
    lowr = Batch(f"Wall_{side}_dado", "Walls_low")
    up = Batch(f"Wall_{side}_cladding", f"Wall_{side}_upper")
    hor = side in "NS"
    n = {"N": 1, "S": -1, "E": 1, "W": -1}[side]
    f = {"N": Y1, "S": Y0, "E": X1, "W": X0}[side]
    a0, a1 = (X0, X1) if hor else (Y0, Y1)

    def bx(B, u0, u1, d0, d1, z0, z1, m):
        p = sorted((f + n * d0, f + n * d1))
        B.box(
            *((u0, p[0], z0, u1, p[1], z1) if hor else (p[0], u0, z0, p[1], u1, z1)), m
        )

    seg = [(a0, a1)]
    if side == "E":
        e = sorted((y - 1.6, y + 1.6) for y in DOCK.values())
        seg = []
        c = a0
        for p, q in e:
            seg.append((c, p))
            c = q
        seg.append((c, a1))
    for p, q in seg:
        bx(lowr, p, q, 0, 0.3, 0, 1.15, "dado")
        bx(lowr, p, q, -0.02, 0.3, 1.15, 1.42, "stripe")
        bx(up, p, q, 0.05, 0.3, 1.42, 6.3 if side == "E" else 6.75, "wall")
    if side == "E":
        bx(up, a0, a1, 0.05, 0.3, 6.3, 6.75, "wall")
    bx(up, a0, a1, 0.1, 0.25, 6.75, ZC, "clere")
    for z in (3.3, 5.2, 6.75, ZC):
        for p, q in seg if z < 6 else [(a0, a1)]:
            bx(up, p, q, -0.12, 0.05, z - 0.1, z + 0.1, "steel")
    for i, u in enumerate(cx if hor else cy):
        if side == "E" and any(abs(u - y) < 1.7 for y in DOCK.values()):
            u += 0
        bx(up, u - 0.2, u + 0.2, -0.42, 0.05, 1.42, ZC, "steel")
        bx(lowr, u - 0.2, u + 0.2, -0.42, 0, 0, 1.42, "steel")
        if i < 10:
            v = (cx if hor else cy)[i + 1]
            for k in (0.25, 0.5, 0.75):
                w = u + (v - u) * k
                (
                    side != "E" or not any(abs(w - y) < 1.7 for y in DOCK.values())
                ) and bx(up, w - 0.06, w + 0.06, -0.06, 0.05, 1.42, ZC, "steel")
            if side != "E" and i in (1, 4, 7):
                for s_, t_ in ((1.6, 6.6), (6.6, 1.6)):
                    P = (
                        [(u, f - n * 0.2, s_), (v, f - n * 0.2, t_)]
                        if hor
                        else [(f - n * 0.2, u, s_), (f - n * 0.2, v, t_)]
                    )
                    up.bar(P[0], P[1], 0.09, "steel")
    lowr.done()
    up.done()


for s_ in "NSEW":
    wallrun(s_)


def text(t, loc, size, m, c, rot=(0, 0, 0)):
    d = bpy.data.curves.new("txt_" + t, "FONT")
    d.body = t
    d.size = size
    d.align_x = d.align_y = "CENTER"
    d.extrude = 0.004
    d.materials.append(M[m])
    o = bpy.data.objects.new("txt_" + t, d)
    o.location = loc
    o.rotation_euler = rot
    col(c).objects.link(o)


face = (
    math.pi / 2,
    0,
    -math.pi / 2,
)  # reads correctly from inside, looking +X at the east wall
for n, y in DOCK.items():
    b = Batch(f"Dock_D{n:02d}", "Docks")
    b.box(X1, y - 1.6, 2.65, X1 + 0.12, y + 1.6, 6.2, "white")
    for z in (3.2, 3.8, 4.4, 5, 5.6):
        b.box(X1 - 0.015, y - 1.6, z, X1, y + 1.6, z + 0.03, "steel")
    b.box(X1 - 0.03, y - 0.95, 4.72, X1, y - 0.35, 4.95, "blk")
    b.box(X1 - 0.03, y + 0.35, 4.72, X1, y + 0.95, 4.95, "blk")
    b.box(X1 - 0.25, y - 1.75, 6.2, X1, y + 1.75, 6.5, "steel")
    b.box(X1 - 0.1, y - 0.8, 3.35, X1 - 0.02, y + 0.8, 3.95, "sign")
    b.box(X1 - 0.3, y - 0.8, 6.7, X1 - 0.2, y + 0.8, 7.15, "sign")
    for q in (-1.7, 1.7):
        b.box(X1 - 0.08, y + q - 0.1, 0, X1 + 0.3, y + q + 0.1, 6.2, "steel")
        for j in range(6):
            b.box(
                X1 - 0.5,
                y + q - 0.1,
                j * 0.2,
                X1 - 0.3,
                y + q + 0.1,
                j * 0.2 + 0.2,
                "yel" if j % 2 else "blk",
            )
    b.box(X1 + 0.3, y - 1.5, -0.02, X1 + 6, y + 1.5, 0.03, "dark")
    b.box(X1 + 5.9, y - 1.5, 0, X1 + 6, y + 1.5, 2.8, "dark")
    b.box(X1 + 0.3, y - 1.6, 0, X1 + 6, y - 1.5, 2.8, "steel")
    b.box(X1 + 0.3, y + 1.5, 0, X1 + 6, y + 1.6, 2.8, "steel")
    b.box(X1 + 0.3, y - 1.6, 2.8, X1 + 6, y + 1.6, 2.9, "white")
    b.done()
    text(f"D{n:02d}", (X1 - 0.12, y, 3.65), 0.5, "lwht", "Docks", face)
    text(f"D {n:02d}", (X1 - 0.32, y, 6.92), 0.36, "lwht", "Docks", face)
    if n not in (4, 6):
        for q in (-0.75, 0.75):
            for z in (0, 0.8):
                inst(
                    random.choice(CB),
                    "trailer_carton",
                    "Docks",
                    (X1 + 1.8 + random.random(), y + q, z + 0.05),
                    (1.2, 1.3, 0.78),
                )
b = Batch("Interior_columns", "Columns")
COLS = [
    (-19.6, -50),
    (2.2, -50),
    (45.4, -50),
    (-19.4, -9.4),
    (2.2, -6.7),
    (45.4, -28.3),
    (45.4, 12),
    (45.4, 33.7),
]
for x, y in COLS:
    b.box(x - 0.42, y - 0.42, 0, x + 0.42, y + 0.42, ZC, "steel")
    b.box(x + 0.3, y - 0.46, 1.1, x + 0.4, y - 0.42, ZC, "red")
    for j in range(6):
        b.box(
            x - 0.5,
            y - 0.5,
            j * 0.2,
            x + 0.5,
            y + 0.5,
            j * 0.2 + 0.2,
            "yel" if j % 2 else "blk",
        )
b.done()
b = Batch("Roof_trusses", "Roof")
for y in cy:
    b.box(X0, y - 0.15, ZC + 0.7, X1, y + 0.15, ZC + 0.9, "steel")
    b.box(X0, y - 0.12, ZC, X1, y + 0.12, ZC + 0.15, "steel")
    [
        b.bar(
            (X0 + i * 2.7, y, ZC + (0.1 if i % 2 else 0.8)),
            (X0 + (i + 1) * 2.7, y, ZC + (0.8 if i % 2 else 0.1)),
            0.1,
            "steel",
        )
        for i in range(39)
    ]
b.done()
# ---------------------------------------------------------------- floor markings (Z=0, measured directly)
b = Batch("Floor_markings", "Floor_markings")
z = 0.006


def L(x0, y0, x1, y1, m="line", w=0.09):
    b.box(
        min(x0, x1) - w / 2,
        min(y0, y1) - w / 2,
        0,
        max(x0, x1) + w / 2,
        max(y0, y1) + w / 2,
        z,
        m,
    )


def Rc(x0, y0, x1, y1, m="line", w=0.09):
    L(x0, y0, x1, y0, m, w)
    L(x0, y1, x1, y1, m, w)
    L(x0, y0, x0, y1, m, w)
    L(x1, y0, x1, y1, m, w)


for r in [
    (-31.1, -13.7, -9, -7.3),
    (-9.95, -40.7, 11.7, -38),
    (-16.9, -45.9, 9.8, -43.6),
    (17.7, -34.4, 41.4, -30.3),
    (17.7, -43.6, 41.4, -39.6),
    (17.7, -53.2, 41.4, -49.2),
    (15.3, 16.4, 19.3, 40),
    (23.5, 16.4, 27.5, 40),
    (31.6, 16.4, 35.6, 40),
    (25.4, 44.1, 44.6, 47.5),
    (14.3, 2, 22.8, 8.2),
    (28.3, 2, 34.1, 8.2),
    (-8.1, -2.4, 2.2, 3.6),
]:
    Rc(*r)
for x, y in COLS:
    Rc(x - 1.03, y - 1.03, x + 1.03, y + 1.03)
for y in [-17.6 - 2.72 * i for i in range(10)]:
    Rc(-46.9, y - 0.5, -40.25, y + 0.5, w=0.07)
    Rc(-37.65, y - 0.5, -30.9, y + 0.5, w=0.07)
for x0, x1, y in (
    (-51.2, -31.6, -7.3),
    (-35.4, -20.7, -53.9),
    (33.3, 46.3, 10.65),
    (-8.3, 50, 3.65),
    (-32.8, -22, 45.1),
):
    L(x0, y - 0.07, x1, y - 0.07, w=0.06)
    L(x0, y + 0.07, x1, y + 0.07, w=0.06)
for y in (17.8, 14.95, -34.2, -37.05):
    L(49.7, y, 55.4, y)
for r, t, m in (
    ((-3, 31.8, -1.2, 33.45), "P07", "lblue"),
    ((-34.4, 22.85, -32.5, 24.5), "P04", "lblue"),
    ((-28.3, 11.1, -26.5, 12.7), "P05", "lblue"),
    ((42.2, 32.5, 43.8, 34.4), "OUT 04", "lblue"),
    ((26.2, -36, 28.1, -34.4), "OUT 06", "lblue"),
    ((48.4, -48, 50.2, -46.4), "IN 08", "lblue"),
    ((10.7, 41.8, 12.3, 43.6), "R03", "lgrn"),
    ((10.4, -47.4, 12.2, -45.8), "", "lgrn"),
    ((6.7, 30, 8.6, 31.7), "PICK", "lgrn"),
):
    Rc(*r, m=m, w=0.08)
    t and text(
        t,
        (r[0] - 0.35, (r[1] + r[3]) / 2, 0.008),
        0.5,
        m,
        "Floor_markings",
        (0, 0, math.pi / 2),
    )
text("D04", (50.8, 16.4, 0.008), 0.8, "line", "Floor_markings", (0, 0, -math.pi / 2))
text("D06", (50.8, -35.6, 0.008), 0.8, "line", "Floor_markings", (0, 0, -math.pi / 2))


def arrow(x, y, a):
    c, s_ = math.cos(a), math.sin(a)
    f = lambda p, q, h: (x + p * c - q * s_, y + p * s_ + q * c, h)
    b.hexa(
        [
            f(p, q, h)
            for h in (0, z)
            for p, q in ((-0.55, -0.14), (0.05, -0.14), (0.05, 0.14), (-0.55, 0.14))
        ],
        "lwht",
    )
    b.hexa(
        [
            f(p, q, h)
            for h in (0, z)
            for p, q in ((0.05, -0.32), (0.55, 0), (0.55, 0.001), (0.05, 0.32))
        ],
        "lwht",
    )


H_ = math.pi / 2
for a in (
    (20.7, 36, H_),
    (45.5, 47.6, H_),
    (37, -36.3, 2 * H_),
    (37, -37.3, 0),
    (33, -45.5, 2 * H_),
    (33, -46.6, 0),
    (4.2, -54.4, 0),
    (-9.5, -55.1, 0),
    (-12.1, 37, -H_),
    (-11.5, 16.2, -H_),
):
    arrow(*a)
b.done()
# ---------------------------------------------------------------- pallet racks: 6 rows, 7 + 4 bays, pitch 4.35
RY = [42.65, 35.58, 28.45, 21.3, 14.2, 7.05]
BZ = [0.36, 1.65, 2.6, 3.65, 5.55]
TOP = 6.35
D = 1.075
UX = [[-44.7 + 4.35 * i for i in range(8)], [-7.72 + 4.35 * i for i in range(5)]]
# occupancy read from the rectified faces: (row, bay, level) ; default cartons
EMPTY = {
    (0, 0, 0),
    (0, 0, 1),
    (0, 0, 3),
    (0, 0, 4),
    (0, 3, 1),
    (0, 3, 4),
    (0, 7, 0),
    (0, 8, 0),
    (0, 7, 1),
    (1, 10, 4),
    (2, 10, 4),
    (3, 0, 3),
    (3, 0, 4),
    (3, 2, 2),
    (3, 3, 0),
    (3, 3, 4),
    (3, 5, 3),
    (4, 3, 1),
    (4, 4, 3),
    (4, 5, 3),
    (4, 5, 0),
    (4, 6, 0),
    (4, 7, 3),
    (5, 0, 3),
    (5, 0, 4),
    (5, 0, 1),
    (5, 5, 1),
}
WOOD = (
    {(1, i, 3) for i in range(2, 10)}
    | {(2, i, 3) for i in (0, 2, 3, 5, 6)}
    | {
        (3, 2, 3),
        (3, 9, 3),
        (3, 10, 3),
        (4, 9, 3),
        (4, 10, 3),
        (5, 1, 3),
        (5, 5, 3),
        (5, 8, 3),
    }
)
PALL = {
    (0, 2, 4),
    (0, 7, 4),
    (0, 7, 2),
    (3, 1, 4),
    (3, 3, 2),
    (4, 0, 4),
    (4, 4, 4),
    (4, 5, 2),
    (4, 7, 4),
    (4, 8, 4),
    (4, 10, 4),
    (5, 1, 4),
    (5, 7, 4),
    (5, 3, 2),
    (0, 2, 2),
    (3, 7, 2),
}
MISSING = {(5, 9)}


def stack(x, y, z0, w, d, h, c, rz=0, n=None):
    n = n or max(1, round(h / 0.15))
    for i in range(n):
        inst(
            PAL,
            "pallet",
            c,
            (
                x + random.uniform(-0.02, 0.02),
                y + random.uniform(-0.02, 0.02),
                z0 + i * h / n,
            ),
            (w, d, h / n / 0.14),
            rz + random.uniform(-0.012, 0.012),
        )


for r, yc in enumerate(RY):
    for sec, U in enumerate(UX):
        off = 7 * sec
        b = Batch(f"Rack_R{r + 1}_{'WE'[sec]}", "Racks")
        for i, x in enumerate(U):
            for y in (yc - D, yc + D - 0.1):
                b.box(x - 0.06, y, 0, x + 0.06, y + 0.1, TOP, "upr")
                b.box(x - 0.12, y - 0.04, 0, x + 0.12, y + 0.14, 0.03, "steel")
            zz = [0.3 + 0.85 * k for k in range(8)]
            for k in range(7):
                b.bar(
                    (x, yc + (-D + 0.1 if k % 2 else D - 0.1), zz[k]),
                    (x, yc + (D - 0.1 if k % 2 else -D + 0.1), zz[k + 1]),
                    0.05,
                    "upr",
                )
        ends = [U[0] - 0.25, U[-1] + 0.25] + (
            [U[2] + 0.25, U[3] - 0.25] if (r, sec) == (5, 1) else []
        )
        for x in ends:
            b.box(x - 0.1, yc - 1.15, 0, x + 0.1, yc + 1.15, 0.4, "yel")
        for i in range(len(U) - 1):
            if (r, off + i) in MISSING:
                continue
            xa, xb = U[i] + 0.06, U[i + 1] - 0.06
            for l, z in enumerate(BZ):
                for y in (yc - D, yc + D - 0.07):
                    b.box(xa, y, z - 0.16, xb, y + 0.07, z, "beam")
                b.box(xa, yc - D + 0.07, z - 0.05, xb, yc + D - 0.07, z - 0.015, "deck")
                key = (r, off + i, l)
                gap = (BZ[l + 1] - z - 0.25) if l < 4 else 1.05
                if key in EMPTY:
                    continue
                if key in WOOD:
                    for q in range(4):
                        inst(
                            CRATE,
                            "crate",
                            "Rack_goods",
                            (xa + 0.55 + q * 1.04, yc, z),
                            (1.0, 1.9, gap * random.uniform(0.93, 1)),
                        )
                elif key in PALL:
                    for q in range(3):
                        stack(
                            xa + 0.72 + q * 1.38,
                            yc,
                            z,
                            1.25,
                            1.8,
                            gap * random.uniform(0.6, 0.85),
                            "Rack_goods",
                        )
                else:
                    for side in (-1, 1):
                        x = xa + 0.05
                        while x < xb - 0.3:
                            w = min(random.uniform(0.44, 0.72), xb - x - 0.02)
                            tiers = 2 if l == 3 else 1
                            zt = z
                            for t in range(tiers):
                                if t and random.random() < 0.22:
                                    break
                                h = gap * random.uniform(0.74, 0.96) / tiers
                                o = inst(
                                    random.choice(CB),
                                    "carton",
                                    "Rack_goods",
                                    (
                                        x + w / 2,
                                        yc + side * random.uniform(0.47, 0.52),
                                        zt,
                                    ),
                                    (w, 0.95, h),
                                    random.uniform(-0.015, 0.015)
                                    + (0 if side < 0 else math.pi),
                                )
                                zt += h
                            x += w + 0.015
        b.done()
# ---------------------------------------------------------------- tote shelving: 9 rows x 2 blocks
for r in range(9):
    y = -17.6 - 2.72 * r
    for blk, (x0, x1, nb) in enumerate(((-46.9, -40.3, 5), (-37.6, -30.95, 5))):
        b = Batch(f"ToteShelf_{r + 1}_{'WE'[blk]}", "Tote_shelving")
        t = Batch(f"Totes_{r + 1}_{'WE'[blk]}", "Tote_shelving")
        w = (x1 - x0) / nb
        for i in range(nb + 1):
            for q in (-0.46, 0.4):
                b.box(
                    x0 + i * w - 0.035,
                    y + q,
                    0,
                    x0 + i * w + 0.035,
                    y + q + 0.06,
                    3.6,
                    "shelf",
                )
            b.bar(
                (x0 + i * w, y - 0.43, 0.3), (x0 + i * w, y + 0.43, 1.7), 0.03, "shelf"
            )
            b.bar(
                (x0 + i * w, y + 0.43, 1.8), (x0 + i * w, y - 0.43, 3.3), 0.03, "shelf"
            )
        for l in range(6):
            z = 0.15 + l * 0.68
            b.box(
                x0, y - 0.46, z - 0.05, x1, y + 0.46, z, "deck" if l == 5 else "shelf"
            )
            if l < 5:
                for i in range(nb):
                    for s_ in (-1, 1):
                        for j in range(3):
                            if random.random() < 0.1:
                                continue
                            m = random.choice(TOTE[:2] + TOTE)
                            xx = x0 + i * w + 0.06 + j * (w - 0.1) / 3
                            hh = random.uniform(0.24, 0.42)
                            yy = sorted((y + s_ * 0.03, y + s_ * 0.44))
                            t.box(
                                xx,
                                yy[0],
                                z,
                                xx + (w - 0.1) / 3 - 0.04,
                                yy[1],
                                z + hh,
                                m,
                            )
        b.done()
        t.done()


# ---------------------------------------------------------------- conveyors (bed z .85), paths = centre lines
def conveyor(name, path, w=1.15, z=0.85, boxes=()):
    b = Batch(name, "Conveyors")
    P = [Vector((*p, 0)) for p in path]
    n = len(P)
    N = []
    for i in range(n):
        t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]).normalized()
        N.append(Vector((-t.y, t.x, 0)))
    for i in range(n - 1):
        p, q, u, v = P[i], P[i + 1], N[i], N[i + 1]

        def strip(a0, a1, z0, z1, m):
            b.hexa(
                [
                    tuple(e + Vector((0, 0, h)))
                    for h in (z0, z1)
                    for e in (p + u * a0, q + v * a0, q + v * a1, p + u * a1)
                ],
                m,
            )

        strip(-w / 2 + 0.06, w / 2 - 0.06, z - 0.14, z - 0.06, "belt")
        strip(-w / 2, -w / 2 + 0.06, z - 0.2, z + 0.04, "blue")
        strip(w / 2 - 0.06, w / 2, z - 0.2, z + 0.04, "blue")
        ln = (q - p).length
        k = max(1, round(ln / 0.16))
        for j in range(k):
            f = (j + 0.5) / k
            c = p.lerp(q, f)
            m_ = u.lerp(v, f).normalized()
            b.bar(
                tuple(c - m_ * (w / 2 - 0.06) + Vector((0, 0, z - 0.035))),
                tuple(c + m_ * (w / 2 - 0.06) + Vector((0, 0, z - 0.035))),
                0.075,
                "roll",
            )
    acc = 0
    nxt = 0.4
    for i in range(n - 1):
        ln = (P[i + 1] - P[i]).length
        while nxt < acc + ln:
            f = (nxt - acc) / ln
            c = P[i].lerp(P[i + 1], f)
            m_ = N[i].lerp(N[i + 1], f)
            for s_ in (-1, 1):
                e = c + m_ * s_ * (w / 2 - 0.03)
                b.box(
                    e.x - 0.04, e.y - 0.04, 0, e.x + 0.04, e.y + 0.04, z - 0.15, "blue"
                )
                b.box(e.x - 0.1, e.y - 0.1, 0, e.x + 0.1, e.y + 0.1, 0.02, "blue")
            b.bar(
                tuple(c - m_ * (w / 2) + Vector((0, 0, 0.3))),
                tuple(c + m_ * (w / 2) + Vector((0, 0, 0.3))),
                0.05,
                "blue",
            )
            nxt += 2.4
        acc += ln
    b.done()
    for x, y in boxes:
        inst(
            random.choice(CB),
            "parcel",
            "Conveyors",
            (x, y, z),
            (0.62, 0.5, 0.45),
            random.uniform(-0.25, 0.25),
        )


arc = lambda cx_, cy_, r, a0, a1, n=9: [
    (
        cx_ + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
        cy_ + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)),
    )
    for i in range(n + 1)
]
conveyor(
    "Conveyor_A_loop",
    [(-25, -48.5)] + arc(-23, -23.3, 2, 180, 90) + [(-3.9, -21.3)],
    boxes=[(-25, y) for y in (-24, -25.5, -28, -30.5, -33.3, -35.8, -38, -40.5, -43)]
    + [(x, -21.3) for x in (-16.5, -14, -11.5, -9.5, -7, -5)],
)
conveyor(
    "Conveyor_B",
    [(-18.95, -21.9)] + arc(-16.95, -42.9, 2, 180, 270) + [(7.2, -44.9)],
    boxes=[(-18.95, y) for y in (-28.4, -30.4, -32.5, -35.3, -38.5, -40.5, -42)]
    + [(x, -44.9) for x in (-9.4, -7, -4.9, -2.7, 0.3, 2, 4.8)],
)
conveyor(
    "Conveyor_C_spur",
    [(-12.6, -21.9), (-12.6, -30.4)],
    boxes=[(-12.5, -24.6), (-12.5, -26.9), (-12.5, -29.3)],
)
conveyor(
    "Conveyor_D_spur",
    [(-6.1, -21.9), (-6.1, -30.4)],
    boxes=[(-6.2, -24.5), (-6.1, -26.9), (-6.2, -29.2)],
)
conveyor(
    "Conveyor_E",
    [(-9.1, -39.4), (7, -39.4)],
    boxes=[(-3.4, -39.3), (-1.3, -39.4), (1.1, -39.3), (3, -39.4), (5.4, -39.3)],
)
b = Batch("Conveyor_guards", "Conveyors")


def guard(x0, y0, x1, y1, h=1.1):
    for q in (0.35, 0.7, h):
        b.bar((x0, y0, q), (x1, y1, q), 0.07 if q < h else 0.1, "yel")
    n = max(1, round(math.hypot(x1 - x0, y1 - y0) / 2.2))
    for i in range(n + 1):
        x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
        b.box(x - 0.05, y - 0.05, 0, x + 0.05, y + 0.05, h, "yel")
        b.box(x - 0.13, y - 0.13, 0, x + 0.13, y + 0.13, 0.02, "yel")


guard(-24.1, -37, -24.1, -48.4)
guard(-22.4, -20.4, -4, -20.4)
guard(-16.6, -44.05, 7.2, -44.05)
b.done()
# ---------------------------------------------------------------- expanding / mesh fences
b = Batch("Lattice_fences", "Safety")


def fence(x0, y0, x1, y1, h=1.15):
    ln = math.hypot(x1 - x0, y1 - y0)
    n = round(ln / 0.38)
    P = lambda f, z: (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z)
    for i in range(n):
        b.bar(P(i / n, 0.15), P(min(1, (i + 2) / n), h), 0.035, "yel")
        b.bar(P(i / n, h), P(min(1, (i + 2) / n), 0.15), 0.035, "yel")
    for i in range(round(ln / 2.9) + 1):
        f = i / round(ln / 2.9)
        x, y, _ = P(f, 0)
        b.box(x - 0.05, y - 0.05, 0, x + 0.05, y + 0.05, h + 0.05, "yel")
        dx, dy = (y1 - y0) / ln * 0.45, -(x1 - x0) / ln * 0.45
        b.bar((x - dx, y - dy, 0.04), (x + dx, y + dy, 0.04), 0.08, "yel")


fence(15.3, -11.2, 15.3, -28.5)
fence(3, -5.8, 12.9, -5.8)
fence(2.9, 3.9, 2.9, -2.6)
for i in range(6):
    x = 32 + i * 2.35
    b.box(x - 0.03, -26.5, 0, x + 0.03, -26.44, 2.0, "steel")
b.box(32, -26.49, 0.1, 43.8, -26.47, 0.15, "steel")
b.box(32, -26.49, 1.95, 43.8, -26.47, 2, "steel")
[
    b.box(32 + i * 0.3, -26.485, 0.1, 32.02 + i * 0.3, -26.475, 2, "steel")
    for i in range(40)
]
b.done()
# ---------------------------------------------------------------- office mezzanine (two flush storeys, roof z~6.0, deck z~3.1)
b = Batch("Office_cabins", "Office_mezzanine")
ZR, ZD = 5.95, 3.1
VOL = [(21.25, -7.9, 50, 1.85), (30.85, -17.8, 44.3, -7.9)]
for x0, y0, x1, y1 in VOL:
    b.box(
        x0 + 0.06,
        y0 + 0.06,
        0,
        x1 - 0.06,
        y1 - 0.06 if y1 > 0 else y1 + 0.06,
        ZR - 0.02,
        "pane",
    )
    b.box(
        x0 - 0.15,
        y0 - 0.15,
        ZR,
        x1 + 0.15,
        y1 + (0.15 if y1 > 0 else -0.16),
        ZR + 0.22,
        "roof",
    )


def facade(p, q, n, doors=()):
    ax = abs(q[0] - p[0]) > abs(q[1] - p[1])
    ln = math.hypot(q[0] - p[0], q[1] - p[1])
    k = round(ln / 1.75)

    def bx(f0, f1, z0, z1, m, d=0.05):
        a = [p[i] + (q[i] - p[i]) * f0 for i in (0, 1)]
        c = [p[i] + (q[i] - p[i]) * f1 for i in (0, 1)]
        j = 1 if ax else 0
        lo = [min(a[i], c[i]) for i in (0, 1)]
        hi = [max(a[i], c[i]) for i in (0, 1)]
        lo[j] -= d
        hi[j] += d
        b.box(lo[0], lo[1], z0, hi[0], hi[1], z1, m)

    for i in range(k + 1):
        w = 0.05 / ln
        bx(max(0, i / k - w), min(1, i / k + w), 0, ZR, "frame")
    for z0, z1 in ((0, 0.3), (1.55, 1.6), (2.75, 3.1), (4.55, 4.6), (5.65, ZR)):
        bx(0, 1, z0, z1, "frame")
    for f, lv in doors:
        w = 0.5 / ln
        z = ZD if lv else 0
        bx(f - w, f + w, z + 0.05, z + 2.2, "frame", 0.09)
        bx(f - w * 0.6, f + w * 0.6, z + 1.1, z + 1.9, "pane", 0.11)


facade((21.25, 1.85), (50, 1.85), 0, [(0.12, 1), (0.5, 1), (0.68, 0)])
facade((21.25, -7.9), (21.25, 1.85), 0, [(0.6, 1)])
facade((21.25, -7.9), (30.85, -7.9), 0, [(0.3, 1)])
facade((30.85, -17.8), (30.85, -7.9), 0, [(0.25, 1), (0.25, 0)])
facade((30.85, -17.8), (44.3, -17.8), 0, [(0.8, 1)])
facade((44.3, -17.8), (44.3, -7.9), 0, [(0.3, 1), (0.3, 0)])
facade((44.3, -7.9), (50, -7.9), 0, [(0.6, 0)])
facade((50, -7.9), (50, 1.85), 0)
b.done()
b = Batch("Mezzanine_deck_rails", "Office_mezzanine")


def slab(x0, y0, x1, y1):
    b.box(x0, y0, ZD - 0.06, x1, y1, ZD, "mdeck")
    b.box(x0, y0, ZD - 0.3, x1, y0 + 0.12, ZD - 0.06, "frame")
    b.box(x0, y1 - 0.12, ZD - 0.3, x1, y1, ZD - 0.06, "frame")
    b.box(x0, y0, ZD - 0.3, x0 + 0.12, y1, ZD - 0.06, "frame")
    b.box(x1 - 0.12, y0, ZD - 0.3, x1, y1, ZD - 0.06, "frame")


def hand(p, q, h=1.05):
    P, Q = Vector(p), Vector(q)
    n = max(1, round((Q - P).length / 1.6))
    for z in (0.5, h):
        b.bar(tuple(P + Vector((0, 0, z))), tuple(Q + Vector((0, 0, z))), 0.06, "rail")
    for i in range(n + 1):
        e = P.lerp(Q, i / n)
        b.bar(tuple(e), tuple(e + Vector((0, 0, h))), 0.055, "rail")


slab(13.9, -9.4, 21.2, 1.9)
slab(21.2, -11, 30.8, -7.95)
slab(29.4, -19.2, 30.8, -11)
slab(30.8, -19.2, 45.7, -17.85)
slab(44.35, -17.85, 45.7, -7.95)
slab(45.7, -9.4, 51.2, -7.95)
for p, q in (
    ((13.9, -9.4), (13.9, 1.9)),
    ((13.9, 1.9), (21.2, 1.9)),
    ((13.9, -9.4), (21.2, -9.4)),
    ((21.2, -9.4), (21.2, -11)),
    ((21.2, -11), (29.4, -11)),
    ((29.4, -11), (29.4, -18)),
    ((31.15, -19.2), (35.05, -19.2)),
    ((36.25, -19.2), (45.7, -19.2)),
    ((45.7, -19.2), (45.7, -9.4)),
    ((45.7, -9.4), (51.2, -9.4)),
    ((51.2, -9.4), (51.2, -7.95)),
):
    hand((*p, ZD), (*q, ZD))
for x, y in (
    (14.1, -9.2),
    (17.5, -9.2),
    (14.1, -3.8),
    (14.1, 1.7),
    (17.5, 1.7),
    (21.3, -10.8),
    (25, -10.8),
    (29.2, -10.8),
    (45.5, -19),
    (45.5, -9.2),
    (51, -9.2),
    (38, -19),
    (30.9, -19),
):
    b.box(x - 0.11, y - 0.11, 0, x + 0.11, y + 0.11, ZD - 0.3, "frame")
    b.box(x - 0.2, y - 0.2, 0, x + 0.2, y + 0.2, 0.03, "frame")


def stair(
    xc, w=1.1, yt=-19.2, yb=-22.2
):  # feet measured at Z=0 in F15+F22 (they agree), heads on the deck edge
    n = 13
    for i in range(n):
        f = (i + 0.5) / n
        y = yt + (yb - yt) * f
        z = ZD * (1 - (i + 1) / (n + 1))
        b.box(xc - w / 2, y - 0.14, z, xc + w / 2, y + 0.14, z + 0.04, "mdeck")
    for s_ in (-1, 1):
        x = xc + s_ * w / 2
        b.bar((x, yt, ZD - 0.1), (x, yb, 0.05), 0.14, "frame")
        hand((x, yt, ZD), (x, yb, 0), 1.0)


stair(30.55)
stair(35.65)
b.done()
b = Batch("AC_units", "Office_mezzanine")
for i in range(3):
    x = 22.4 + i * 1.35
    b.box(x, -11.9, 0.08, x + 1.25, -10.8, 1.15, "white")
    b.cyl(x + 0.62, -11.35, 1.15, 1.18, 0.42, "blk", 20)
    b.box(x + 0.1, -11.93, 0.25, x + 1.15, -11.9, 0.95, "blk")
b.done()
# ---------------------------------------------------------------- pallets on the floor: apparent top-centre (x,y) in mosaic, height -> true footprint via nearest camera
CC = [e["C"] for e in CAL]


def ground(x, y, h):
    c = min(CC, key=lambda c: math.hypot(c[0] - x, c[1] - y))
    k = (c[2] - h) / c[2]
    return c[0] + (x - c[0]) * k, c[1] + (y - c[1]) * k


FL = """p:27.3,46.3,1;28.8,46.3,1.1;30.3,46.2,1;31.7,46.2,.9;34.3,47.4,.9;36,47.4,.9;40.8,48,1.1;42.4,47.8,1;40.8,46.2,1.1;42.4,46.2,1.1;18.1,34.6,.4;27.2,37.2,1;25.1,35.5,1;27,35.5,1;27,19.7,.9;32,38.6,.9;34.3,17.4,.9;31.3,12.8,1;32.9,12.8,1;34.4,12.8,1;36.2,12.8,.9;37.8,12.8,.9;21.3,5.9,.6;21.3,4.3,.6;25.5,5,1;27.5,5,1;25.5,3.6,.9;27.7,3.5,1;27.4,-31.4,1;29.6,-32,1;33.3,-27.7,1;34.9,-27.7,1.1;36.7,-27.6,1.3;38.5,-27.8,1;40,-27.8,1;41.5,-27.7,1.2;43.1,-27.6,1.5;48.2,-27.9,1.1,10;11.4,-32.6,1,25;13.7,-33.5,1;12.4,-29.6,.4;20,-41.6,1.3;21.7,-41.8,1;38.9,-50.5,.9;51.3,-44.9,.8,-35;-32.6,-7.7,1;-32.7,-9.8,.8;-32.8,-11.7,.8;-31.3,-12.2,.6;5.5,-36.9,1;-7.2,-5.9,.8,-30;1.8,-.6,1
c:16.2,37.6,.5;15.8,20.1,1.1;18.3,20.2,1.1;16.2,18,1;17.7,18.6,.9;26.4,39.3,1.2;25.3,37.2,1.1;25.9,33.2,.7;25.9,30.6,.5;24.9,28.9,.9;26.9,29,.8;26.8,25.8,1;24.5,23.3,.7;25,21,1;26.9,21.5,.8;25.7,18,1.6;25.2,15.3,1.6;32.7,37.1,.8;32.6,33.6,1.6;34.2,32.3,.9;32.4,29.8,1.7;34.4,28.7,1.7;32.8,26.1,.9;33.6,24.6,1;32.3,21.7,1.5;32,19.7,1.5;34.6,20.1,1,25;32,18,1.5;47.9,21.1,1,-20;51.4,24.2,.8;47.4,15.6,.7,-25;10.6,36.7,.9;10.5,34.8,.8,15;10.5,29,1,-20;11.6,22,.4;10.5,20.6,.9;10.9,14.2,1;10.7,6.1,.9;23.2,-33.2,1.4;25.6,-33.6,1.1;29.2,-33.4,.6,-10;40,-32.2,.5,15;24.8,-40.3,1.6;26.4,-39.8,1.8;28.1,-38.7,2.3;30.2,-40.8,1.9;24.8,-42.4,1.2;26.4,-42,1.5;28.1,-41.8,2;30,-41.9,2;20.2,-52.2,1.5,20;25.4,-52,1.4,-20;32.4,-51,1,10;36.8,-50.8,.7;40.5,-51,.9,-10;-31.3,-9.5,.8;-44.5,-53,1.2;-30,-52.3,1.3,-30;-27.7,-52.5,1.3,25;-24,-51.3,.5,20;5.3,-35.3,1.6;6.7,-35.4,1.4;9.5,-38.4,1.9,-15;9.1,-44.3,1.5;10.5,-44.3,1.5;7.7,30.8,.8
s:16.9,22.2,1.1;33.4,38.6,1.1;20.1,-39.9,1.4"""


def load(x, y, h, rz, c="Floor_goods", w=1.3, d=1.15):
    inst(PAL, "pallet", c, (x, y, 0), (w, d, 1), rz)
    hh = h - 0.14
    if hh < 0.15:
        return
    n = max(1, round(hh / 0.5))
    C_, S_ = math.cos(rz), math.sin(rz)
    for t in range(n):
        gx, gy = random.choice(((2, 2), (3, 2), (2, 2)))
        for i in range(gx):
            for j in range(gy):
                if t == n - 1 and n > 1 and random.random() < 0.15:
                    continue
                u, v = (i + 0.5) / gx * w - w / 2, (j + 0.5) / gy * d - d / 2
                inst(
                    random.choice(CB),
                    "carton",
                    c,
                    (x + u * C_ - v * S_, y + u * S_ + v * C_, 0.14 + t * hh / n),
                    (w / gx - 0.01, d / gy - 0.01, hh / n),
                    rz + random.choice((0, math.pi)),
                )


for ln in FL.split("\n"):
    k, r = ln.split(":", 1)
    for it in r.split(";"):
        q = [float(v) for v in it.split(",")]
        x, y = ground(*q[:3])
        rz = math.radians(q[3] if len(q) > 3 else random.uniform(-3, 3))
        if k == "p":
            stack(x, y, 0, 1.4, 1.2, q[2], "Floor_goods", rz)
        elif k == "c":
            load(x, y, q[2], rz)
        else:
            b = Batch("White_crate", "Floor_goods")
            b.box(x - 0.75, y - 0.6, 0.14, x + 0.75, y + 0.6, q[2], "white")
            b.cyl(x, y, q[2], q[2] + 0.01, 0.17, "red")
            [
                b.box(
                    x - 0.75 + i * 0.25,
                    y - 0.61,
                    0.2,
                    x - 0.73 + i * 0.25,
                    y + 0.61,
                    q[2] - 0.05,
                    "steel",
                )
                for i in range(7)
            ]
            b.done()
            inst(PAL, "pallet", "Floor_goods", (x, y, 0), (1.5, 1.2, 1))


# ---------------------------------------------------------------- benches, supply shelving, lockers, ladders, bins, machines
def desk(x, y, vert=False, mon=True):
    b = Batch("Workbench", "Workstations")
    a = H_ if vert else 0
    P = (x, y)
    w, d = 1.45, 0.5
    bx = lambda x0, y0, z0, x1, y1, z1, m: (
        b.box(x + x0, y + y0, z0, x + x1, y + y1, z1, m, a, P)
        if a
        else b.box(x + x0, y + y0, z0, x + x1, y + y1, z1, m)
    )
    bx(-w, -d, 0.82, w, d, 0.9, "desk")
    [
        bx(
            sx * (w - 0.08) - 0.04,
            sy * (d - 0.08) - 0.04,
            0,
            sx * (w - 0.08) + 0.04,
            sy * (d - 0.08) + 0.04,
            0.82,
            "blk",
        )
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
    bx(-w, -d, 0.25, w, d, 0.29, "blk")
    if mon:
        bx(-0.3, 0.1, 1.05, 0.3, 0.15, 1.42, "blk")
        bx(-0.05, 0.1, 0.9, 0.05, 0.2, 1.05, "blk")
        bx(-0.25, -0.25, 0.9, 0.25, -0.08, 0.93, "blk")
    b.done()
    for q in (-1.1, 1.0):
        c, s_ = math.cos(a), math.sin(a)
        inst(
            random.choice(CB),
            "parcel",
            "Workstations",
            (x + q * c, y + q * s_, 0.9),
            (0.42, 0.42, 0.3),
            a,
        )


for q in (
    (-14.7, -22.4),
    (-10.4, -22.4),
    (4.3, -24.6),
    (-46, -45.1),
    (-3.4, -49.8),
    (3.3, -49.9),
    (52, 41.8),
    (49.8, 34),
    (47.8, 3.8),
    (6.4, -1.6),
):
    desk(*ground(*q, 0.9))
for q in (
    (-4.9, -26),
    (0.6, -28.4),
    (7.8, -28.2),
    (-47.4, -47.8),
    (-33.3, -49.9),
    (-16.4, -38.5),
):
    desk(*ground(*q, 0.9), True)
b = Batch("Stools", "Workstations")
for x, y in (
    (3.7, -27.2),
    (6, -29.9),
    (-8.3, -29.1),
    (-13.9, -30.8),
    (-11.3, -31.6),
    (-47, -50.6),
    (-33.8, -46.6),
):
    x, y = ground(x, y, 0.6)
    b.cyl(x, y, 0.5, 0.58, 0.24, "blk")
    b.cyl(x, y, 0.05, 0.5, 0.04, "steel", 8)
    b.cyl(x, y, 0, 0.05, 0.26, "blk")
b.done()


def shelf(name, x0, y0, x1, y1, h, fr, top=(), lv=4, fill=True):
    b = Batch(name, "Supply_racks")
    hor = x1 - x0 > y1 - y0
    for x in (x0, x1):
        for y in (y0, y1):
            b.box(x - 0.05, y - 0.05, 0, x + 0.05, y + 0.05, h + 0.3, "upr")
    for l in range(lv):
        z = 0.15 + l * (h - 0.15) / (lv - 1)
        b.box(x0, y0, z - 0.1, x1, y1, z, fr)
        if fill and l < lv - 1:
            u = x0 + 0.1 if hor else y0 + 0.1
            e = x1 if hor else y1
            while u < e - 0.6:
                w = random.uniform(0.45, 0.8)
                if random.random() < 0.75:
                    hh = (h / lv) * random.uniform(0.45, 0.8)
                    inst(
                        random.choice(CB),
                        "carton",
                        "Supply_racks",
                        (u + w / 2, (y0 + y1) / 2, z)
                        if hor
                        else ((x0 + x1) / 2, u + w / 2, z),
                        (w, abs(y1 - y0) * 0.8, hh)
                        if hor
                        else (abs(x1 - x0) * 0.8, w, hh),
                    )
                u += w + 0.06
    for k, x, y in top:
        if k == "d":
            b.cyl(x, y, h, h + 0.55, 0.24, "drum", 18)
            b.cyl(x, y, h + 0.2, h + 0.4, 0.245, "white", 18)
        else:
            inst(random.choice(CB), "carton", "Supply_racks", (x, y, h), (1.2, 1, 0.7))
    b.done()


shelf(
    "Shelf_grey_mid",
    -5.9,
    0.1,
    1.1,
    1.2,
    1.9,
    "mdeck",
    [("d", x, 0.6) for x in (-5.4, -4.8, -2.6, -2, -1.2, -0.6, 0.3, 0.8)]
    + [("c", -3.7, 0.65)],
)
shelf(
    "Shelf_orange_S1",
    -14.4,
    -49.8,
    -10.9,
    -48.7,
    2,
    "org",
    [("d", -13.9, -49.2), ("d", -13.3, -49.2), ("c", -11.7, -49.2)],
)
shelf(
    "Shelf_orange_S2",
    -7.6,
    -50.6,
    -4.2,
    -49.5,
    2,
    "org",
    [("c", -6.9, -50), ("d", -5.8, -50), ("d", -5.2, -50)],
)
shelf(
    "Shelf_red_NE",
    46.6,
    47.9,
    50.8,
    49.1,
    3,
    "org",
    [("d", 47.3, 48.5), ("c", 49, 48.5)],
    5,
)
shelf(
    "Shelf_orange_E",
    47.9,
    37.9,
    52.6,
    39.1,
    2.1,
    "org",
    [("d", 48.6 + 0.6 * i, 38.5) for i in range(5)] + [("c", 52, 38.5)],
)
shelf("Shelf_black_W", 10.4, -1.1, 13.7, -0.1, 2.2, "deck", [("c", 12, -0.6)])
shelf(
    "Shelf_E_wall",
    50.8,
    -14.4,
    54.8,
    -13.3,
    2.2,
    "mdeck",
    [("c", 52.6, -13.8), ("d", 54, -13.8)],
)
shelf(
    "Shelf_office_N1",
    28.6,
    4.1,
    32,
    5.1,
    2.1,
    "mdeck",
    [("d", 30, 4.6), ("c", 31.2, 4.6)],
)
shelf(
    "Shelf_office_N2",
    39.7,
    3,
    43.9,
    4.4,
    2.6,
    "deck",
    [("d", 40.2, 3.7), ("c", 41.4, 3.7), ("c", 42.8, 3.7)],
)
shelf(
    "Shelf_office_NE",
    50.4,
    2.9,
    54.6,
    4,
    2.5,
    "org",
    [("c", 53.8, 3.5), ("c", 52.4, 3.5)],
)
shelf("Shelf_W_bay", -30.2, -10.3, -26.6, -9.2, 1.9, "mdeck", [("c", -29.4, -9.8)])
b = Batch("Rolling_ladders", "Equipment")


def ladder(x, y, a, h=1.9, w=0.9, ln=1.9):
    c, s_ = math.cos(a), math.sin(a)
    f = lambda p, q, z: (x + p * c - q * s_, y + p * s_ + q * c, z)
    for q in (-w / 2, w / 2):
        b.bar(f(0, q, 0), f(ln, q, h), 0.07, "rail")
        b.bar(f(ln + 0.5, q, 0), f(ln + 0.5, q, h + 0.8), 0.06, "rail")
        b.bar(f(0, q, 0.7), f(ln, q, h + 0.8), 0.05, "rail")
        b.bar(f(ln, q, h + 0.8), f(ln + 0.5, q, h + 0.8), 0.05, "rail")
    for i in range(1, 8):
        b.bar(
            f(ln * i / 8, -w / 2, h * i / 8),
            f(ln * i / 8, w / 2, h * i / 8),
            0.14,
            "steel",
        )
    b.bar(f(ln + 0.25, -w / 2, h), f(ln + 0.25, w / 2, h), 0.45, "yel")


ladder(-2.4, -1.3, -H_)
ladder(8.2, -25.3, -0.1)
ladder(-24.4, -10.2, math.pi - 0.1)
ladder(47.6, 36.8, -0.1)
ladder(45.6, 48.4, 0, 2.2)
ladder(49.5, 4.6, -0.1)
b.done()
b = Batch("Lockers", "Equipment")


def lock(x, y, n, h=1.8, w=0.75, d=0.8):
    for i in range(n):
        b.box(x + i * w, y, 0, x + (i + 1) * w - 0.02, y + d, h, "steel")
        b.box(
            x + i * w + 0.05, y - 0.01, 0.1, x + (i + 1) * w - 0.07, y, h - 0.1, "mdeck"
        )
        b.box(
            x + (i + 1) * w - 0.18, y - 0.03, 0.9, x + (i + 1) * w - 0.13, y, 1.1, "blk"
        )


lock(-3.8, -7.9, 4)
lock(-25.8, -47.7, 4, 1.5)
lock(-0.7, -50.3, 4)
lock(5.6, -49.9, 2, 0.9)
b.done(0.01)
b = Batch("Bins_and_skips", "Equipment")
for x, y, m in (
    (2.4, -46.3, "stripe"),
    (2.3, -47.2, "green"),
    (4, -47.4, "stripe"),
    (-13.4, -50.9, "stripe"),
    (-4, -51, "green"),
    (-1.5, -48.6, "steel"),
    (46.7, -49.6, "green"),
    (-30.1, -11.2, "green"),
    (-1.5, -37.7, "green"),
    (31, -27.7, "stripe"),
    (5, -2.3, "stripe"),
):
    x, y = ground(x, y, 1)
    b.box(x - 0.42, y - 0.38, 0.1, x + 0.42, y + 0.38, 0.9, m)
    b.box(x - 0.46, y - 0.42, 0.9, x + 0.46, y + 0.42, 0.98, m)
b.hexa(
    [
        (12.2, -9.9, 0.1),
        (13.6, -9.9, 0.1),
        (13.6, -8.4, 0.1),
        (12.2, -8.4, 0.1),
        (11.9, -10.2, 1.3),
        (13.9, -10.2, 1.3),
        (13.9, -7.9, 1.3),
        (11.9, -7.9, 1.3),
    ],
    "red",
)
b.box(12.1, -10, 1.3, 13.7, -8.1, 1.31, "blk")
b.box(10.6, -29.6, 0.1, 15.6, -28.7, 0.8, "org")
b.box(10.8, -29.5, 0.8, 13, -28.8, 0.95, "blk")
b.box(13.2, -29.5, 0.8, 15.3, -28.8, 0.95, "blk")
b.done()
b = Batch("Machine_tools", "Equipment")
for x, y in ((23.6, -17.6), (27.9, -17.6)):
    b.box(x - 1.3, y - 0.8, 0, x + 0.7, y + 0.75, 1.35, "teal")
    b.box(x + 0.7, y - 0.5, 0, x + 1.7, y + 0.6, 0.9, "teal")
    b.box(x - 0.1, y - 1.05, 0.7, x + 0.6, y - 0.8, 1, "teal")
    b.box(x - 1.1, y - 0.82, 0.4, x - 0.5, y - 0.8, 1.1, "pane")
    b.box(x - 0.4, y - 0.5, 1.35, x + 0.5, y + 0.5, 1.42, "blk")
b.done(0.02)


# ---------------------------------------------------------------- vehicles
def forklift(x, y, a, name, cargo=True):
    b = Batch(name, "Vehicles")
    R_ = lambda x0, y0, z0, x1, y1, z1, m: b.box(
        x + x0, y + y0, z0, x + x1, y + y1, z1, m, a, (x, y)
    )
    c, s_ = math.cos(a), math.sin(a)
    f = lambda p, q, z: (x + p * c - q * s_, y + p * s_ + q * c, z)
    R_(-1.3, -0.55, 0.25, 0.6, 0.55, 0.85, "fl")
    R_(-1.45, -0.55, 0.3, -0.8, 0.55, 1.15, "fl")
    R_(-0.75, -0.4, 0.85, -0.1, 0.4, 1.0, "blk")
    R_(-0.85, -0.4, 1, -0.7, 0.4, 1.5, "blk")
    R_(0.25, -0.5, 0.85, 0.55, 0.5, 1.25, "blk")
    for p in (-0.9, 0.45):
        for q in (-0.62, 0.42):
            R_(p - 0.3, q, 0, p + 0.3, q + 0.2, 0.58, "blk")
    for p, q in ((-0.9, -0.5), (-0.9, 0.5), (0.45, -0.5), (0.45, 0.5)):
        b.bar(f(p, q, 0.85), f(p * 0.8, q, 2.25), 0.07, "blk")
    for i in range(6):
        R_(-0.75 + i * 0.22, -0.5, 2.22, -0.69 + i * 0.22, 0.5, 2.27, "blk")
    for q in (-0.4, 0.4):
        R_(0.7, q - 0.06, 0.05, 0.85, q + 0.06, 2.4, "blk")
        R_(0.85, q * 0.7 - 0.06, 0.1, 2, q * 0.7 + 0.06, 0.15, "steel")
    R_(0.72, -0.4, 1.2, 0.8, 0.4, 1.3, "blk")
    R_(0.72, -0.4, 2.3, 0.8, 0.4, 2.4, "blk")
    b.done()
    if cargo:
        p = f(1.5, 0, 0)
        load(p[0], p[1], 0.9, a, "Vehicles")


rad = math.radians
for x, y, a, n in (
    (13.9, -46.9, 180, "Forklift_1"),
    (38.4, -38.3, 45, "Forklift_2"),
    (42.9, 20.4, -68, "Forklift_3"),
    (-8.2, 46.7, 0, "Forklift_4"),
    (-41, 10.6, 180, "Reach_truck_5"),
    (-13.7, 23.2, -90, "Forklift_6"),
):
    forklift(x, y, rad(a), n, n[-1] != "5")
b = Batch("Pallet_jack", "Vehicles")
b.box(2.2, 30.7, 0.05, 3.5, 30.85, 0.15, "org")
b.box(2.2, 31.05, 0.05, 3.5, 31.2, 0.15, "org")
b.box(1.8, 30.7, 0.05, 2.2, 31.2, 0.6, "org")
b.bar((1.9, 30.95, 0.6), (1.4, 30.95, 1.2), 0.06, "blk")
b.done()
# ---------------------------------------------------------------- calibrated cameras (equidistant fisheye) + lamps
body = proto(
    "cctv",
    lambda b: (
        b.cyl(0, 0, 0.0, 0.16, 0.16, "white"),
        b.cyl(0, 0, -0.05, 0, 0.1, "blk"),
    ),
)
for e in CAL:
    R = Matrix(e["R"]).transposed() @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    d = bpy.data.cameras.new(f"F{e['cam']:02d}")
    d.type = "PANO"
    for ob in (d, getattr(d, "cycles", None)):
        try:
            ob.panorama_type = "FISHEYE_EQUIDISTANT"
            ob.fisheye_fov = 1024 / e["K"][0][0]
        except Exception:
            pass
    o = bpy.data.objects.new(f"F{e['cam']:02d}", d)
    o.matrix_world = Matrix.Translation(e["C"]) @ R.to_4x4()
    o["confidence"] = e["confidence"]
    d.clip_end = 300
    col("CCTV_cameras").objects.link(o)
    inst(
        body,
        f"F{e['cam']:02d}_housing",
        "CCTV_housings",
        Vector(e["C"]) + Vector((0, 0, 0.08)),
    )
b = Batch("High_bay_lamps", "Roof")
for x in cx[:-1]:
    for y in cy[:-1]:
        b.cyl(x + 5.4, y + 5.4, ZC - 0.25, ZC - 0.1, 0.4, "lamp")
b.done()
# ---------------------------------------------------------------- light, views, render
W = bpy.data.worlds.new("World")
scn.world = W
W.use_nodes = True
W.node_tree.nodes["Background"].inputs[0].default_value = (0.80, 0.87, 1, 1)
W.node_tree.nodes["Background"].inputs[1].default_value = 0.38
s_ = bpy.data.lights.new("Sun", "SUN")
s_.energy = 3.2
s_.angle = 0.12
s_.color = (1, 0.95, 0.87)
o = bpy.data.objects.new("Sun", s_)
o.rotation_euler = (rad(38), rad(-12), rad(-28))
col("Lighting").objects.link(o)
for i, (x, y) in enumerate(((-25, 25), (28, 25), (-25, -30), (28, -30))):
    l = bpy.data.lights.new(f"Area{i}", "AREA")
    l.energy = 5000
    l.size = 38
    l.color = (1, 0.97, 0.92)
    o = bpy.data.objects.new(f"Area{i}", l)
    o.location = (x, y, 30)
    col("Lighting").objects.link(o)


def view(name, loc, tgt, scale):
    c = bpy.data.cameras.new(name)
    c.type = "ORTHO"
    c.ortho_scale = scale
    c.clip_end = 800
    o = bpy.data.objects.new(name, c)
    o.location = loc
    d = Vector(tgt) - Vector(loc)
    o.rotation_euler = (
        d.to_track_quat("-Z", "Y").to_euler()
        if abs(d.x) + abs(d.y) > 0.01
        else (0, 0, 0)
    )
    col("Views").objects.link(o)
    return o


mid = Vector(((X0 + X1) / 2 + 1, (Y0 + Y1) / 2, 0))
iso = view(
    "Overview_iso", mid + Vector((-120, -150, 150)), mid + Vector((0, 0, 3)), 153
)
plan = view("Plan_top", mid + Vector((0, 0, 200)), mid, 166)
r = scn.render
r.engine = "CYCLES"
scn.cycles.device = "CPU"
r.threads_mode = "FIXED"
r.threads = 3
scn.cycles.samples = 40
scn.cycles.use_adaptive_sampling = True
scn.cycles.adaptive_threshold = 0.04
scn.cycles.max_bounces = 4
try:
    scn.cycles.use_denoising = True
    scn.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception as e:
    print("denoise", e)
r.resolution_x, r.resolution_y = 1440, 1000
r.film_transparent = False
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - High Contrast"
except Exception as e:
    print(e)
scn.view_settings.exposure = -0.25
hide = {
    "Roof",
    "Wall_S_upper",
    "Wall_W_upper",
    "CCTV_housings",
}  # dollhouse cut for the overview; toggle in the outliner
for n in hide:
    COL[n].hide_render = True
bpy.data.collections.remove(COL.pop("_tmp")) if "_tmp" in COL else None
scn.camera = iso
bpy.context.view_layer.update()
COL["Vehicles"].hide_render = True
COL["Vehicles"].hide_viewport = True
bpy.ops.wm.save_as_mainfile(filepath=HERE + "/twin.blend", compress=True)
"""Direct export from the Opus 36-camera reconstruction, excluding illustrative vehicles."""
import pathlib
from collections import defaultdict

import bpy
import numpy as np

root = pathlib.Path.cwd()
groups = defaultdict(list)
for obj in bpy.context.scene.objects:
    if (
        obj.type != "MESH"
        or obj.hide_render
        or any(
            c.hide_render or c.name in ("Vehicles", "People")
            for c in obj.users_collection
        )
    ):
        continue
    groups[obj.data.name].append(obj)
transform = np.eye(4)
scene = bpy.context.evaluated_depsgraph_get()
batches = []
for key, objs in groups.items():
    obj = objs[0].evaluated_get(scene)
    mesh = obj.to_mesh()
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        continue
    xyz = np.empty(3 * len(mesh.vertices), "f")
    mesh.vertices.foreach_get("co", xyz)
    ids = np.empty(len(mesh.loop_triangles) * 3, "i")
    mesh.loop_triangles.foreach_get("vertices", ids)
    mat = np.empty(len(mesh.loop_triangles), "i")
    mesh.loop_triangles.foreach_get("material_index", mat)
    rgb = np.array(
        [m.diffuse_color[:3] if m else [0.5] * 3 for m in mesh.materials] or [[0.5] * 3]
    )
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    for j, m in enumerate(mesh.materials):
        if m and m.name == "Concrete":
            rgb[j] = [0.56, 0.6, 0.62]
        if m and m.name == "Joint":
            rgb[j] = [0.41, 0.435, 0.46]
    tri = xyz.reshape(-1, 3)[ids].reshape(-1, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    matrices = [(transform @ np.array(o.matrix_world)).T for o in objs]
    batches.append((tri, normals, rgb[mat], matrices))
    obj.to_mesh_clear()
points = []
colors = []
for tri, normals, rgb, matrices in batches:
    xyz = tri.reshape(-1, 3)
    for a in matrices:
        points.append((xyz @ a[:3, :3] + a[3, :3]).astype("f"))
        n = normals @ np.linalg.inv(a[:3, :3]).T
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
        shade = 0.69 + 0.31 * np.maximum(0, n @ np.array([-0.4, -0.38, 0.83]))
        colors.append(
            np.repeat(
                np.clip(rgb * shade[:, None] * 255, 0, 255).astype("uint8"), 3, axis=0
            )
        )
np.savez_compressed("mesh.npz", xyz=np.vstack(points), colors=np.vstack(colors))
