"""ovrtx 0.6 Real-Time Path-Tracing of a g1_newton episode.

Two parts:

  build_stage(world, folder)   OpenUSD stage (pxr) of a procedural world: the
                               G1 + Inspire USD aligned link by link to the
                               simulated MJCF, the room, tables, mat, objects,
                               mannequins, lights, cameras and render products.
  Renderer(folder)             ovrtx renderer of that stage. `pose(episode)`
                               moves every robot link, object and mannequin to
                               the episode's state; `render(product)` returns
                               HdrColor (scene-linear Rec.709, physical camera
                               exposure applied) and depth (distance to the
                               image plane, metres).

Cameras. `camera_head` (640x400) and `camera_chest` (424x240) are the robot's
onboard RGB-D sensors: their poses come from the robot's own forward
kinematics, as on hardware. `spectator_main` (1920x1080), `spectator_aux`
(1280x720) and `hero` (1920x1080) are offline views for people
(SIMULATION-ONLY: they never feed perception, control or habits).

Render settings on every product: "Real-Time Path-Tracing", depth of field
off, DLSS-NR off, DLSS frame generation off, eco mode off, auto exposure off.
Display images use the AgX view transform: Blender's OCIO AgX (`agx.py`, run
with Blender's Python) for stills, and the numpy approximation `agx_display`
for sensor streams.

Run the stills with ImitationLab's Isaac Lab 3.0 python (pxr, ovrtx 0.6).
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")  # pxr (stage authoring) and ovrtx share the process

from . import assets  # noqa: E402
from . import model as robot_model  # noqa: E402

ROBOT_USD = Path(os.environ.get(
    "G1_NEWTON_ROBOT_USD", "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/"
    "robots/g1/g1_29dof_with_inspire_rev_1_0.usd"))
BLENDER_PYTHON = Path(os.environ.get(
    "G1_NEWTON_BLENDER_PYTHON", "/home/fwu91/.local/opt/blender-4.2.3-linux-x64/4.2/python/bin/python3.11"))
HIDDEN_LINKS = {"left_hand_camera_base_link", "right_hand_camera_base_link"}
GATE_MM = (36.0, 20.25)
# One exposure for the indoor scenes: EV100 7 (an office lit by LED panels), shutter 1/50 s, f/4.
EV100, SHUTTER_S, FSTOP = 7.0, 1 / 50, 4.0
WINDOW_KELVIN = 6500.
RESOLUTION = {"spectator_main": (1920, 1080), "spectator_aux": (1280, 720), "hero": (1920, 1080),
              **{name: tuple(spec[1]) for name, spec in robot_model.CAMERAS.items()}}
ONBOARD = tuple(robot_model.CAMERAS)
RTPT = dict(spp=4, bounces=6, accumulation=256)


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def look_at(eye, target, up=(0, 0, 1)):
    """Camera-to-world matrix (column vectors) of a USD camera: -Z forward, +Y up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, np.cross(right, forward), -forward, eye
    return T


def exposure():
    return dict(fstop=FSTOP, time=SHUTTER_S, iso=float(100 * FSTOP ** 2 / (SHUTTER_S * 2 ** EV100)))


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


# ---------------------------------------------------------------- AgX (numpy)
# Minimal AgX (B. Wrensch's fit of Troy Sobotka's AgX Base): inset matrix, log2 encoding over
# [-12.47, +4.03] EV around 0.18, a 6th-order sigmoid, outset matrix. Columns as in the GLSL source.
_AGX_IN = np.array([[.842479062253094, .0423282422610123, .0423756549057051],
                    [.0784335999999992, .878468636469772, .0784336],
                    [.0792237451477643, .0791661274605434, .879142973793104]])
_AGX_OUT = np.array([[1.19687900512017, -.0528968517574562, -.0529716355144438],
                     [-.0980208811401368, 1.15190312990417, -.0980434501171241],
                     [-.0990297440797205, -.0989611768448433, 1.15107367264116]])
_AGX_EV = (-12.47393, 4.026069)


def agx_display(hdr):
    """Scene-linear Rec.709 -> 8-bit sRGB through an AgX approximation (sensor streams)."""
    rgb = np.clip(np.nan_to_num(np.asarray(hdr, np.float32)[..., :3], nan=0., posinf=0.), 1e-10, None)
    x = np.clip(np.log2(rgb @ _AGX_IN), *_AGX_EV)
    x = (x - _AGX_EV[0]) / (_AGX_EV[1] - _AGX_EV[0])
    x2 = x * x
    x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + .4298 * x2 + .1191 * x - .00232
    linear = np.clip(np.clip(x, 0, 1) ** 2.2 @ _AGX_OUT, 0, 1)
    encoded = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def agx_still(hdr, png, look="None", depth=None, depth_png=None):
    """Exact Blender OCIO AgX for a still: stage the HDR as npz and run `agx.py` in Blender's Python."""
    png = Path(png)
    staged = png.with_suffix(".hdr.npz")
    arrays = dict(hdr=np.asarray(hdr, np.float32))
    if depth is not None:
        arrays["depth"] = np.asarray(depth, np.float32)
    np.savez(staged, **arrays)
    cmd = [str(BLENDER_PYTHON), str(Path(__file__).with_name("agx.py")), str(staged), str(png), "--look", look]
    if depth_png is not None and depth is not None:
        cmd += ["--depth", str(depth_png)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, env={"PATH": os.environ.get("PATH", "")})
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- geometry
def rounded_box(half, radius, n=8):
    """Quad mesh of a box with rounded edges inside the envelope ``half``; UVs in metres."""
    half = np.asarray(half, float)
    radius = min(radius, .9 * half.min())
    core = half - radius
    points, normals, uvs, counts, indices = [], [], [], [], []
    t = np.concatenate([np.linspace(-1, -.8, n // 2, endpoint=False), np.linspace(-.8, .8, n),
                        np.linspace(.8 + .2 / (n // 2), 1, n // 2)])
    k = len(t)
    for axis in range(3):
        for sign in (-1, 1):
            u_axis, v_axis = [(1, 2), (2, 0), (0, 1)][axis]
            if sign < 0:
                u_axis, v_axis = v_axis, u_axis
            base = len(points)
            for a in t:
                for b in t:
                    q = np.zeros(3)
                    q[axis] = sign * half[axis]
                    q[u_axis], q[v_axis] = a * half[u_axis], b * half[v_axis]
                    clamp = np.clip(q, -core, core)
                    direction = q - clamp
                    direction /= np.linalg.norm(direction)
                    p = clamp + radius * direction
                    points.append(p)
                    normals.append(direction)
                    uvs.append((p[u_axis], p[v_axis]))
            for i in range(k - 1):
                for j in range(k - 1):
                    counts.append(4)
                    indices.extend([base + i * k + j, base + (i + 1) * k + j, base + (i + 1) * k + j + 1,
                                    base + i * k + j + 1])
    return np.array(points), np.array(normals), np.array(uvs), counts, indices


def lathe(radius, half_height, fillet, n=48, rings=6):
    """Closed cylinder with filleted rims about +z, inside the envelope (radius, half_height)."""
    fillet = min(fillet, .9 * radius, .9 * half_height)
    profile = [(0., -half_height, 0., -1.)]
    for a in np.linspace(-np.pi / 2, 0, rings):
        profile.append((radius - fillet + fillet * np.cos(a), -half_height + fillet + fillet * np.sin(a),
                        np.cos(a), np.sin(a)))
    for a in np.linspace(0, np.pi / 2, rings):
        profile.append((radius - fillet + fillet * np.cos(a), half_height - fillet + fillet * np.sin(a),
                        np.cos(a), np.sin(a)))
    profile.append((0., half_height, 0., 1.))
    points, normals, uvs, counts, indices = [], [], [], [], []
    m = len(profile)
    for i in range(n):
        phi = 2 * np.pi * i / n
        c, s = np.cos(phi), np.sin(phi)
        for r, z, nr, nz in profile:
            points.append((r * c, r * s, z))
            normals.append((nr * c, nr * s, nz))
            uvs.append((phi * radius, z))
    for i in range(n):
        for j in range(m - 1):
            a, b = i * m + j, ((i + 1) % n) * m + j
            counts.append(4)
            indices.extend([a, b, b + 1, a + 1])
    return np.array(points), np.array(normals), np.array(uvs), counts, indices


def ellipsoid(center, radii, n=20):
    """UV ellipsoid (quad mesh)."""
    center, radii = np.asarray(center, float), np.asarray(radii, float)
    points, normals, counts, indices = [], [], [], []
    for i in range(n + 1):
        th = np.pi * i / n
        for j in range(n):
            ph = 2 * np.pi * j / n
            u = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            points.append(center + radii * u)
            g = u / radii
            normals.append(g / np.linalg.norm(g))
    for i in range(n):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            counts.append(4)
            indices.extend([a, a + n, b + n, b])
    return np.array(points), np.array(normals), counts, indices


def capsule_between(a, b, radius, n=16):
    """Capsule from point a to point b as a stretched lathe (quad mesh), world-aligned."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    length = np.linalg.norm(axis)
    p, nrm, _, counts, indices = lathe(radius, length / 2 + radius, radius * .999, n=n, rings=5)
    z = axis / length
    x = np.cross(z, [0, 0, 1.]) if abs(z[2]) < .95 else np.cross(z, [1., 0, 0])
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    return p @ R.T + (a + b) / 2, nrm @ R.T, counts, indices


def mannequin_parts(height):
    """A neutral articulated mannequin standing at the origin facing +x, scaled to ``height``; every part
    lies inside the physics capsule (radius 0.19 m, 0.0-1.74 m)."""
    s = height / 1.75
    parts = []
    for side in (-1, 1):
        y = .095 * side * s
        parts.append(capsule_between([0, y, .08 * s], [.01 * s, y, .47 * s], .055 * s))       # shin
        parts.append(capsule_between([.01 * s, y, .50 * s], [0, y * .95, .86 * s], .07 * s))  # thigh
        parts.append(capsule_between([0, .17 * side * s, 1.38 * s], [.02 * s, .19 * side * s, 1.12 * s], .042 * s))
        parts.append(capsule_between([.02 * s, .19 * side * s, 1.10 * s], [.07 * s, .17 * side * s, .88 * s],
                                     .036 * s))
        parts.append(ellipsoid([.04 * s, .095 * side * s, .035 * s], [.12 * s, .045 * s, .035 * s]))  # foot
    parts.append(ellipsoid([0, 0, .95 * s], [.10 * s, .155 * s, .11 * s]))                    # pelvis
    parts.append(ellipsoid([0, 0, 1.22 * s], [.11 * s, .17 * s, .22 * s]))                     # torso
    parts.append(capsule_between([0, 0, 1.44 * s], [0, 0, 1.52 * s], .05 * s))                 # neck
    parts.append(ellipsoid([.01 * s, 0, 1.62 * s], [.095 * s, .08 * s, .115 * s]))             # head
    return parts


def smooth_normals(points, indices, crease_deg=40.0, weld_m=1e-6):
    """Per-corner normals for an unwelded triangle soup: area-weighted face normals meeting at a welded
    position within the crease angle (kinex/script/halo/cinema/stage.py)."""
    P = points[indices].reshape(-1, 3, 3)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(n, axis=1)
    unit = n / np.maximum(area, 1e-20)[:, None]
    corners = len(indices)
    face = np.arange(corners) // 3
    _, vid = np.unique(np.round(points[indices] / weld_m).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.ravel()
    order = np.argsort(vid, kind="stable")
    sizes = np.bincount(vid)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    k = sizes[vid[order]]
    rep = np.repeat(np.arange(corners), k)
    within = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    j = order[np.repeat(starts[vid[order]], k) + within]
    i = order[rep]
    fi, fj = face[i], face[j]
    keep = (unit[fi] * unit[fj]).sum(1) > np.cos(np.radians(crease_deg))
    w = area[fj] * keep
    out = np.zeros((corners, 3))
    for axis in range(3):
        out[:, axis] = np.bincount(i, weights=w * unit[fj, axis], minlength=corners)
    norm = np.linalg.norm(out, axis=1)
    return np.where(norm[:, None] > 0, out / np.maximum(norm, 1e-20)[:, None], unit[face])


def kabsch(a, b):
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1, 1, d]) @ u.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cb - R @ ca
    return T


# ---------------------------------------------------------------- stage authoring (pxr)
class _Usd:
    """pxr helpers, imported lazily so the ROS-side process never needs pxr."""

    def __init__(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdRender, UsdShade, Vt
        self.Gf, self.Sdf, self.Usd, self.UsdGeom, self.UsdLux = Gf, Sdf, Usd, UsdGeom, UsdLux
        self.UsdPhysics, self.UsdRender, self.UsdShade, self.Vt = UsdPhysics, UsdRender, UsdShade, Vt
        T = Sdf.ValueTypeNames
        self.C3, self.F, self.B, self.I, self.U, self.TOK = T.Color3f, T.Float, T.Bool, T.Int, T.UInt, T.Token

    def matrix(self, T):
        return self.Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())

    @staticmethod
    def from_gf(M):
        return np.array(M, float).T

    def shader_material(self, stage, path, asset, identifier, inputs):
        Sdf, UsdShade = self.Sdf, self.UsdShade
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(asset), "mdl")
        shader.SetSourceAssetSubIdentifier(identifier, "mdl")
        for name, (kind, value) in inputs.items():
            shader.CreateInput(name, kind).Set(value)
        out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for terminal in ("Surface", "Displacement", "Volume"):
            getattr(material, f"Create{terminal}Output")("mdl").ConnectToSource(out)
        return material

    def surface(self, stage, path, **kw):
        """OmniSurface, untextured (UV-free). Colours are linear Rec.709 albedos."""
        C3, F = self.C3, self.F
        names = dict(color=("diffuse_reflection_color", C3), diffuse_roughness=("diffuse_reflection_roughness", F),
                     metalness=("metalness", F), roughness=("specular_reflection_roughness", F),
                     specular=("specular_reflection_weight", F), ior=("specular_reflection_ior", F),
                     coat=("coat_weight", F), coat_roughness=("coat_roughness", F),
                     sss=("subsurface_weight", F), sss_color=("subsurface_scattering_color", C3),
                     sss_scale=("subsurface_scale", F))
        inputs = {names[k][0]: (names[k][1], self.Gf.Vec3f(*map(float, v)) if names[k][1] == C3 else float(v))
                  for k, v in kw.items()}
        return self.shader_material(stage, path, "OmniSurface.mdl", "OmniSurface", inputs)

    def vmaterial(self, stage, path, module, identifier):
        return self.shader_material(stage, path, str(assets.VMATERIALS / module), identifier, {})

    def bind(self, prim, material):
        self.UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def mesh(self, stage, path, points, normals, counts, indices, uv=None, double_sided=False):
        UsdGeom, Vt, Gf = self.UsdGeom, self.Vt, self.Gf
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray(list(map(int, counts))))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, indices))))
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateDoubleSidedAttr(double_sided)
        if uv is not None:
            st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", self.Sdf.ValueTypeNames.TexCoord2fArray,
                                                      UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
        lo, hi = np.min(points, 0), np.max(points, 0)
        m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        return m


def materials(u, stage, world):
    looks = "/World/Looks"
    u.UsdGeom.Scope.Define(stage, looks)
    room = world["room"]
    tables = {tuple(b["material"]) for b in world["static_boxes"] if b.get("role") in ("table_top", "table_leg", "obstacle")}
    out = dict(
        # G1 shell: matte off-white polymer; joints and face: anodised charcoal.
        armor=u.surface(stage, f"{looks}/ArmorMatteOffWhite", color=(.70, .69, .66), diffuse_roughness=.35,
                        roughness=.52, ior=1.5, coat=.08, coat_roughness=.4),
        charcoal=u.surface(stage, f"{looks}/AnodizedCharcoal", color=(.04, .041, .045), metalness=.4,
                           roughness=.42, specular=.75),
        # Inspire: satin white covers, black fingertip shells and softer, low-gloss contact surfaces.
        housing=u.surface(stage, f"{looks}/InspireShellWhite", color=(.78, .79, .80), metalness=0.,
                          diffuse_roughness=.32, roughness=.39, specular=.62, ior=1.49),
        finger=u.surface(stage, f"{looks}/InspireShellBlack", color=(.014, .016, .019), metalness=0.,
                         diffuse_roughness=.45, roughness=.42, specular=.55, ior=1.48),
        elastomer=u.surface(stage, f"{looks}/ElastomerPadBlack", color=(.008, .009, .010), diffuse_roughness=.6,
                            roughness=.68, specular=.5, ior=1.45),
        silicone=u.surface(stage, f"{looks}/SiliconeMat", color=srgb_to_linear(world_mat_color(world)),
                           diffuse_roughness=.6, roughness=.6, specular=.6, ior=1.41, sss=.06,
                           sss_color=(.1, .6, .7), sss_scale=.002),
        ceiling=u.surface(stage, f"{looks}/CeilingWhite", color=(.78, .78, .77), diffuse_roughness=.8,
                          roughness=.8, specular=.3),
        floor=u.vmaterial(stage, f"{looks}/Floor", *room["floor"]),
        wall=u.vmaterial(stage, f"{looks}/Wall", *room["wall"]),
    )
    for k, material in enumerate(sorted(tables)):
        out[("table",) + material] = u.vmaterial(stage, f"{looks}/Table{k}", *material)
    base = tuple(world_mat_color(world))
    for box in world["static_boxes"]:
        if box.get("role") == "mat" and tuple(box.get("color", base)) != base:
            out[box["name"]] = _mat_look(u, stage, f"{looks}/{box['name']}", box["color"])
    table_look = ("table",) + tuple(sorted(tables)[0]) if tables else "armor"
    for prop in world.get("props", ()):
        for k, part in enumerate(prop["parts"]):
            key = f"{prop['name']}_{k}"
            if part.get("look") == "table":
                out[key] = out[table_look]
            elif part.get("look") == "silicone":
                out[key] = _mat_look(u, stage, f"{looks}/{key}", part["color"])
            else:
                out[key] = u.surface(stage, f"{looks}/{key}", color=srgb_to_linear(part["color"]),
                                     diffuse_roughness=.35, roughness=.4, ior=1.5, coat=.2, coat_roughness=.3)
    for obj in world["objects"]:
        out[obj["name"]] = u.surface(stage, f"{looks}/{obj['name']}", color=srgb_to_linear(obj["color"]),
                                     diffuse_roughness=.3, roughness=.38, ior=1.5, coat=.25, coat_roughness=.3)
    for person in world["mannequins"]:
        out[person["name"]] = u.surface(stage, f"{looks}/{person['name']}", color=srgb_to_linear(person["color"]),
                                        diffuse_roughness=.4, roughness=.45, ior=1.5, coat=.15)
    return out


def world_mat_color(world):
    mats = [b for b in world["static_boxes"] if b.get("role") == "mat"]
    mats += [p for prop in world.get("props", ()) if prop.get("role") == "mat" for p in prop["parts"]]
    return mats[0].get("color", (.04, .55, .62)) if mats else (.04, .55, .62)


def _mat_look(u, stage, path, color):
    return u.surface(stage, path, color=srgb_to_linear(color), diffuse_roughness=.6, roughness=.6, specular=.6,
                     ior=1.41, sss=.06, sss_color=(.1, .6, .7), sss_scale=.002)


def room(u, stage, world, looks):
    """Floor, walls, ceiling (render-only: physics has a ground plane and open-top walls) and furniture."""
    UsdGeom = u.UsdGeom
    UsdGeom.Scope.Define(stage, "/World/Room")
    L, W, H = world["room"]["size"]
    wall = .10
    slabs = [("floor", [L / 2, W / 2, -.025], [L / 2 + wall, W / 2 + wall, .025], 0., "floor"),
             ("ceiling", [L / 2, W / 2, H + .025], [L / 2 + wall, W / 2 + wall, .025], 0., "ceiling")]
    for box in world["static_boxes"]:
        role = box.get("role")
        if role == "wall":
            slabs.append((box["name"], box["pos"], box["half"], box.get("yaw", 0.), "wall"))
        elif role in ("table_top", "table_leg", "obstacle"):
            slabs.append((box["name"], box["pos"], box["half"], box.get("yaw", 0.), ("table",) + tuple(box["material"])))
        elif role == "mat":
            slabs.append((box["name"], box["pos"], box["half"], box.get("yaw", 0.),
                          box["name"] if box["name"] in looks else "silicone"))
    for name, pos, half, yaw, look in slabs:
        radius = .0015 if (look == "silicone" or str(look).startswith("target_mat")) else (.004 if "table" in look else .01)
        points, normals, uv, counts, indices = rounded_box(half, radius)
        R = yaw_matrix(yaw)
        m = u.mesh(stage, f"/World/Room/{name}", points @ R.T + pos, normals @ R.T, counts, indices,
                   uv + np.asarray(pos)[:2] if look in ("floor", "ceiling") else uv)
        u.bind(m.GetPrim(), looks[look])


def dynamic_bodies(u, stage, world, looks):
    """Free objects and mannequins: one Xform per body, driven by the episode's body poses."""
    UsdGeom = u.UsdGeom
    UsdGeom.Scope.Define(stage, "/World/Objects")
    UsdGeom.Scope.Define(stage, "/World/People")
    paths = {}
    for obj in world["objects"]:
        root = UsdGeom.Xform.Define(stage, f"/World/Objects/{obj['name']}")
        half = np.asarray(obj["half"], float)
        if obj["shape"] == "cylinder":
            points, normals, uv, counts, indices = lathe(half[0], half[2], .003)
        else:
            points, normals, uv, counts, indices = rounded_box(half, .003)
        m = u.mesh(stage, f"{root.GetPath()}/shape", points, normals, counts, indices, uv)
        u.bind(m.GetPrim(), looks[obj["name"]])
        paths[obj["name"]] = str(root.GetPath())
    if world.get("props"):
        UsdGeom.Scope.Define(stage, "/World/Props")
    for prop in world.get("props", ()):
        root = UsdGeom.Xform.Define(stage, f"/World/Props/{prop['name']}")
        for k, part in enumerate(prop["parts"]):
            half = np.asarray(part["half"], float)
            if part.get("shape") == "cylinder":
                points, normals, uv, counts, indices = lathe(half[0], half[2], .002)
            else:
                points, normals, uv, counts, indices = rounded_box(half, min(.003, half.min() * .5))
            m = u.mesh(stage, f"{root.GetPath()}/part{k:02d}", points + part["pos"], normals, counts, indices, uv)
            u.bind(m.GetPrim(), looks[f"{prop['name']}_{k}"])
        paths[prop["name"]] = str(root.GetPath())
    for person in world["mannequins"]:
        root = UsdGeom.Xform.Define(stage, f"/World/People/{person['name']}")
        for k, (points, normals, counts, indices) in enumerate(mannequin_parts(person["height"])):
            m = u.mesh(stage, f"{root.GetPath()}/part{k:02d}", points, normals, counts, indices)
            u.bind(m.GetPrim(), looks[person["name"]])
        paths[person["name"]] = str(root.GetPath())
    return paths


def _usd_link(name):
    return {"R_hand_base_link": "right_hand_base_link", "L_hand_base_link": "left_hand_base_link"}.get(name, name)


def _hand_shell(link):
    """The four fingers each have two links. The thumb has a swivel and three links."""
    if link in ("right_hand_base_link", "left_hand_base_link"):
        return "housing"
    if not link.startswith(("L_", "R_")):
        return None
    digit = link[2:]
    if digit.startswith("thumb_"):
        return "finger" if digit in ("thumb_proximal_base", "thumb_distal") else "housing"
    return "finger" if digit.endswith("_intermediate") else "housing"


def robot(u, stage, cpu, looks):
    """Align the G1 + Inspire USD to the MJCF with ICP and assign visual materials only."""
    import mujoco as mj
    Usd, UsdGeom, UsdPhysics, UsdShade, Vt = u.Usd, u.UsdGeom, u.UsdPhysics, u.UsdShade, u.Vt
    root = "/World/Robot"
    stage.DefinePrim(root, "Xform").GetReferences().AddReference(str(ROBOT_USD))
    pelvis = cpu.body(robot_model.ROBOT_ROOT).id
    bodies = [b for b in range(cpu.nbody) if cpu.body_rootid[b] == pelvis]
    rest = mj.MjData(cpu)
    rest.qpos[:] = 0
    rest.qpos[3] = 1
    mj.mj_kinematics(cpu, rest)
    cache = UsdGeom.XformCache()

    def world_of(p):
        return u.from_gf(cache.GetLocalToWorldTransform(p))

    def points_in(link, prim_):
        L = world_of(link)
        out = []
        for x in Usd.PrimRange(prim_):
            if x.GetTypeName() == "Mesh":
                M = np.linalg.inv(L) @ world_of(x)
                p = np.array(x.GetAttribute("points").Get(), float)
                out.append(p @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(out)

    links, drivers, corrections, report, rest_of = [], [], [], {}, {}
    for b in bodies:
        name = cpu.body(b).name
        link = stage.GetPrimAtPath(f"{root}/{_usd_link(name)}")
        if not link:
            report[name] = None
            continue
        parts = []
        for g in np.flatnonzero((cpu.geom_bodyid == b) & (cpu.geom_type == mj.mjtGeom.mjGEOM_MESH)):
            if cpu.geom_group[g] != 1 and ((cpu.geom_bodyid == b) & (cpu.geom_group == 1)).any():
                continue
            mesh = cpu.geom_dataid[g]
            vert = cpu.mesh_vert[cpu.mesh_vertadr[mesh]:cpu.mesh_vertadr[mesh] + cpu.mesh_vertnum[mesh]]
            parts.append(vert @ rotation(cpu.geom_quat[g]).T + cpu.geom_pos[g])
        U = world_of(link)
        Mj = np.eye(4)
        Mj[:3, :3], Mj[:3, 3] = rotation(rest.xquat[b]), rest.xpos[b]
        C = np.linalg.inv(Mj) @ U
        if parts and link.GetChild("visuals"):
            from scipy.spatial import cKDTree
            usd_points = points_in(link, link.GetChild("visuals"))
            mj_points = np.concatenate(parts)
            tree = cKDTree(mj_points)
            for _ in range(40):
                _, idx = tree.query(usd_points @ C[:3, :3].T + C[:3, 3])
                C = kabsch(usd_points, mj_points[idx])
            dist = tree.query(usd_points @ C[:3, :3].T + C[:3, 3])[0]
            report[name] = round(float(np.sqrt((dist ** 2).mean()) * 1e3), 3)
        links.append(f"{root}/{_usd_link(name)}")
        drivers.append(name)
        corrections.append(C)
        rest_of[_usd_link(name)] = (U, C)
    driven = {p.split("/")[-1] for p in links}
    # USD links the MJCF merged into a parent body (head, logo, lidar, IMUs, cameras) ride on that parent.
    for joint in stage.GetPrimAtPath(f"{root}/joints").GetChildren():
        j = UsdPhysics.Joint(joint)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1 or b1[0].name in driven or not b0 or b0[0].name not in driven:
            continue
        U_parent, C_parent = rest_of[b0[0].name]
        U_child = world_of(stage.GetPrimAtPath(f"{root}/{b1[0].name}"))
        links.append(f"{root}/{b1[0].name}")
        drivers.append(drivers[links.index(f"{root}/{b0[0].name}")])
        corrections.append(C_parent @ np.linalg.inv(U_parent) @ U_child)
    for link in stage.GetPrimAtPath(root).GetChildren():
        coll = link.GetChild("collisions")
        if coll:
            UsdGeom.Imageable(coll).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        if link.GetName() in HIDDEN_LINKS:
            UsdGeom.Imageable(link).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    sensors = []
    counts = {}
    for x in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if x.GetTypeName() != "Mesh" or "/collisions/" in str(x.GetPath()):
            continue
        original = UsdShade.MaterialBindingAPI(x).ComputeBoundMaterial()[0]
        original = original.GetPath().name if original else ""
        link_name = str(x.GetPath()).split("/")[3]
        hand = _hand_shell(link_name)
        role = hand or {"material_CAD1EE": "charcoal", "material_191919": "charcoal",
                        "DefaultMaterial_0": "charcoal"}.get(original, "armor")
        for anc in (x.GetParent(), x.GetParent().GetParent()):
            rel = anc.GetRelationship("material:binding")
            if rel and rel.GetTargets():
                u.bind(anc, looks[role])
        u.bind(x, looks[role])
        counts[role] = counts.get(role, 0) + 1
        mesh_ = UsdGeom.Mesh(x)
        fv = np.array(mesh_.GetFaceVertexCountsAttr().Get())
        points = np.array(mesh_.GetPointsAttr().Get(), float)
        indices = np.array(mesh_.GetFaceVertexIndicesAttr().Get())
        if (fv == 3).all() and mesh_.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            normals = smooth_normals(points, indices)
            authored = np.array(mesh_.GetNormalsAttr().Get(), float)
            if (normals * authored).sum(1).mean() < 0:
                normals = -normals
            mesh_.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        if hand:
            mj_name = {"right_hand_base_link": "R_hand_base_link", "left_hand_base_link": "L_hand_base_link"}.get(
                link_name, link_name)
            k = drivers.index(mj_name) if mj_name in drivers else None
            if k is None or (fv != 3).any():
                continue
            # Mesh points in the MJCF body frame: link frame (USD) -> body frame through the correction.
            L = world_of(stage.GetPrimAtPath(f"{root}/{link_name}"))
            M = corrections[k] @ np.linalg.inv(L) @ world_of(x)
            tri = (points[indices] @ M[:3, :3].T + M[:3, 3]).reshape(-1, 3, 3)
            for name, centre, axes in _pad_mounts(cpu, mj_name, tri.reshape(-1, 3)):
                sensors.append((links[k], corrections[k], name, tri, centre, axes))
    # Add the 17 visual-only sensors per hand after traversal so they do
    # not get rebound as part of the original USD housing.
    for sensor in sensors:
        _sensor_mesh(u, stage, *sensor, looks["elastomer"])
    counts["elastomer"] = len(sensors)
    return dict(links=links, drivers=drivers, corrections=np.array(corrections), icp_rms_mm=report,
                material_counts=counts)


def _pad_mounts(cpu, body, points):
    """Locate the bundled RH56DFTP pad visuals on the older simulated hand links.

    Coordinates are in the MJCF link frame. The palm and thumb have their
    own layout. Digits bend about the local joint axis toward the palm.
    """
    side = "right" if body.startswith("R_") else "left"
    digit, part = body[2:].split("_", 1)
    if part == "base_link":
        sign = 1 if side == "right" else -1
        yield f"{side}_palm_force_sensor", np.array([.141, 0., -.003]), np.array(
            [[0., 0., sign], [1., 0., 0.], [0., sign, 0.]])
        return
    if part == "proximal_base":  # thumb swivel
        return
    axis = cpu.jnt_axis[cpu.body_jntadr[cpu.body(body).id]]
    far = points[np.argmax(np.linalg.norm(points, axis=1))]
    along = far - axis * (far @ axis)
    along /= np.linalg.norm(along)
    normal = np.cross(axis, along)
    width = points @ axis
    mid = axis * ((width.min() + width.max()) / 2)
    length = (points @ along).max()
    layout = {"proximal": [(1, .49)], "intermediate": [(2, .67), (3, None)]}
    if digit == "thumb":
        layout = {"proximal": [(1, .55)], "intermediate": [(2, .55)], "distal": [(3, .52), (4, None)]}
    if digit == "pinky":
        digit = "little"
    for number, fraction in layout[part]:
        name = f"{side}_{digit}_force_sensor_{number}"
        if fraction is None:
            # The small terminal sensor faces out of the end of the digit.
            tip = points[points @ along > length - .001]
            yield name, mid + normal * np.mean(tip @ normal), np.array([axis, -normal, along])
        else:
            yield name, mid + along * (length * fraction), np.array([axis, along, normal])


def _sensor_mesh(u, stage, link, correction, name, tri, centre, axes, material):
    """Fit the sensor's flexible backing to the curved shell. Visual only.

    Sample the palmar surface on a small grid by intersecting normal rays
    with the original triangles. Use a smooth local fit so CAD seams and
    screw holes do not appear as jagged edges across a tactile pad.
    """
    stl = assets.INSPIRE.parent / "meshes" / f"{name}.STL"
    # Binary STL records are a normal, three vertices in metres and two attribute bytes.
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    faces = np.fromfile(stl, dtype=dtype, offset=84)["vertices"]
    v = faces.reshape(-1, 3).astype(float)
    v[:, :2] -= (v[:, :2].max(0) + v[:, :2].min(0)) / 2
    half = v[:, :2].max(0)
    shell = (tri - centre) @ axes.T
    a, b, c = shell.transpose(1, 0, 2)
    b, c = b - a, c - a
    det = b[:, 0]*c[:, 1] - b[:, 1]*c[:, 0]
    valid = np.abs(det) > 1e-13
    a, b, c, det = (arr[valid] for arr in (a, b, c, det))

    def basis(x, y):
        return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], axis=-1)

    samples, depth = [], []
    for x in np.linspace(-.65, .65, 5):
        for y in np.linspace(-.78, .78, 7):
            dx, dy = x*half[0]-a[:, 0], y*half[1]-a[:, 1]
            s = (dx*c[:, 1] - dy*c[:, 0]) / det
            t = (dy*b[:, 0] - dx*b[:, 1]) / det
            hit = (s >= 0) & (t >= 0) & (s+t <= 1)
            if hit.any():
                samples.append(basis(x, y))
                depth.append((a[:, 2] + s*b[:, 2] + t*c[:, 2])[hit].max())
    fit, _, rank, _ = np.linalg.lstsq(samples, depth, rcond=None)
    if rank < 6:
        raise ValueError(f"Cannot fit Inspire pad {name} to {link}")
    v[:, 2] += basis(*(v[:, :2]/half).T) @ fit + .00025
    # The visual follows the existing USD link, without an extra physics body.
    v = (v @ axes + centre - correction[:3, 3]) @ correction[:3, :3]
    indices = np.arange(len(v))
    m = u.mesh(stage, f"{link}/visuals/{name}", v, smooth_normals(v, indices), [3]*len(faces), indices)
    u.bind(m.GetPrim(), material)


def lights(u, stage, world):
    UsdGeom, UsdLux, Sdf = u.UsdGeom, u.UsdLux, u.Sdf
    UsdGeom.Scope.Define(stage, "/World/Lights")
    L, W, H = world["room"]["size"]
    light = world["light"]
    nx, ny = max(2, int(round(L / 2.4))), max(2, int(round(W / 2.4)))
    for i in range(nx):
        for j in range(ny):
            panel = UsdLux.RectLight.Define(stage, f"/World/Lights/Panel_{i}_{j}")
            panel.CreateWidthAttr(1.2)
            panel.CreateHeightAttr(.6)
            panel.CreateIntensityAttr(light["ceiling_nits"])
            panel.CreateEnableColorTemperatureAttr(True)
            panel.CreateColorTemperatureAttr(light["kelvin"])
            T = np.eye(4)
            T[:3, 3] = (L * (i + .5) / nx, W * (j + .5) / ny, H - .005)  # emits along local -Z: down
            UsdGeom.Xformable(panel).AddTransformOp().Set(u.matrix(T))
    # A daylight window on the wall the sun azimuth points at, a few millimetres inside the wall face.
    a = light["sun_azimuth"]
    d = np.array([np.cos(a), np.sin(a)])
    if abs(d[0]) * W > abs(d[1]) * L:
        x = L - .01 if d[0] > 0 else .01
        centre, inward, along = (x, W / 2), np.array([-np.sign(d[0]), 0.]), np.array([0., 1.])
    else:
        y = W - .01 if d[1] > 0 else .01
        centre, inward, along = (L / 2, y), np.array([0., -np.sign(d[1])]), np.array([1., 0.])
    window = UsdLux.RectLight.Define(stage, "/World/Lights/Window")
    window.CreateWidthAttr(2.0)
    window.CreateHeightAttr(1.3)
    window.CreateIntensityAttr(light["sun_nits"])
    window.CreateEnableColorTemperatureAttr(True)
    window.CreateColorTemperatureAttr(WINDOW_KELVIN)
    T = np.eye(4)
    z_axis = np.array([*-inward, 0.])        # a RectLight emits along its local -Z: into the room
    y_axis = np.array([0., 0., 1.])
    T[:3, 0], T[:3, 1], T[:3, 2] = np.cross(y_axis, z_axis), y_axis, z_axis   # right-handed
    T[:3, 3] = (centre[0], centre[1], 1.55)
    UsdGeom.Xformable(window).AddTransformOp().Set(u.matrix(T))
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        prim.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)


def camera(u, stage, name, resolution, vertical_fov_deg, clip=(.02, 60.)):
    UsdGeom, F = u.UsdGeom, u.F
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    vertical = GATE_MM[1]
    cam.CreateVerticalApertureAttr(vertical)
    cam.CreateHorizontalApertureAttr(vertical * resolution[0] / resolution[1])
    cam.CreateFocalLengthAttr(vertical / (2 * np.tan(np.radians(vertical_fov_deg) / 2)))
    cam.CreateClippingRangeAttr(u.Gf.Vec2f(*clip))
    cam.CreateFStopAttr(0.0)  # pinhole: no depth of field
    prim = cam.GetPrim()
    prim.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
    e = exposure()
    prim.CreateAttribute("exposure:fStop", F).Set(e["fstop"])
    prim.CreateAttribute("exposure:iso", F).Set(e["iso"])
    prim.CreateAttribute("exposure:time", F).Set(e["time"])
    prim.CreateAttribute("exposure:responsivity", F).Set(1.0)
    cam.AddTransformOp().Set(u.matrix(np.eye(4)))
    return str(prim.GetPath())


def product(u, stage, name, camera_path, resolution):
    UsdRender, Sdf, B, F, I, U = u.UsdRender, u.Sdf, u.B, u.F, u.I, u.U
    p = UsdRender.Product.Define(stage, f"/Render/{name}")
    prim = p.GetPrim()
    for api in ("OmniRtxSettingsCommonAPI_1", "OmniRtxSettingsCommonAdvancedAPI_1", "OmniRtxSettingsPtAPI_1",
                "OmniRtxSettingsPtAdvancedAPI_1", "OmniRtxPostDofAPI_1", "OmniRtxDebugSettingsAPI_1"):
        prim.AddAppliedSchema(api)
    p.CreateCameraRel().SetTargets([camera_path])
    p.CreateResolutionAttr(u.Gf.Vec2i(*resolution))
    settings = {
        "omni:rtx:rendermode": (u.TOK, "Real-Time Path-Tracing"),
        "omni:rtx:rtpt:spp": (I, RTPT["spp"]),
        "omni:rtx:rtpt:maxBounces": (U, RTPT["bounces"]),
        "omni:rtx:rt:accumulation:enabled": (B, True),
        "omni:rtx:rt:accumulationLimit": (I, RTPT["accumulation"]),
        "omni:rtx:pt:denoising:enabled": (B, True),
        "omni:rtx:pt:denoising:optix:temporal": (B, False),
        "omni:rtx:rt:ecoMode:enabled": (B, False),
        "omni:rtx:autoExposure:enabled": (B, False),
        "omni:rtx:dlssnr:enabled": (B, False),
        "omni:rtx:dlss:frameGeneration": (B, False),
        "omni:rtx:post:dof:enabled": (B, False),
        "omni:rtx:post:dof:overrideEnabled": (B, False),
        "omni:rtx:waitForEvents": (Sdf.ValueTypeNames.TokenArray, ["AllLoadingFinished", "OnlyOnFirstRequest"]),
    }
    for key, (kind, value) in settings.items():
        prim.CreateAttribute(key, kind).Set(value)
    p.CreateOrderedVarsRel().SetTargets(["/Render/Vars/HdrColor", "/Render/Vars/depth"])
    return str(prim.GetPath())


def build_stage(world, folder, cpu=None):
    """Author `<folder>/stage.usdc` and `<folder>/bindings.json` for a procedural world."""
    u = _Usd()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cpu = cpu if cpu is not None else robot_model.compile_cpu(robot_model.robot_spec())
    stage = u.Usd.Stage.CreateNew(str(folder / "stage.usdc"))
    u.UsdGeom.SetStageUpAxis(stage, u.UsdGeom.Tokens.z)
    u.UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(u.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().customLayerData = {"task": world["task"], "seed": world["seed"], "split": world["split"]}
    looks = materials(u, stage, world)
    rig = robot(u, stage, cpu, looks)
    room(u, stage, world, looks)
    bodies = dynamic_bodies(u, stage, world, looks)
    lights(u, stage, world)
    u.UsdGeom.Scope.Define(stage, "/World/Cameras")
    u.UsdGeom.Scope.Define(stage, "/Render")
    u.UsdGeom.Scope.Define(stage, "/Render/Vars")
    for name, source in (("HdrColor", "HdrColor"), ("depth", "DistanceToImagePlaneSD")):
        u.UsdRender.Var.Define(stage, f"/Render/Vars/{name}").CreateSourceNameAttr(source)
    fov = {"spectator_main": 50., "spectator_aux": 50., "hero": 24.,
           **{name: spec[2] for name, spec in robot_model.CAMERAS.items()}}
    cameras = {}
    for name, resolution in RESOLUTION.items():
        cameras[name] = camera(u, stage, name, resolution, fov[name])
        product(u, stage, name, cameras[name], resolution)
    stage.GetRootLayer().Save()
    np.save(folder / "corrections.npy", rig["corrections"])
    meta = dict(links=rig["links"], drivers=rig["drivers"], bodies=bodies, cameras=cameras,
                vertical_fov_deg=fov, resolution={k: list(v) for k, v in RESOLUTION.items()},
                icp_rms_mm=rig["icp_rms_mm"], material_counts=rig["material_counts"])
    (folder / "bindings.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------- rendering (ovrtx)
class Renderer:
    """ovrtx renderer of a built stage, driven from a physics.Episode."""

    def __init__(self, folder):
        import ovrtx
        ovrtx.register_schema_paths()
        from ovrtx import PrimMode, Renderer as OvRenderer, RendererConfig, Semantic, TextureStreamingMode
        self.ovrtx, self.Semantic = ovrtx, Semantic
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "bindings.json").read_text())
        self.corrections = np.load(self.folder / "corrections.npy")
        config = RendererConfig(texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS, keep_system_alive=True,
                                suppress_deprecation_warnings=True, enable_pathtracing=True,
                                active_cuda_gpus=os.environ.get("G1_NEWTON_RENDER_GPU", "0"))
        t0 = time.time()
        self.r = OvRenderer(config)
        self.r.open_usd(str(self.folder / "stage.usdc"))
        self.load_s = time.time() - t0
        self.links = list(self.meta["links"])
        self.body_paths = list(self.meta["bodies"].values())
        self.body_names = list(self.meta["bodies"])
        self.cameras = dict(self.meta["cameras"])
        self.paths = self.links + self.body_paths + list(self.cameras.values())
        self.xform = self.r.bind_attribute(self.paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4,
                                           prim_mode=PrimMode.EXISTING_ONLY)
        self.r.write_attribute(self.paths, "omni:resetXformStack", np.ones(len(self.paths), dtype=np.bool_))
        self.camera_T = {name: np.eye(4) for name in self.cameras}
        self._driver_ids = None
        self._frames = 0

    def onboard_pose(self, episode, name):
        """Camera-to-world matrix of an onboard camera from the robot's forward kinematics."""
        d = episode.kinematics()
        cam = episode.cpu.camera(name).id
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = d.cam_xmat[cam].reshape(3, 3), d.cam_xpos[cam]  # MuJoCo cameras: -Z forward, +Y up
        return T

    def set_camera(self, name, T):
        self.camera_T[name] = np.asarray(T, float)

    def pose(self, episode):
        d = episode.kinematics()
        if self._driver_ids is None:
            self._driver_ids = np.array([episode.cpu.body(n).id for n in self.meta["drivers"]])
        T = np.tile(np.eye(4), (len(self._driver_ids), 1, 1))
        for k, b in enumerate(self._driver_ids):
            T[k, :3, :3] = d.xmat[b].reshape(3, 3)
        T[:, :3, 3] = d.xpos[self._driver_ids]
        links = T @ self.corrections
        q = episode.body_q()
        index = {**episode.objects, **episode.kinematic, **episode.props}
        bodies = np.tile(np.eye(4), (len(self.body_names), 1, 1))
        for k, name in enumerate(self.body_names):
            x, y, z, qx, qy, qz, qw = q[index[name]]
            bodies[k, :3, :3] = rotation([qw, qx, qy, qz])
            bodies[k, :3, 3] = (x, y, z)
        for name in ONBOARD:
            self.camera_T[name] = self.onboard_pose(episode, name)
        cams = np.array([self.camera_T[n] for n in self.cameras])
        world = np.concatenate([links, bodies, cams])
        self.xform.write(np.ascontiguousarray(world.transpose(0, 2, 1)))  # Gf: row vectors

    def render(self, product, steps=1, delta_time=1 / 50):
        """Step one product ``steps`` times (RTPT accumulates over steps of an unchanged frame), read back."""
        from ovrtx import Device
        path = f"/Render/{product}"
        t0 = time.time()
        for k in range(steps):
            out = self.r.step(render_products={path}, delta_time=delta_time if k == 0 else 0.0)
        frame = out[path].frames[-1]
        result = dict(steps=steps)
        for key, var in frame.render_vars.items():
            with var.map(device=Device.CPU) as mapped:
                result[key.split("/")[-1]] = np.from_dlpack(mapped).copy()
        result["seconds"] = time.time() - t0
        if "depth" in result and result["depth"].ndim == 3:
            result["depth"] = result["depth"][..., 0]
        return result

    def intrinsics(self, name):
        w, h = self.meta["resolution"][name]
        f = h / (2 * np.tan(np.radians(self.meta["vertical_fov_deg"][name]) / 2))
        return dict(width=w, height=h, fx=f, fy=f, cx=w / 2, cy=h / 2)

    def close(self):
        self.xform.unbind()
        self.r.destroy()
