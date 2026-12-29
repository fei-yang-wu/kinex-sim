"""ovrtx 0.6 Real-Time Path-Tracing of a vega_wuji episode.

``build_stage(clip, folder, episode)`` authors one OpenUSD stage per scene: the
robot assembly (``vega1u_wuji2_selfcollide.usda``, referenced as published) at
/World/Robot, the clip's scene USD at /World/Scene, an office floor and wall,
tabletop slabs carrying the candidate vMaterials 2 surfaces, the distractor
pool, lights, cameras and render products. ``Renderer`` moves every robot
link, scene body, tabletop slab and distractor from the episode's body poses
(absolute world matrices with ``omni:resetXformStack``), so a seeded layout
(object offsets, distractors, the tabletop material) needs no new stage.

Cameras. ``camera_head`` is the ZED left camera of the head (its optical frame
is the ``zed_left_camera`` link: x right, y down, z forward), pitched down
``HEAD_PITCH_DEG`` about its x axis: in this assembly the head joints are fixed
at zero, which would leave the near table out of view; on hardware the head
pitch joint sets it. ``camera_chest`` is a fixed chest camera on
``torso_flip_link``. Both poses come from the robot's forward kinematics.
Spectator views (``spectator_main``, ``macro_left``, ``macro_right``, ``overview``) are
SIMULATION-ONLY stills for people.

Every product: "Real-Time Path-Tracing", DLSS-NR off, frame generation off,
depth of field off, auto exposure off. Depth is ``DistanceToImagePlaneSD`` of
the same render product as the colour: registered by construction (checked
by ``registration_error``). Display images use AgX: Blender's OCIO AgX
(``agx.py``) for stills, the numpy approximation ``agx_display`` for streams.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")

from . import assets, layout, physics  # noqa: E402

BLENDER_PYTHON = Path(os.environ.get(
    "VEGA_WUJI_BLENDER_PYTHON", "/home/fwu91/.local/opt/blender-4.2.3-linux-x64/4.2/python/bin/python3.11"))
GATE_MM = (36.0, 20.25)
EV100, SHUTTER_S, FSTOP = 7.0, 1 / 50, 4.0
RTPT = dict(spp=4, bounces=6, accumulation=256)
HEAD_PITCH_DEG = 42.0
OPTICAL_TO_USD = np.diag([1., -1., -1., 1.])     # optical (z forward, y down) -> USD camera (-z forward, y up)
# Onboard cameras: resolution, vertical field of view (deg).
ONBOARD = {"camera_head": ((640, 360), 68.0), "camera_chest": ((424, 240), 78.0)}
SPECTATORS = {"spectator_main": ((1280, 720), 45.0), "overview": ((1280, 720), 50.0),
              "macro_left": ((1280, 960), 28.0), "macro_right": ((1280, 960), 28.0)}
RESOLUTION = {**{k: v[0] for k, v in ONBOARD.items()}, **{k: v[0] for k, v in SPECTATORS.items()}}
FOV = {**{k: v[1] for k, v in ONBOARD.items()}, **{k: v[1] for k, v in SPECTATORS.items()}}
# Chest camera in torso_flip_link's frame (+x the robot's left, -y forward, +z up): 11 cm in front of the
# link origin, 18 cm above it, looking forward and 55 deg down.
CHEST_MOUNT = dict(position=(0.0, -0.11, 0.18), pitch_deg=55.0)
V = "vMaterials_2"
# Tabletop surfaces: the development split uses the first two, the unseen split the others.
TABLETOPS = (("Wood/Wood_Tiles_Walnut.mdl", "Wood_Tiles_Walnut"), ("Wood/Wood_Tiles_Beech.mdl", "Wood_Tiles_Beech"),
             ("Wood/Wood_Tiles_Poplar.mdl", "Wood_Tiles_Poplar"), ("Stone/Granite_Polished.mdl", "Granite_Polished"),
             ("Wood/Laminate_Oak.mdl", "Laminate_Oak"), ("Stone/Terrazzo.mdl", "Terrazzo_Dry_Matt"))
DEV_TABLETOPS, UNSEEN_TABLETOPS = (0, 1), (2, 3, 4, 5)
TABLE_XY = ((-0.123, 0.591), (-0.889, 0.364))       # the scene's table top extent (env frame)
PARKED = np.array([0., 60., -20.])


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def look_at(eye, target, up=(0, 0, 1)):
    """Camera-to-world matrix of a USD camera (-Z forward, +Y up)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, np.cross(right, forward), -forward, eye
    return T


def pose_matrix(p, q_xyzw):
    T = np.eye(4)
    T[:3, :3] = physics.rot_xyzw(q_xyzw)
    T[:3, 3] = p
    return T


def _rx(deg):
    a = np.radians(deg)
    T = np.eye(4)
    T[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def head_optical(link_T):
    """Optical frame (4x4, world) of the head camera from the zed_left_camera link pose."""
    return link_T @ _rx(-HEAD_PITCH_DEG)     # x right: a negative turn about x tilts z (forward) down


def chest_optical(link_T):
    """Optical frame of the chest camera from the torso_flip_link pose (x right, y down, z forward).

    torso_flip_link: +x is the robot's left, -y its forward, +z up (the robot faces world -x)."""
    m = CHEST_MOUNT
    a = np.radians(m["pitch_deg"])
    z = np.array([0., -np.cos(a), -np.sin(a)])      # forward and down
    x = np.array([-1., 0., 0.])                      # image right = the robot's right
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, m["position"]
    return link_T @ T


def exposure():
    return dict(fstop=FSTOP, time=SHUTTER_S, iso=float(100 * FSTOP ** 2 / (SHUTTER_S * 2 ** EV100)))


# ---------------------------------------------------------------- AgX (numpy), as g1_newton.render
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


def agx_still(hdr, png, look="None"):
    """Blender OCIO AgX for a still (``agx.py`` in Blender's Python)."""
    png = Path(png)
    staged = png.with_suffix(".hdr.npz")
    np.savez(staged, hdr=np.asarray(hdr, np.float32))
    cmd = [str(BLENDER_PYTHON), str(Path(__file__).with_name("agx.py")), str(staged), str(png), "--look", look]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, env={"PATH": os.environ.get("PATH", "")})
    staged.unlink(missing_ok=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- geometry helpers
def rounded_box(half, radius, n=8):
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
                    d = q - clamp
                    d /= np.linalg.norm(d)
                    p = clamp + radius * d
                    points.append(p)
                    normals.append(d)
                    uvs.append((p[u_axis], p[v_axis]))
            for i in range(k - 1):
                for j in range(k - 1):
                    counts.append(4)
                    indices.extend([base + i * k + j, base + (i + 1) * k + j, base + (i + 1) * k + j + 1,
                                    base + i * k + j + 1])
    return np.array(points), np.array(normals), np.array(uvs), counts, indices


def lathe(radius, half_height, fillet, n=48, rings=6):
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


class _Usd:
    def __init__(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade, Vt
        self.Gf, self.Sdf, self.Usd, self.UsdGeom, self.UsdLux = Gf, Sdf, Usd, UsdGeom, UsdLux
        self.UsdRender, self.UsdShade, self.Vt = UsdRender, UsdShade, Vt
        T = Sdf.ValueTypeNames
        self.C3, self.F, self.B, self.I, self.U, self.TOK = T.Color3f, T.Float, T.Bool, T.Int, T.UInt, T.Token

    def matrix(self, T):
        return self.Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())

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

    def surface(self, stage, path, color, roughness=.45, metalness=0., coat=.1):
        C3, F = self.C3, self.F
        inputs = {"diffuse_reflection_color": (C3, self.Gf.Vec3f(*map(float, color))),
                  "diffuse_reflection_roughness": (F, .3), "metalness": (F, float(metalness)),
                  "specular_reflection_roughness": (F, float(roughness)), "specular_reflection_ior": (F, 1.5),
                  "coat_weight": (F, float(coat)), "coat_roughness": (F, .35)}
        return self.shader_material(stage, path, "OmniSurface.mdl", "OmniSurface", inputs)

    def vmaterial(self, stage, path, module, identifier):
        return self.shader_material(stage, path, str(assets.VMATERIALS / module), identifier, {})

    def bind(self, prim, material, strong=False):
        api = self.UsdShade.MaterialBindingAPI.Apply(prim)
        strength = self.UsdShade.Tokens.strongerThanDescendants if strong else self.UsdShade.Tokens.fallbackStrength
        api.Bind(material, strength)

    def mesh(self, stage, path, points, normals, counts, indices, uv=None):
        UsdGeom, Vt, Gf = self.UsdGeom, self.Vt, self.Gf
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray(list(map(int, counts))))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, indices))))
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if uv is not None:
            st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", self.Sdf.ValueTypeNames.TexCoord2fArray,
                                                      UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
        lo, hi = np.min(points, 0), np.max(points, 0)
        m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        return m


def _stage_path(label):
    """Render-stage path of a Newton body label."""
    if label.startswith(physics.ROBOT_PREFIX + "/"):
        return "/World/Robot" + label[len(physics.ROBOT_PREFIX):]
    if label.startswith("/Scene/"):
        return "/World/Scene" + label[len("/Scene"):]
    if label.startswith("/Pool/"):
        return "/World" + label
    return None


def _camera(u, stage, name, resolution, fov):
    UsdGeom, F = u.UsdGeom, u.F
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    vertical = GATE_MM[1]
    cam.CreateVerticalApertureAttr(vertical)
    cam.CreateHorizontalApertureAttr(vertical * resolution[0] / resolution[1])
    cam.CreateFocalLengthAttr(vertical / (2 * np.tan(np.radians(fov) / 2)))
    cam.CreateClippingRangeAttr(u.Gf.Vec2f(.02, 40.))
    cam.CreateFStopAttr(0.0)
    prim = cam.GetPrim()
    prim.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
    e = exposure()
    prim.CreateAttribute("exposure:fStop", F).Set(e["fstop"])
    prim.CreateAttribute("exposure:iso", F).Set(e["iso"])
    prim.CreateAttribute("exposure:time", F).Set(e["time"])
    prim.CreateAttribute("exposure:responsivity", F).Set(1.0)
    cam.AddTransformOp().Set(u.matrix(np.eye(4)))
    return str(prim.GetPath())


def _product(u, stage, name, camera_path, resolution):
    UsdRender, Sdf, B, I, U = u.UsdRender, u.Sdf, u.B, u.I, u.U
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


def build_stage(clip, folder, episode):
    """Author ``<folder>/stage.usda`` and ``<folder>/bindings.json`` for one scene."""
    u = _Usd()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stage = u.Usd.Stage.CreateNew(str(folder / "stage.usda"))
    u.UsdGeom.SetStageUpAxis(stage, u.UsdGeom.Tokens.z)
    u.UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = u.UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    stage.GetRootLayer().customLayerData = {"clip": clip}
    robot = stage.DefinePrim("/World/Robot", "Xform")
    robot.GetReferences().AddReference(str(assets.robot_usd()))
    scene = stage.DefinePrim("/World/Scene", "Xform")
    scene.GetReferences().AddReference(str(assets.scene_usd(clip)))
    looks = "/World/Looks"
    u.UsdGeom.Scope.Define(stage, looks)
    floor = u.vmaterial(stage, f"{looks}/Floor", "Concrete/Concrete_Polished.mdl", "Concrete_Polished_Matte")
    wall = u.vmaterial(stage, f"{looks}/Wall", "Plaster/Plaster_Wall.mdl", "Plaster_Wall")
    support = u.surface(stage, f"{looks}/TableFrame", (.05, .05, .055), roughness=.4, metalness=.6)
    # Room (render only): floor, two walls behind the desk.
    u.UsdGeom.Scope.Define(stage, "/World/Room")
    for name, pos, half, look in (("floor", (0.2, -0.2, -.025), (3.5, 3.5, .025), floor),
                                  ("wall_back", (-1.6, -0.2, 1.5), (.05, 3.5, 1.5), wall),
                                  ("wall_side", (0.2, -2.6, 1.5), (3.5, .05, 1.5), wall)):
        pts, nrm, uv, cnt, idx = rounded_box(half, .01)
        m = u.mesh(stage, f"/World/Room/{name}", pts + pos, nrm, cnt, idx, uv + np.asarray(pos)[:2])
        u.bind(m.GetPrim(), look)
    # The scene's table cube and support keep their geometry; give them a dark frame finish.
    for path in ("/World/Scene/Stage/Table", "/World/Scene/Stage/Support"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            u.bind(prim, support, strong=True)
    # Tabletop slabs (moved into place by the renderer; the unused ones are parked).
    (x0, x1), (y0, y1) = TABLE_XY
    half = ((x1 - x0) / 2, (y1 - y0) / 2, .0015)
    u.UsdGeom.Scope.Define(stage, "/World/Tabletops")
    tops = []
    for k, (module, ident) in enumerate(TABLETOPS):
        pts, nrm, uv, cnt, idx = rounded_box(half, .0012)
        path = f"/World/Tabletops/top_{k}"
        m = u.mesh(stage, path, pts, nrm, cnt, idx, uv)
        u.bind(m.GetPrim(), u.vmaterial(stage, f"{looks}/Tabletop{k}", module, ident))
        tops.append(path)
    # Scene object finishes: an OmniSurface from each visual mesh's display colour.
    k = 0
    for prim in list(u.Usd.PrimRange(stage.GetPrimAtPath("/World/Scene"))):
        if prim.GetTypeName() == "Mesh" and "/collision" not in str(prim.GetPath()):
            attr = prim.GetAttribute("primvars:displayColor")
            color = attr.Get() if attr and attr.HasValue() else None
            if color is not None and len(color):
                c = np.clip(np.asarray(color[0], float), 0, 1)
                u.bind(prim, u.surface(stage, f"{looks}/Obj{k}", tuple(c * .85), roughness=.35, coat=.2))
                k += 1
    # Distractor pool.
    palette = ((.62, .09, .07), (.06, .22, .55), (.85, .62, .08), (.12, .45, .2))
    pool = []
    for i, item in enumerate(episode.pool):
        path = f"/World/Pool/{item['name']}"
        if item["kind"] == "box":
            pts, nrm, uv, cnt, idx = rounded_box(item["half"], .003)
        else:
            pts, nrm, uv, cnt, idx = lathe(item["half"][0], item["half"][2], .003)
        xf = u.UsdGeom.Xform.Define(stage, path)
        m = u.mesh(stage, path + "/mesh", pts, nrm, cnt, idx, uv)
        u.bind(m.GetPrim(), u.surface(stage, f"{looks}/Pool{i}", srgb_to_linear(palette[i % len(palette)]),
                                      roughness=.4, coat=.25))
        pool.append(str(xf.GetPrim().GetPath()))
    # Lights: four ceiling panels over the desk and a soft dome.
    u.UsdGeom.Scope.Define(stage, "/World/Lights")
    for i, (x, y) in enumerate(((-0.4, -0.9), (-0.4, 0.5), (1.0, -0.9), (1.0, 0.5))):
        panel = u.UsdLux.RectLight.Define(stage, f"/World/Lights/Panel_{i}")
        panel.CreateWidthAttr(1.2)
        panel.CreateHeightAttr(.6)
        panel.CreateIntensityAttr(3400.)
        panel.CreateEnableColorTemperatureAttr(True)
        panel.CreateColorTemperatureAttr(5000.)
        T = np.eye(4)
        T[:3, 3] = (x, y, 2.8)
        u.UsdGeom.Xformable(panel).AddTransformOp().Set(u.matrix(T))
    dome = u.UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(120.)
    # Cameras and products.
    u.UsdGeom.Scope.Define(stage, "/World/Cameras")
    u.UsdGeom.Scope.Define(stage, "/Render")
    u.UsdGeom.Scope.Define(stage, "/Render/Vars")
    for name, source in (("HdrColor", "HdrColor"), ("depth", "DistanceToImagePlaneSD")):
        u.UsdRender.Var.Define(stage, f"/Render/Vars/{name}").CreateSourceNameAttr(source)
    cameras = {}
    for name, res in RESOLUTION.items():
        cameras[name] = _camera(u, stage, name, res, FOV[name])
        _product(u, stage, name, cameras[name], res)
    # Bodies the renderer drives: every Newton body with a prim in the stage.
    bodies = {}
    for i, label in enumerate(episode.body_names):
        path = _stage_path(label)
        if path is not None and stage.GetPrimAtPath(path).IsValid() and not label.startswith("/Pool/"):
            bodies[path] = i
    for item, path in zip(episode.pool, pool):
        bodies[path] = item["body"]
    stage.GetRootLayer().Save()
    meta = dict(clip=clip, bodies=bodies, tabletops=tops, cameras=cameras,
                resolution={k: list(v) for k, v in RESOLUTION.items()}, fov=FOV)
    (folder / "bindings.json").write_text(json.dumps(meta, indent=1))
    return meta


class Renderer:
    """ovrtx renderer of a built stage, driven from a physics.Episode."""

    def __init__(self, folder):
        import ovrtx
        ovrtx.register_schema_paths()
        from ovrtx import PrimMode, Renderer as OvRenderer, RendererConfig, Semantic, TextureStreamingMode
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "bindings.json").read_text())
        config = RendererConfig(texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS, keep_system_alive=True,
                                suppress_deprecation_warnings=True, enable_pathtracing=True,
                                active_cuda_gpus=os.environ.get("VEGA_WUJI_RENDER_GPU", "0"))
        t0 = time.time()
        self.r = OvRenderer(config)
        self.r.open_usd(str(self.folder / "stage.usda"))
        self.load_s = time.time() - t0
        self.body_paths = list(self.meta["bodies"])
        self.body_index = np.array(list(self.meta["bodies"].values()))
        self.tops = list(self.meta["tabletops"])
        self.cameras = dict(self.meta["cameras"])
        self.paths = self.body_paths + self.tops + list(self.cameras.values())
        self.xform = self.r.bind_attribute(self.paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4,
                                           prim_mode=PrimMode.EXISTING_ONLY)
        self.r.write_attribute(self.paths, "omni:resetXformStack", np.ones(len(self.paths), dtype=np.bool_))
        self.camera_T = {name: np.eye(4) for name in self.cameras}
        self.tabletop = 0

    def set_camera(self, name, T):
        """A spectator camera's camera-to-world matrix (USD convention)."""
        self.camera_T[name] = np.asarray(T, float)

    def pose(self, episode, optical):
        """Write every driven prim's world matrix; ``optical`` {camera: 4x4 optical frame} of the onboard
        cameras (from forward kinematics)."""
        q = episode.body_q()[self.body_index]
        T = np.tile(np.eye(4), (len(q), 1, 1))
        for k, row in enumerate(q):
            T[k, :3, :3] = physics.rot_xyzw(row[3:7])
            T[k, :3, 3] = row[:3]
        (x0, x1), (y0, y1) = TABLE_XY
        tops = np.tile(np.eye(4), (len(self.tops), 1, 1))
        for k in range(len(self.tops)):
            tops[k, :3, 3] = ((x0 + x1) / 2, (y0 + y1) / 2, layout.TABLE_TOP_Z + .0012) if k == self.tabletop \
                else PARKED + [0, 0, -k]
        for name, Topt in optical.items():
            self.camera_T[name] = Topt @ OPTICAL_TO_USD
        cams = np.array([self.camera_T[n] for n in self.cameras])
        world = np.concatenate([T, tops, cams])
        self.xform.write(np.ascontiguousarray(world.transpose(0, 2, 1)))

    def render(self, product, steps=1, delta_time=1 / 50):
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

    def close(self):
        self.xform.unbind()
        self.r.destroy()


def intrinsics(name):
    """(width, height, fx, fy, cx, cy) of a camera; cx, cy at the pixel-index centre (ovrtx samples u + 0.5)."""
    w, h = RESOLUTION[name]
    f = float(.5 * h / np.tan(np.radians(FOV[name]) / 2))
    return w, h, f, f, (w - 1) / 2., (h - 1) / 2.


def backproject(depth, camera, T_optical):
    """World points (H, W, 3) of a depth image (distance to the image plane) and the optical frame."""
    w, h, fx, fy, cx, cy = intrinsics(camera)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    pts = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1)
    return pts @ T_optical[:3, :3].T + T_optical[:3, 3]


def project(points, camera, T_optical):
    """Pixel coordinates (u, v) and depth of world points in a camera."""
    w, h, fx, fy, cx, cy = intrinsics(camera)
    Tinv = np.linalg.inv(T_optical)
    p = np.asarray(points, float) @ Tinv[:3, :3].T + Tinv[:3, 3]
    return np.stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy], 1), p[:, 2]
