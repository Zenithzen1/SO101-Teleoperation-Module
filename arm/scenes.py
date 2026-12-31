"""Demo scenes: the SO-101 twin plus loose objects you can grab and move.

    from arm.scenes import build_scene
    model, scene = build_scene("sort")

The scene is built in code (MjSpec) on top of config.SCENE_XML, so the upstream SO-101 files stay
untouched and the IK solver keeps using the plain arm model.

Why the gripper needs extra geometry
------------------------------------
MuJoCo collides meshes through their convex hulls. The fixed jaw is part of the
`wrist_roll_follower` mesh, whose hull is a solid wedge filling the space between the jaws, so
objects get pushed out instead of gripped. Fix (collision bitmasks):
    bit 1 (value 1) = arm <-> arm / floor (unchanged upstream behaviour)
    bit 2 (value 2) = objects
  - objects:                 contype 2, conaffinity 2 -> hit each other, the floor, and the arm
  - floor + arm geoms:       conaffinity |= 2         -> objects hit them
  - fixed-jaw mesh:          left at 1/1              -> objects ignore its bad hull
  - two box finger pads:     contype 2, conaffinity 2 -> the actual grasp surfaces
Elliptic friction cones + impratio 10 make held objects stop slipping out.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

import config

OBJ_BIT = 2

# Colours
RED, BLUE, GREEN = (0.85, 0.2, 0.2, 1), (0.2, 0.4, 0.9, 1), (0.25, 0.75, 0.3, 1)
YELLOW, ORANGE, PURPLE = (0.95, 0.8, 0.15, 1), (0.95, 0.5, 0.1, 1), (0.6, 0.3, 0.8, 1)
WOOD, WHITE = (0.75, 0.6, 0.42, 1), (0.92, 0.92, 0.92, 1)

OBJ_FRICTION = (1.5, 0.02, 0.002)   # sliding, torsional, rolling
PAD_FRICTION = (2.0, 0.05, 0.002)


@dataclass
class Obj:
    name: str
    shape: str                      # box | cylinder | sphere | capsule
    size: tuple                     # MuJoCo half-sizes (box: 3, cylinder/capsule: radius, half-length, sphere: r)
    pos: tuple                      # x, y (m); z is set so the object rests on the floor
    rgba: tuple
    mass: float = 0.03              # kg
    yaw: float = 0.0                # rad, about z, relative to facing the arm base (0 = a face points at
                                    # the base, so a straight-in approach lines the jaws up with it)
    lying: bool = False             # cylinder/capsule on its side (axis along y before yaw)


@dataclass
class Static:
    """A fixed piece of furniture (bin walls, target pads). Visual-only if collide=False."""
    name: str
    size: tuple                     # box half-sizes
    pos: tuple                      # x, y, z of the box centre
    rgba: tuple
    collide: bool = True


@dataclass
class Scene:
    name: str
    description: str
    objects: list[Obj]
    statics: list[Static] = field(default_factory=list)
    status: callable = None         # status(scene, data) -> short string for the HUD
    plan: list = field(default_factory=list)   # autopilot solution: [(object, destination centre xyz)]


# --------------------------------------------------------------------------- helpers
def _resting_z(o: Obj) -> float:
    if o.shape == "box":
        return o.size[2]
    if o.shape == "sphere":
        return o.size[0]
    if o.shape in ("cylinder", "capsule"):
        if o.lying:
            return o.size[0]
        return o.size[1] + (o.size[0] if o.shape == "capsule" else 0.0)
    raise ValueError(o.shape)


def _bin(name, cx, cy, inner=(0.11, 0.11), wall_h=0.025, t=0.004, rgba=WOOD) -> list[Static]:
    """Open tray: floor plate (visual) + 4 walls."""
    hx, hy = inner[0] / 2, inner[1] / 2
    h = wall_h / 2
    return [
        Static(f"{name}_floor", (hx, hy, 0.001), (cx, cy, 0.001), rgba[:3] + (0.6,), collide=False),
        Static(f"{name}_wN", (hx + t, t, h), (cx, cy + hy + t, h), rgba),
        Static(f"{name}_wS", (hx + t, t, h), (cx, cy - hy - t, h), rgba),
        Static(f"{name}_wE", (t, hy, h), (cx + hx + t, cy, h), rgba),
        Static(f"{name}_wW", (t, hy, h), (cx - hx - t, cy, h), rgba),
    ]


def _pos(data, name):
    return data.body(name).xpos


def _in_box(p, cx, cy, hx, hy):
    return abs(p[0] - cx) < hx and abs(p[1] - cy) < hy


# --------------------------------------------------------------------------- scenes
def _blocks() -> Scene:
    c = 0.015  # 3 cm cubes
    objs = [
        Obj("red_cube", "box", (c, c, c), (0.20, -0.10), RED, yaw=0.15),
        Obj("blue_cube", "box", (c, c, c), (0.25, -0.03), BLUE, yaw=-0.1),
        Obj("green_cube", "box", (c, c, c), (0.18, 0.05), GREEN, yaw=0.2),
        Obj("yellow_cube", "box", (c, c, c), (0.27, 0.10), YELLOW),
        Obj("orange_cube", "box", (c, c, c), (0.14, -0.17), ORANGE, yaw=0.25),
    ]

    def status(scene, data):
        top = max(_pos(data, o.name)[2] + c for o in scene.objects)
        return f"tallest stack: {round(top / (2 * c))}/{len(scene.objects)} cubes"
    tower = (0.22, -0.02)
    plan = [(n, (*tower, c + 2 * c * i)) for i, n in enumerate(("blue_cube", "yellow_cube", "green_cube"))]
    return Scene("blocks", "5 coloured 3 cm cubes: free play, pick and place, stacking", objs,
                 status=status, plan=plan)


def _stack() -> Scene:
    objs = [
        Obj("big_block", "box", (0.02, 0.02, 0.02), (0.20, -0.12), RED, mass=0.05),
        Obj("mid_block", "box", (0.016, 0.016, 0.016), (0.26, -0.04), BLUE, yaw=0.15),
        Obj("small_block", "box", (0.0125, 0.0125, 0.0125), (0.18, 0.12), GREEN, yaw=-0.1),
    ]
    target = (0.24, 0.08)
    statics = [Static("target_pad", (0.03, 0.03, 0.0005), (*target, 0.0005), (1, 1, 1, 0.5), collide=False)]

    def status(scene, data):
        on_pad = [o.name for o in scene.objects if _in_box(_pos(data, o.name), *target, 0.035, 0.035)]
        h = max((_pos(data, n)[2] + o.size[2] for o in scene.objects for n in [o.name] if n in on_pad), default=0)
        return f"tower on white pad: {len(on_pad)}/3 blocks, {100 * h:.1f} cm tall"
    plan, z = [], 0.0
    for o in objs:
        plan.append((o.name, (*target, z + o.size[2])))
        z += 2 * o.size[2]
    return Scene("stack", "3 blocks (4 / 3.2 / 2.5 cm): build a tower on the white pad", objs, statics, status, plan)


def _sort() -> Scene:
    c = 0.0125  # 2.5 cm cubes
    objs = [
        Obj("red_1", "box", (c, c, c), (0.18, -0.06), RED, yaw=0.1),
        Obj("red_2", "box", (c, c, c), (0.24, 0.03), RED, yaw=-0.15),
        Obj("red_3", "box", (c, c, c), (0.29, -0.04), RED, yaw=0.2),
        Obj("blue_1", "box", (c, c, c), (0.21, 0.00), BLUE, yaw=0.0),
        Obj("blue_2", "box", (c, c, c), (0.26, -0.08), BLUE, yaw=-0.1),
        Obj("blue_3", "box", (c, c, c), (0.17, 0.05), BLUE, yaw=0.15),
    ]
    red_bin, blue_bin = (0.15, -0.21), (0.15, 0.21)     # robot's right / left
    statics = _bin("red_bin", *red_bin, rgba=(0.7, 0.25, 0.25, 1)) + _bin("blue_bin", *blue_bin, rgba=(0.25, 0.35, 0.7, 1))

    def status(scene, data):
        ok = sum(_in_box(_pos(data, o.name), *(red_bin if o.name.startswith("red") else blue_bin), 0.055, 0.055)
                 for o in scene.objects)
        return f"sorted: {ok}/6  (red -> red bin, blue -> blue bin)"
    spots = [(-0.015, 0.0), (0.02, -0.015), (0.02, 0.02)]
    plan = [(o.name, (b[0] + spots[i % 3][0], b[1] + spots[i % 3][1], c))
            for i, o in enumerate(objs) for b in [red_bin if o.name.startswith("red") else blue_bin]]
    return Scene("sort", "3 red + 3 blue 2.5 cm cubes: sort them into the matching bins", objs, statics, status, plan)


def _shapes() -> Scene:
    objs = [
        Obj("cube", "box", (0.015, 0.015, 0.015), (0.16, -0.04), RED),
        Obj("can", "cylinder", (0.016, 0.025), (0.25, -0.04), WHITE, mass=0.04),
        Obj("ball", "sphere", (0.017,), (0.21, 0.04), ORANGE, mass=0.02),
        Obj("bar", "box", (0.012, 0.035, 0.012), (0.28, 0.08), PURPLE, yaw=0.1, mass=0.04),
        Obj("pill", "capsule", (0.012, 0.02), (0.16, 0.12), GREEN, lying=True, yaw=0.1),
    ]
    box = (0.25, -0.18)
    statics = _bin("box", *box, inner=(0.12, 0.12), wall_h=0.03, rgba=(0.5, 0.5, 0.55, 1))

    def status(scene, data):
        n = sum(_in_box(p, *box, 0.06, 0.06) and p[2] < 0.05 for o in scene.objects for p in [_pos(data, o.name)])
        return f"in the grey box: {n}/{len(scene.objects)}"
    spots = {"cube": (-0.03, -0.03), "can": (0.03, -0.03), "bar": (0.0, 0.03), "pill": (-0.03, 0.0), "ball": (0.03, 0.02)}
    plan = [(n, (box[0] + dx, box[1] + dy, 0.05)) for n, (dx, dy) in spots.items()]   # dropped from above the walls
    return Scene("shapes", "cube, can, ball, bar, capsule + a grey box to drop them in", objs, statics, status, plan)


SCENES = {f().name: f for f in (_blocks, _stack, _sort, _shapes)}


def get_scene(name: str) -> Scene:
    if name not in SCENES:
        raise ValueError(f"unknown scene {name!r}; choose from {', '.join(SCENES)}")
    return SCENES[name]()


# --------------------------------------------------------------------------- building
def _pad_poses():
    """Finger-pad boxes, defined in the gripper-site frame (x = toward the tips, z = closing axis)
    at gripper angle 0, converted into the frames of the two jaw bodies.

    From the jaw meshes: fixed-jaw inner face at site z ~ -0.002, moving-jaw inner face at z ~ +0.017
    (gap ~1.9 cm at command 0; the gripper can close a further ~1.4 cm to its -0.17 rad limit).
    """
    m = mujoco.MjModel.from_xml_path(str(config.SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)   # qpos0 = all joints 0
    Rs, ps = d.site(config.EE_SITE).xmat.reshape(3, 3), d.site(config.EE_SITE).xpos
    pads = {  # body: (centre in site frame, half-sizes in site frame)
        "gripper": ((-0.024, 0.0, -0.0065), (0.024, 0.009, 0.0045)),
        "moving_jaw_so101_v1": ((-0.024, 0.0, 0.021), (0.024, 0.009, 0.0035)),
    }
    out = {}
    for body, (c, half) in pads.items():
        Rb, pb = d.body(body).xmat.reshape(3, 3), d.body(body).xpos
        pos = Rb.T @ (ps + Rs @ np.array(c) - pb)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (Rb.T @ Rs).flatten())
        out[body] = (pos, quat, half)
    return out


def build_scene(name: str) -> tuple[mujoco.MjModel, Scene]:
    scene = get_scene(name)
    spec = mujoco.MjSpec.from_file(str(config.SCENE_XML))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3

    # Collision bits (see module docstring)
    fixed_jaw_mesh = "wrist_roll_follower_so101_v1"
    for g in spec.geoms:
        if g.name == "floor":
            g.conaffinity |= OBJ_BIT
        elif g.contype != 0 or g.conaffinity != 0:          # arm collision geom
            if not (g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname == fixed_jaw_mesh):
                g.conaffinity |= OBJ_BIT

    for body, (pos, quat, half) in _pad_poses().items():
        spec.body(body).add_geom(
            name=f"pad_{'fixed' if body == 'gripper' else 'moving'}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half, pos=pos, quat=quat, contype=OBJ_BIT, conaffinity=OBJ_BIT, condim=4,
            friction=PAD_FRICTION, mass=0.001, group=3, rgba=(0.2, 0.9, 0.9, 0.5))

    for s in scene.statics:
        spec.worldbody.add_geom(
            name=s.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=s.size, pos=s.pos, rgba=s.rgba,
            contype=OBJ_BIT if s.collide else 0, conaffinity=OBJ_BIT if s.collide else 0, friction=OBJ_FRICTION)

    for o in scene.objects:
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), np.arctan2(o.pos[1], o.pos[0]) + o.yaw)
        b = spec.worldbody.add_body(name=o.name, pos=(*o.pos, _resting_z(o) + 0.0005), quat=quat)
        b.add_freejoint(name=f"{o.name}_free")
        gquat = (0.7071068, 0.7071068, 0.0, 0.0) if o.lying else (1.0, 0.0, 0.0, 0.0)  # axis z -> y
        size = list(o.size) + [0.0] * (3 - len(o.size))
        b.add_geom(name=f"{o.name}_geom", type=getattr(mujoco.mjtGeom, f"mjGEOM_{o.shape.upper()}"),
                   size=size, quat=gquat, rgba=o.rgba, mass=o.mass, friction=OBJ_FRICTION, condim=4,
                   contype=OBJ_BIT, conaffinity=OBJ_BIT)

    return spec.compile(), scene
