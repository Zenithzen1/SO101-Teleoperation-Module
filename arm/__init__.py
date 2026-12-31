from .base import Arm, MultiArm


def make_arm(kind: str, render: bool = True, port: str | None = None, scene: str | None = None) -> Arm:
    """Factory: 'sim', 'real', or 'both' (real arm + twin mirroring the same commands).

    scene: demo scene name (arm/scenes.py) loaded into the twin; ignored by the real arm."""
    if kind == "sim":
        from .sim_arm import SimArm
        return SimArm(render=render, scene=scene)
    if kind == "real":
        from .real_arm import RealArm
        return RealArm(port=port)
    if kind == "both":
        from .real_arm import RealArm
        from .sim_arm import SimArm
        return MultiArm(primary=RealArm(port=port), mirrors=[SimArm(render=render, scene=scene)])
    raise ValueError(f"unknown arm kind: {kind!r}")


__all__ = ["Arm", "MultiArm", "make_arm"]
