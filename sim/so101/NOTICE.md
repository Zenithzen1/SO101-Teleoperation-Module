# SO-101 MuJoCo model

These files are copied unmodified from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100),
directory `Simulation/SO101/`, commit `141aea7bcac2744d92998e30268c413202a56f96`:

- `scene.xml`, `so101_new_calib.xml`
- the STL meshes in `assets/` that `so101_new_calib.xml` references

They are licensed under the Apache License 2.0 (`LICENSE` in this directory). Only the files needed for the
simulation are included; the full model (old calibration, URDFs, leader arm, CAD) is in the upstream repository.

The demo scenes in `arm/scenes.py` add objects and finger pads to this model in code at load time; the files
here are never changed.
