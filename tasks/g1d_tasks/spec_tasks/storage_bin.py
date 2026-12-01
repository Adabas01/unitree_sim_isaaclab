"""An open-fronted storage bin with a rim (the green box of the conveyor task, a ProfiPlus Box 3), as one rigid body
with a compound collider of boxes.

Modelled from the author's photos of the real box and its datasheet sizes (2026-11-26), not from CAD data:
  - thin side and back walls, standing in from the outer size by the rim's overhang;
  - along the top of the side and back walls a rim that sticks out: on the real box a ledge with a raised lip, which
    is what the gripper closes on (in the conveyor recordings the pads stop 9.4 mm apart). Here the rim is a solid
    band of that width, so a gripper from above feels the same thickness; the lip above the ledge is not modelled;
  - the side walls come down towards the open front in two steps (the real ones in a curve) to a low front wall.
The real box also narrows towards its floor; this one has upright walls.

Since 2026-11-30 a second rim, drawn by the author from the real box: ledge_bin_parts (shape key `lip`).
"""
from pathlib import Path


def ledge_bin_parts(size, wall=0.003, wall_centre=0.0085, ledge_z=0.115, ledge=0.003, lip=0.0015, lip_bottom=0.1145,
                    front_height=0.045, full_fraction=0.88, base_closed=1.0):
    """The rim as the author drew it from the real box (2026-11-30, master-thesis eval/sim2real/conveyor_20261127/
    box_drawing.json; all lengths in metres, heights above the box's underside):
      - the side and back walls, `wall` thick, their middle `wall_centre` in from the box's outermost edge, reach up to
        `ledge_z`;
      - there a ledge, `ledge` thick, runs out to the outermost edge;
      - on the outermost edge a thin lip, `lip` thick, stands up from `lip_bottom` to the box's full height;
      - "the same is reversed on the bottom": the floor lies as high above the underside as the ledge lies below the
        top, and a lip of the same size runs down from it along the outermost edge. The author on the first picture
        of this model: "the base is like filled". With `base_closed` (default) the underside is closed by a plate of
        the lip's thickness, so the base looks filled and the box stands flat; it is hollow inside, so that the
        box's mass (spread evenly over the plastic's volume) does not gather in the base.
    A gripper from above has its inner pad on the wall's inner face, below the ledge, and its outer pad on the lip,
    above the ledge: the two pads do not press at the same height, and the box can turn between them.
    The side walls come down towards the open front in two steps to a low front wall, as in storage_bin_parts (the
    author has not drawn the side view)."""
    L, W, H = (float(v) for v in size)
    z = lambda h: -H / 2 + h                                   # height above the underside -> box frame
    floor_z = H - ledge_z                                      # the mirrored ledge: the floor's middle
    lip_h = H - lip_bottom                                     # height of the lips
    yw, xb = W / 2 - wall_centre, -L / 2 + wall_centre         # middles of the side walls and of the back wall
    x1 = -L / 2 + full_fraction * L
    x2 = x1 + (L / 2 - x1) / 2
    wall_h = ledge_z - floor_z
    parts = {"floor": ((0, 0, z(floor_z)), (L, W, ledge)),
             "back": ((xb, 0, z(floor_z + wall_h / 2)), (wall, 2 * yw, wall_h)),
             "back_ledge": ((-L / 2 + (wall_centre + wall / 2) / 2, 0, z(ledge_z)), (wall_centre + wall / 2, W, ledge)),
             "back_lip": ((-L / 2 + lip / 2, 0, z(lip_bottom + lip_h / 2)), (lip, W, lip_h)),
             "back_foot": ((-L / 2 + lip / 2, 0, z(lip_h / 2)), (lip, W, lip_h)),
             "front": ((L / 2 - wall / 2, 0, z(floor_z + (front_height - floor_z) / 2)), (wall, 2 * yw, front_height - floor_z)),
             "front_foot": ((L / 2 - lip / 2, 0, z(lip_h / 2)), (lip, W, lip_h))}
    if base_closed:
        parts["underside"] = ((0, 0, z(lip / 2)), (L, W, lip))
    steps = ((xb, x1, ledge_z), (x1, x2, front_height + 0.67 * (ledge_z - front_height)), (x2, L / 2, front_height + 0.30 * (ledge_z - front_height)))
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        for k, (xa, xe, top) in enumerate(steps):
            parts[f"side_{side}{k}"] = (((xa + xe) / 2, sgn * yw, z(floor_z + (top - floor_z) / 2)), (xe - xa, wall, top - floor_z))
        along = ((-L / 2 + x1) / 2, x1 + L / 2)                 # ledge and lip run along the full-height part
        parts[f"ledge_{side}"] = ((along[0], sgn * (W / 2 - (wall_centre + wall / 2) / 2), z(ledge_z)), (along[1], wall_centre + wall / 2, ledge))
        parts[f"lip_{side}"] = ((along[0], sgn * (W / 2 - lip / 2), z(lip_bottom + lip_h / 2)), (along[1], lip, lip_h))
        parts[f"foot_{side}"] = ((0, sgn * (W / 2 - lip / 2), z(lip_h / 2)), (L, lip, lip_h))
    return parts


def storage_bin_parts(size, wall=0.003, rim_width=0.0094, rim_height=0.015, front_height=0.045, full_fraction=0.60, **ledge_shape):
    """{name: (centre, size)} of the boxes, in the frame of the outer box (x along the depth, open front at +x,
    z up, origin at the centre of the outer size). With the key `lip` in the shape: the rim of ledge_bin_parts."""
    if "lip" in ledge_shape:
        return ledge_bin_parts(size, wall=wall, front_height=front_height, full_fraction=full_fraction, **ledge_shape)
    L, W, H = (float(v) for v in size)
    inset = rim_width - wall                      # the walls' outer face stands in by this much below the rim
    yw = W / 2 - inset - wall / 2                 # side wall centre
    xb = -L / 2 + inset + wall / 2                # back wall centre
    x_in0, x1 = -L / 2 + inset, -L / 2 + full_fraction * L
    x2 = x1 + (L / 2 - x1) / 2
    parts = {"floor": ((inset / 2, 0, -H / 2 + wall / 2), (L - inset, W - 2 * inset, wall)),
             "back": ((xb, 0, 0), (wall, W - 2 * inset, H)),
             "back_rim": ((-L / 2 + rim_width / 2, 0, H / 2 - rim_height / 2), (rim_width, W, rim_height)),
             "front": ((L / 2 - wall / 2, 0, -H / 2 + front_height / 2), (wall, W - 2 * inset, front_height))}
    steps = ((x_in0, x1, H), (x1, x2, front_height + 0.67 * (H - front_height)), (x2, L / 2, front_height + 0.30 * (H - front_height)))
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        for k, (xa, xe, h) in enumerate(steps):
            parts[f"side_{side}{k}"] = (((xa + xe) / 2, sgn * yw, -H / 2 + h / 2), (xe - xa, wall, h))
        parts[f"rim_{side}"] = (((-L / 2 + x1) / 2, sgn * (W / 2 - rim_width / 2), H / 2 - rim_height / 2), (x1 + L / 2, rim_width, rim_height))
    return parts


def storage_bin_usd(size, rgba, out_dir, emissive=(0.0, 0.0, 0.0), friction=(1.0, 0.8), **shape):
    """Write the bin's USD once per size, shape and colour; returns its path. `shape`: storage_bin_parts arguments."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    col = tuple(round(float(c), 3) for c in rgba[:3])
    em = tuple(round(float(c), 3) for c in emissive)
    key = "_".join(f"{k}{round(float(v), 4)}" for k, v in sorted(shape.items()))
    name = "storage_bin_" + "x".join(str(round(float(v), 4)) for v in size) + f"_{key}_c{col[0]}-{col[1]}-{col[2]}_e{em[0]}-{em[1]}-{em[2]}.usda"
    path = Path(out_dir) / name
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/box")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim())
    look = UsdShade.Material.Define(stage, "/box/Looks/mat")
    shader = UsdShade.Shader.Define(stage, "/box/Looks/mat/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*em))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    physics = UsdShade.Material.Define(stage, "/box/Looks/physics")
    api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    api.CreateStaticFrictionAttr(float(friction[0]))
    api.CreateDynamicFrictionAttr(float(friction[1]))
    api.CreateRestitutionAttr(0.0)
    for part, (centre, scale) in storage_bin_parts(size, **shape).items():
        cube = UsdGeom.Cube.Define(stage, f"/box/{part}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.XformCommonAPI(cube)
        xform.SetTranslate(Gf.Vec3d(*(float(v) for v in centre)))
        xform.SetScale(Gf.Vec3f(*(float(v) for v in scale)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(look)
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(physics, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    return str(path)
