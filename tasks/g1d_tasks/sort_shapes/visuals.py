"""Scene-only appearance overrides; the imported physics USD stays unchanged."""

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
import isaaclab.sim as sim_utils


def _texture_coordinates(visuals, size):
    """Gives every mesh under `visuals` texture coordinates from its own points (the imported meshes have none): a
    flat projection along the link's z axis, slightly skewed so that side faces are not single lines of the image;
    one image tile is `size` metres wide."""
    if visuals.IsInstanceable():
        visuals.SetInstanceable(False)
    for prim in Usd.PrimRange(visuals):
        if prim.IsInstanceable():
            prim.SetInstanceable(False)
    done = 0
    for prim in Usd.PrimRange(visuals):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        st = [Gf.Vec2f((p[0] + 0.37 * p[2]) / size, (p[1] + 0.61 * p[2]) / size) for p in points]
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray(st))
        done += 1
    return done


def apply_robot_materials(env, env_ids):
    stage = sim_utils.get_current_stage()
    palette = {
        "shell": ((0.32, 0.36, 0.40), 0.35, 0.15),
        "motor": ((0.045, 0.055, 0.07), 0.4, 0.25),
        "rubber": ((0.018, 0.021, 0.026), 0.85, 0.0),
        "aluminium": ((0.40, 0.43, 0.46), 0.32, 0.6),
        "head": ((0.035, 0.045, 0.06), 0.28, 0.1),
    }
    # robot.palette (optional) in the scene settings overrides colours: {"shell": [r, g, b], ...}
    for name, color in (env.cfg.sorting["robot"].get("palette") or {}).items():
        palette[name] = (tuple(float(c) for c in color), *palette[name][1:])
    materials = {}
    for name, (color, roughness, metallic) in palette.items():
        path = f"/World/G1D_Materials/{name}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    # robot.finger_look (optional): the Dex1 fingers get their own material (the real ones are black carbon plates),
    # with an image tiled over them if `texture` is given
    finger = env.cfg.sorting["robot"].get("finger_look")
    if finger is not None:
        path = "/World/G1D_Materials/finger"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        color.Set(Gf.Vec3f(*(float(c) for c in finger["color"])))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(finger["roughness"]))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(finger["metallic"]))
        if finger.get("texture"):
            reader = UsdShade.Shader.Define(stage, path + "/Reader")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            texture = UsdShade.Shader.Define(stage, path + "/Texture")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(finger["texture"]))
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            color.ConnectToSource(texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials["finger"] = material
    # robot.link_kinds (optional): {"<part of a link name>": "<palette entry>"} overrides which material a link gets
    # (e.g. the real G1's forearm is white and only its wrist motors are black)
    link_kinds = {str(k).lower(): str(v) for k, v in (env.cfg.sorting["robot"].get("link_kinds") or {}).items()}
    unknown = [v for v in link_kinds.values() if v not in materials]
    if unknown:
        raise ValueError(f"robot.link_kinds: unknown palette entries {unknown}; known: {sorted(materials)}")
    count = 0
    for index in range(env.num_envs):
        robot = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
        for link in robot.GetChildren():
            visuals = link.GetChild("visuals")
            if not visuals.IsValid():
                continue
            name = link.GetName().lower()
            kind = "shell"
            override = next((k for part, k in link_kinds.items() if part in name), None)
            if override is not None and not (finger is not None and "dex1_finger" in name):
                kind = override
            elif "wheel" in name:
                kind = "rubber"
            elif "head" in name or "logo" in name:
                kind = "head"
            elif finger is not None and "dex1_finger" in name:
                kind = "finger"
                if finger.get("texture"):
                    _texture_coordinates(visuals, float(finger["texture_size_m"]))
            elif "dex1" in name or name.startswith("lz_"):
                kind = "aluminium"
            elif "wrist" in name or "elbow" in name or "shoulder_roll" in name:
                kind = "motor"
            UsdShade.MaterialBindingAPI.Apply(visuals).Bind(
                materials[kind], bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            )
            count += 1
    print(f"[G1-D] Applied body/motor/gripper materials to {count} visual groups", flush=True)
