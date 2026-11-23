"""
Generate multi-robot visual scene (scene_multi4.xml) for parallel observer viewing.

Creates a 4-robot visual arena in MuJoCo where 4 AiNex robots are displayed
in a 2x2 grid on a shared floor. Used EXCLUSIVELY for observer rendering
without affecting training physics.
"""
from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco


def generate_scene_multi4(output_path: Path | None = None) -> Path:
    assets_dir = Path(__file__).resolve().parent
    ainex_xml_path = assets_dir / "ainex.xml"
    scene_xml_path = assets_dir / "scene.xml"
    if output_path is None:
        output_path = assets_dir / "scene_multi4.xml"

    ainex_tree = ET.parse(ainex_xml_path)
    ainex_root = ainex_tree.getroot()

    scene_tree = ET.parse(scene_xml_path)
    scene_root = scene_tree.getroot()

    multi = ET.Element("mujoco", {"model": "ainex_multi4_visual"})

    # 1. Compiler, option, visual, default, asset
    for child in ainex_root:
        if child.tag in ("compiler", "option", "visual", "default", "asset"):
            multi.append(copy.deepcopy(child))

    # Add scene groundplane assets
    multi_asset = multi.find("asset")
    scene_asset = scene_root.find("asset")
    if multi_asset is not None and scene_asset is not None:
        for elem in scene_asset:
            multi_asset.append(copy.deepcopy(elem))

    # 2. Camera statistic for 4-robot arena
    multi.append(ET.Element("statistic", {"center": "0 0 0.15", "extent": "2.2"}))

    # 3. Worldbody with expanded floor and lights
    wb = ET.SubElement(multi, "worldbody")
    wb.append(ET.Element("light", {
        "pos": "0 0 3.0",
        "dir": "0 0 -1",
        "directional": "true",
        "castshadow": "true",
        "diffuse": "0.85 0.85 0.85",
    }))
    wb.append(ET.Element("light", {
        "pos": "1.5 -1.5 2.5",
        "dir": "-0.5 0.5 -1.0",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.4 0.4 0.45",
    }))
    wb.append(ET.Element("geom", {
        "name": "floor",
        "size": "3.5 3.5 0.05",
        "type": "plane",
        "material": "groundplane",
        "condim": "3",
        "friction": "1.0 0.02 0.001",
    }))

    # 4. Clone base_link 4 times in 2x2 grid
    ainex_wb = ainex_root.find("worldbody")
    if ainex_wb is None:
        raise ValueError("worldbody not found in ainex.xml")

    base_link = None
    for child in ainex_wb:
        if child.tag == "body" and child.attrib.get("name") == "base_link":
            base_link = child
            break

    if base_link is None:
        raise ValueError("base_link body not found in ainex.xml")

    offsets = [
        (-0.45, -0.45),  # Robot 0 (Front-Left)
        (0.45, -0.45),   # Robot 1 (Front-Right)
        (-0.45, 0.45),   # Robot 2 (Back-Left)
        (0.45, 0.45),    # Robot 3 (Back-Right)
    ]

    for k, (ox, oy) in enumerate(offsets):
        r_body = copy.deepcopy(base_link)
        r_body.attrib["name"] = f"r{k}_base_link"
        r_body.attrib["pos"] = f"{ox} {oy} 0.22"

        # Prefix all elements inside this robot
        for elem in r_body.iter():
            if elem is not r_body and "name" in elem.attrib:
                elem.attrib["name"] = f"r{k}_{elem.attrib['name']}"

        wb.append(r_body)

    # Indent and write XML
    ET.indent(multi, space="  ")
    tree = ET.ElementTree(multi)
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)
    print(f"[OK] scene_multi4.xml generated successfully at {output_path}")

    # Verify loading with MuJoCo
    m = mujoco.MjModel.from_xml_path(str(output_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"[OK] MuJoCo verified scene_multi4.xml: {m.nbody} bodies, {m.nq} qpos DOFs.")
    return output_path


if __name__ == "__main__":
    generate_scene_multi4()
