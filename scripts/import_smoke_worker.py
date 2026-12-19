"""Runs INSIDE Blender: re-imports each .glb and reports what Blender holds (world Z-up, metres)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy  # noqa: E402


def read_back(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    bpy.context.view_layer.update()
    nodes, tris = {}, 0
    low = [float("inf")] * 3
    high = [float("-inf")] * 3
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        nodes[obj.name] = {
            "parent": obj.parent.name if obj.parent else None,
            "pivot": [float(v) for v in obj.matrix_world.translation],
        }
        data = obj.data
        data.calc_loop_triangles()
        tris += len(data.loop_triangles)
        matrix = obj.matrix_world
        for vertex in data.vertices:
            co = matrix @ vertex.co
            for i in range(3):
                if co[i] < low[i]:
                    low[i] = co[i]
                if co[i] > high[i]:
                    high[i] = co[i]
    return {"nodes": nodes, "tris": tris, "bbox": [low, high]}


def main(job_path, out_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    results = []
    for path in job["glbs"]:
        try:
            results.append(read_back(path))
        except Exception as e:  # report one bad file without losing the rest
            results.append({"error": f"{type(e).__name__}: {e}"})
    Path(out_path).write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
