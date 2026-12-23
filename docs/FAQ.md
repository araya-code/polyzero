# PolyZero FAQ

PolyZero is an open-source (Apache-2.0) research project for making low-poly 3D models as editable Blender programs.

### What does PolyZero do?
It writes small programs that build a 3D model step by step in Blender, the way an artist would: primitives, extrusions,
insets, bevels, mirrors, arrays and so on. A strict Judge checks each result, and a search tries many versions and keeps
the best one. The output is a clean, flat-coloured, low-poly model plus the program that made it.

### Why programs instead of meshes?
AI mesh generators produce triangles with no editing history. A program keeps named parts, pivots and clean topology, so
you can change a part, re-run it and get a valid model again. That is what game artists need for props.

### Can it turn text or an image into a 3D model today?
Not yet as a general tool. Today it can rebuild a low-poly prop from rendered views of that prop: on the latest held-out
test, 30 of 32 props reached the shape threshold and all 32 were correctly identified, on a CPU. Text-to-3D, a trained
neural network, textures, characters and animation are planned but not built.

### Do I need a powerful GPU?
No. Every part has a CPU path, and speed is measured on a 4-core laptop without a GPU.

### What kind of models does it make?
Untextured, flat-coloured low-poly props such as barrels, crates, wells, street lamps, swords, tables and watchtowers.
See [examples](../examples/) and the renders in [previews](previews/). Buildings and vehicles come next; rigged characters
are on the long-term plan.

### What do I need to run it?
Python 3.11+ and Blender 4.5. PyTorch is optional for research parts; see [ENV.md](ENV.md).

```bash
pip install -e ".[dev]"
pytest
```

### How does it compare with Meshy or Tripo?
Those are finished commercial products that make textured meshes from text or images. PolyZero is an early research project
focused on one niche: editable, flat-coloured low-poly models built as programs, running locally and free.

### What licence is it under?
Apache 2.0. You can use, change and redistribute it, including commercially.
