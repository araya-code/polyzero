# PolyZero

An open-source experiment in making **clean, flat-coloured, low-poly 3D models** that stay editable, built to run on ordinary PCs.

PolyZero writes small *programs* that build a model in Blender, checks every result with a strict "Judge", and searches for better versions.

<p>
  <img src="docs/previews/watchtower.png" width="200" alt="Watchtower">
  <img src="docs/previews/well.png" width="200" alt="Well">
  <img src="docs/previews/barrel.png" width="200" alt="Barrel">
</p>

*Renders of example model programs.*

## Current status

- **Works:** the builder reconstructs a prop from rendered views of that prop.
- **Latest gate (M1.8, held-out set):** 30 of 32 props reached the shape threshold and 32 of 32 were correctly identified, on CPU. The target props were made with Claude.
- **Not built yet:** text-to-3D, a trained neural network, textures, characters and animation.

Details: [approach log](docs/APPROACHES.md) and [decisions](docs/DECISIONS.md).

## Setup

Needs Python 3.11+ and Blender 4.5. See [docs/ENV.md](docs/ENV.md) for PyTorch.

```bash
pip install -e ".[dev]"
pytest
```

## License

[Apache 2.0](LICENSE)
