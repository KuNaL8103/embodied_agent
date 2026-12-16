# External simulation assets

Pinned third-party assets are downloaded into the gitignored
`assets/external/` directory by `scripts/fetch_assets.sh`:

- MuJoCo Menagerie at commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`
  (sparse checkout of `franka_emika_panda` plus root license files).

The Franka Emika Panda model license is Apache-2.0 (`LICENSE` inside the model
directory); the Menagerie license file is retained alongside the downloaded
asset. Downloaded model meshes are never committed to this repository.
