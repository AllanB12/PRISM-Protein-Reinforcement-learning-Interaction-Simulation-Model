# PRISM slim prototype

Two Python scripts: `prism.py` (ML force models, DQN, coordinate simulation, dataset loader) and `storage.py` (SQLite + LLM JSON export). Data/models are not included.

## Dataset root and CUDA

Set `--root` to the **DATAPATH** folder containing all six dataset families, or to a ZIP archive holding the same folder tree. Windows Explorer's *Extract all* button may be needed to obtain a real folder; alternatively pass the `.zip` path directly.

```text
DATAPATH/
  contiguous-md17/<molecule>/<size>/train/nequip_npz.npz
  contiguous-md22/<molecule>/<size>/train/nequip_npz.npz
  contiguous-water/<molecule>/<size>/train/nequip_npz.npz
  md17/<molecule>/<size>/train/nequip_npz.npz
  md22/<molecule>/<size>/train/nequip_npz.npz
  water/<molecule>/<size>/train/nequip_npz.npz
```

`--variant auto` (default) finds **all three dataset families**, picking the contiguous version when both versions of the same molecule exist, and preferring `10k` over `1k` if available. It only reads `train/nequip_npz.npz`; it does not use test/val splits as training data. The names are qualified, e.g. `md17/aspirin`, `md22/Ac-Ala3-NHMe`, and `water/water`. A nonexistent variant or missing training NPZ is reported rather than silently training on test files.

From PowerShell, after installing dependencies (`pip install -r requirements.txt`):

```powershell
$ROOT = "$env:USERPROFILE\Downloads\StABlE_dataset_processed (1)\DATAPATH"
python prism.py list --root $ROOT
python prism.py train --root $ROOT --device auto
python prism.py train-rl --root $ROOT --device auto
python prism.py run --root $ROOT --molecule "md17/aspirin" --device auto
python prism.py export --db runs.sqlite --json llm_export.json
```

To use only MD22 non-contiguous data, add `--variant md22` to the applicable commands. To use only contiguous MD22, add `--variant contiguous-md22`. To change preferred dataset size, use `--size 1k`.

**Note:** If Explorer still shows an **Extract all** button, you are viewing a compressed folder, not a regular filesystem directory. Use the path to the `.zip` file instead or extract it first. The exact PowerShell path may differ from the example.

`--device auto` uses CUDA when available; `--device cuda` errors if no CUDA-compatible PyTorch installation exists; `--device cpu` forces CPU. Verify your installation with `python -c "import torch; print(torch.cuda.is_available())"`. See https://pytorch.org/get-started/locally/.

**Expected NPZ schema:** `z[N]`, `R[M,N,3]`, `F[M,N,3]`, `E[M]` or `E[M,1]`. MD22 files must expose these keys and compatible dimensions. Units default to eV, eV/Å, Å; `--unit kcal/mol` converts energy and force units. Verify source units for every data family before training them together. The model is still a basic proxy; loading MD22 does not imply accurate physics on MD22.

## Debug map

- `discover()` — find molecule training NPZ files under the root
- `load_data()` — read and validate per-molecule arrays
- `Potential` / `train()` — cheap and reference-proxy force predictors (CUDA supported)
- `Simulation` — velocity-Verlet integration
- `learn()` / `run()` — DQN training / inference (CUDA supported)
- `storage.py` — run history + JSON for the LLM

## Scientific limitations

The generic interface supports varying atom counts and Z=1–36, but does **not** guarantee physical validity for arbitrary molecules. The pair-potential architecture lacks angles/many-body chemistry; change it to MACE/NequIP for meaningful research. The "expensive" action here is another trained **ML proxy, not DFT**. The RL reward compares to that proxy at each step, so apparent savings are not measured wall-clock savings. Evaluations across independent molecules and true ab initio calculations still need to be implemented. Training's frame-wise validation can substantially overestimate accuracy on unseen trajectories.
