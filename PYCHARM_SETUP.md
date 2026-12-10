# PyCharm — Local CPU Development Setup (Windows)

1. Extract/open this folder as a PyCharm project.
2. Create a virtual environment in PyCharm or PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3. Install CPU-side dependencies:

```powershell
pip install -r requirements-local-cpu.txt
```

For PyTorch CPU builds, use the official PyTorch install selector if a compatible CPU wheel is needed: https://pytorch.org/get-started/locally/

4. Add the source folder to the import path or install the project in editable mode after adding packaging metadata. For the initial skeleton, you can set `PYTHONPATH=src` in the PyCharm Run Configuration.

5. Verify local CPU operation:

```powershell
$env:PYTHONPATH="src"
python -m project27.video.device
```

Expected device: `cpu` on the local laptop. This is intentional.

6. Run tests:

```powershell
$env:PYTHONPATH="src"
pytest
```

7. Initialise Git and push to a new private GitHub repository:

```powershell
git init
git add .
git commit -m "Project 27: initial PyCharm and Colab project skeleton"
git branch -M main
git remote add origin YOUR_PRIVATE_REPOSITORY_URL
git push -u origin main
```

Never commit raw datasets, private participant videos, credentials or large checkpoints.
