# Cats and Dogs - PHYS303 HW04 Scaffold

This repo now has a reusable training and challenge setup for the homework.

Key dates from `PHYS303_HW04.pdf`:
- `Thursday, April 2, 2026`: code + saved model due
- `Tuesday, April 7, 2026`: in-class classification challenge

Project layout:

```text
.
|-- PHYS303_HW04.pdf
|-- ANN_digits_ROC_Studentsmmmm (1).ipynb
|-- CNN_with_MNIST_part_I_Students_(1).ipynb
|-- kagglecatsanddogs_5340/
|-- data/
|   `-- clean/
|-- manifests/
|-- notebooks/
|   |-- 01_hw04_train_eval.ipynb
|   `-- 02_hw04_challenge.ipynb
|-- outputs/
|   |-- checkpoints/
|   |-- figures/
|   `-- logs/
|-- requirements.txt
|-- src/
|   `-- cats_dogs_hw/
|       |-- __init__.py
|       |-- config.py
|       |-- preprocessing.py
|       `-- training.py
`-- tools/
    `-- build_hw04_notebooks.py
```

What is already implemented:
- Reusable preprocessing for corrupted-image filtering, RGB enforcement, manifest generation, and stratified train/validation splits.
- Reusable PyTorch pipeline for dataloaders, model creation, training, validation prediction collection, ROC/PR plotting, confusion matrix plotting, checkpoint save/load, and folder-based inference for the challenge.
- Google Colab bootstrap inside both notebooks:
  - installs missing Python packages
  - recreates `src/cats_dogs_hw/` automatically if the runtime does not already have the package
- Local environment support through `requirements.txt`.

Recommended local setup:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Suggested workflow:
1. Open `notebooks/01_hw04_train_eval.ipynb`.
2. Run the setup and preprocessing cells. The clean manifest and split manifest are cached, so reruns are cheap.
3. Train the first baseline model and inspect the saved figures.
4. Save the best checkpoint.
5. Open `notebooks/02_hw04_challenge.ipynb` and reuse that checkpoint for the April 7 workflow.
