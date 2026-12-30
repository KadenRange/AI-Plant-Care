# AI Plant Care Tool

Senior Design project to help users care for common houseplants using image analysis + user-reported symptoms.

## Team
- Shelby Hampton
- Brady Hajec
- Colin Moore
- Grayson Ryoo
- Kaden Range
- Cooper Niebuhr

## Current Scope (MVP)
- Upload plant photo + optional symptom text
- Identify plant species (initially: common houseplants)
- Detect common stress/symptom indicators
- Provide basic care recommendations
- Reminders and feedback loop (stretch)

## Repo Structure
- `api.py` FastAPI backend: `/predict` returns the species and care info, `/explain` returns a Grad-CAM heatmap
- `train.py` trains the EfficientNet-B0 classifier
- `data/` loads the house plant image dataset from Hugging Face
- `model/` classifier, Grad-CAM, and a registry for switching between EfficientNet and ViT
- `care/` care info for each species and the code that looks it up
- `save_class_names.py` saves the list of species the API needs at startup
