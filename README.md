# Simple 3D Printing Defect Classifier

## Features
- Select ConvNet V2 or ResNet50.
- Upload one or multiple images.
- Classify images as crack, no_defect, or stringing.
- Count predicted images in each class.
- Download batch results as CSV.
- View entered model performance metrics.

## Project structure
```text
classification/
├── app.py
├── requirements.txt
├── results.json
└── models/
    ├── ConvNetV2_best.pth
    └── ResNet50_best.pth
```

Copy the trained `.pth` checkpoints into `models/`. The ConvNet V2 definition must match the training architecture.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push the files to GitHub, then deploy `app.py` through Streamlit Community Cloud.
Large model checkpoints may require Git LFS or an external model file host.
