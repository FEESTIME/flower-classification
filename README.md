# Flower Classification

## Results
- Usable images: 3,667
- Training / test: 2,933 / 734
- Test accuracy: 43.1%
- Macro F1: 0.425
- Majority baseline: 24.5%

## Files
- Analysis.ipynb — guided analysis and prediction
- train.py — feature extraction, training and evaluation
- results/classifier.joblib — fitted classifier and class names
- results/confusion.png and classification.txt — evaluation
- results/examples.jpg — sample images
- REPORT.md — project summary

## Run
Install dependencies with `python -m pip install -r requirements.txt`. Open Analysis.ipynb from this folder in Jupyter. To retrain, extract the supplied dataset with one subfolder per class and run:

`python train.py --data PATH_TO_CLASS_FOLDERS --limit 0`

Use 0 for the limit to train on all files. Raw datasets are not bundled. The saved model requires compatible library versions. Only load joblib files from trusted sources.
