# Flower Classification — Project report

## Objective
Classify images into daisy, dandelion, roses, sunflowers, tulips using the supplied labeled folders.

## Approach
Images were converted to RGB and fitted to 96 × 96 pixels. Histogram of oriented gradients and spatial color histograms capture shape and color. A standard scaler and linear support vector classifier were fitted on the training split. Exact duplicate files and unreadable images were skipped.

## Results
The stratified holdout contains 734 images. Accuracy was 43.1%, macro F1 was 0.425, and the majority baseline achieved 24.5% accuracy. Per-class metrics and a confusion matrix are in the results folder.

## Scope
All available image files in the five class folders were considered. 3 files were skipped during processing.

## Limitations
The model uses handcrafted features and can be affected by background, lighting and pose. Near duplicates may remain across splits. Test performance on independently collected images before relying on predictions.
