# Detector evaluation

Model `best.pt`, image size 640, scored on the **test** split, which was never used for training or pseudo-labelling.

## Per class

Each class is scored only on test photos from datasets that fully label it.

| Class | Test photos | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| person | 994 | 0.904 | 0.558 | **0.649** | 0.418 |
| excavator | 876 | 0.888 | 0.838 | **0.885** | 0.584 |
| bulldozer | 623 | 0.995 | 0.949 | **0.97** | 0.817 |
| forklift | 89 | 0.738 | 0.774 | **0.761** | 0.58 |
| other_machine | 623 | 0.896 | 0.913 | **0.935** | 0.782 |

All classes on all test photos: mAP50 **0.834**, mAP50-95 0.634, precision 0.907, recall 0.785 (pessimistic: some objects in some photos are unlabelled).

## Before and after training

| Model | Person mAP50 | Person recall | Finds excavators / bulldozers / forklifts? |
|---|---|---|---|
| Untrained COCO model | 0.549 | 0.468 | no (not in its 80 classes) |
| **IronHalo model** | **0.649** | **0.558** | yes |

## Speed

15.8 ms per image (63.2 frames per second) on NVIDIA L4, one image at a time as in the live system.

## Training data

| Source dataset | Labels | Train | Val | Test |
|---|---|---|---|---|
| workers | person | 2486 | 302 | 157 |
| bulldozers | excavator, bulldozer, other_machine | 827 | 260 | 128 |
| excavators | person, excavator | 504 | 391 | 253 |
| acid | person, excavator, bulldozer, other_machine | 3454 | 998 | 495 |
| construction-ppe | person, forklift | 798 | 111 | 89 |

1741 training photos were removed because they also appeared in validation or test.

Figures: `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `train_results.png`, `sample_predictions.jpg`.
