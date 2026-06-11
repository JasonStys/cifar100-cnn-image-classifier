# CIFAR-100 CNN Image Classifier

This repository contains a CS478 deep learning assignment notebook that builds, trains, evaluates, and improves convolutional neural networks for CIFAR-100 image classification. The project uses TensorFlow and Keras to classify 32 by 32 color images into 100 fine-grained object categories.

## Project Overview

The notebook trains an initial convolutional neural network on the CIFAR-100 dataset, evaluates the model on the full test set, and displays sample predictions. It then builds a tuned CNN with a deeper architecture, batch normalization, dropout regularization, and learning rate scheduling to improve performance over the original model.

The project demonstrates the full workflow for a computer vision classification experiment, including data loading, preprocessing, model design, training, evaluation, comparison, and visualization.

## Dataset

The project uses the CIFAR-100 dataset from Keras with fine labels.

```text
Training images: 50,000
Test images: 10,000
Image size: 32 by 32 pixels
Color channels: 3
Number of classes: 100
Label mode: Fine
```

The notebook loads CIFAR-100 with:

```python
cifar100.load_data(label_mode="fine")
```

## Preprocessing

The notebook prepares the image data by:

- Loading CIFAR-100 fine label data
- Flattening label arrays from shape `(n, 1)` to `(n,)`
- Converting images to `float32`
- Normalizing pixel values from 0 to 255 into the range 0 to 1
- Loading class names from a label text file
- Displaying and evaluating predictions with readable class labels

After preprocessing, the notebook reports:

```text
x_train shape: (50000, 32, 32, 3)
y_train shape: (50000,)
x_test shape: (10000, 32, 32, 3)
y_test shape: (10000,)
number of labels: 100
```

## Baseline CNN

The original model uses two convolutional blocks followed by a dense classifier.

```text
Input: 32 by 32 by 3 image
Conv2D: 32 filters, 3 by 3 kernel, ReLU activation, same padding
MaxPooling2D: 2 by 2 pool size
Conv2D: 64 filters, 3 by 3 kernel, ReLU activation, same padding
MaxPooling2D: 2 by 2 pool size
Flatten
Dense: 128 units, ReLU activation
Dense output: 100 units, softmax activation
```

The baseline model uses:

```text
Optimizer: Adam
Loss: Sparse categorical cross entropy
Epochs: 25
Batch size: 128
Validation split: 10 percent
Total parameters: 556,708
```

## Baseline Results

The baseline CNN achieved:

```text
Test accuracy: 35.69 percent
Test loss: 3.1089
```

The training history shows that training accuracy continued increasing, while validation accuracy peaked earlier and then became unstable. This suggests the baseline model began to overfit.

## Tuned CNN

The tuned model adds a deeper architecture, batch normalization, dropout, and learning rate scheduling.

```text
Input: 32 by 32 by 3 image

Conv2D: 32 filters, 3 by 3 kernel, ReLU activation, same padding
BatchNormalization
MaxPooling2D
Dropout: 0.25

Conv2D: 64 filters, 3 by 3 kernel, ReLU activation, same padding
BatchNormalization
MaxPooling2D
Dropout: 0.25

Conv2D: 128 filters, 3 by 3 kernel, ReLU activation, same padding
BatchNormalization
MaxPooling2D
Dropout: 0.30

Flatten
Dense: 256 units, ReLU activation
Dropout: 0.50
Dense output: 100 units, softmax activation
```

The tuned model uses the same optimizer, loss function, epoch count, and batch size as the baseline model. It also uses `ReduceLROnPlateau` to lower the learning rate when validation accuracy stops improving.

## Tuned Results

The tuned CNN achieved:

```text
Test accuracy: 48.61 percent
Test loss: 1.9574
Accuracy improvement over baseline: 12.92 percentage points
```

The tuned model improved over the original CNN.

## Model Comparison

| Model | Test Accuracy | Test Loss |
| --- | ---: | ---: |
| Baseline CNN | 35.69 percent | 3.1089 |
| Tuned CNN | 48.61 percent | 1.9574 |

## Visualizations

The notebook includes:

- Sample CIFAR-100 predictions from the baseline model
- Training and validation accuracy curves
- Training and validation loss curves
- Sample CIFAR-100 predictions from the tuned model

These visualizations show how the tuned model compares against the original CNN during training and on random test images.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Jupyter Notebook
- Google Colab

## Repository Structure

```text
.
├── Jason_Stys,_Jaiden_Camp_CS478_01_Assigment3.ipynb
├── Assigment3.pdf
├── cifar100labels-1.txt
├── README.md
└── requirements.txt
```

## Important File Note

The notebook reads CIFAR-100 label names from `cifar100labels-1.txt`. Include that file in the repository so the notebook runs without edits. If the label file is not available, replace that cell with a Python list of the 100 CIFAR-100 fine label names.

## How to Run

Clone the repository.

```bash
git clone https://github.com/your-username/cifar100-cnn-image-classifier.git
cd cifar100-cnn-image-classifier
```

Install the required packages.

```bash
pip install tensorflow numpy matplotlib notebook
```

Launch Jupyter Notebook.

```bash
jupyter notebook
```

Open the notebook file and run all cells from top to bottom.

## Skills Demonstrated

- Computer vision image classification
- CIFAR-100 dataset preprocessing
- TensorFlow and Keras CNN development
- Conv2D and MaxPooling2D architecture design
- Batch normalization
- Dropout regularization
- Learning rate scheduling with ReduceLROnPlateau
- Sparse categorical cross entropy classification
- Model evaluation on a held out test set
- Training and validation curve visualization
- Prediction visualization with true and predicted labels
- Jupyter Notebook workflow

## Possible Future Improvements

- Add data augmentation with random flips, crops, and rotations
- Add model checkpointing and early stopping
- Use a deeper CNN or transfer learning model
- Add confusion matrix and per class accuracy evaluation
- Add precision, recall, and F1 score reporting
- Save the trained model for reuse
- Add a script for predicting custom images
