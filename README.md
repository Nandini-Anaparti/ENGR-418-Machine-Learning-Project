
# Rock, Paper, Scissors: Image Classification

**ENGR 418 – Applied Machine Learning | UBC Okanagan**

**Project Team (#24): Nandini Anaparti, Saksham Bhattrai, Reid Pratley**

## About the project

For this project, we explored how well different machine learning models can classify images of hands showing rock, paper, or scissors.

We started with logistic regression as our baseline, used principal component analysis (PCA) to reduce the number of image features, and compared those results with a small neural network.

We were interested in how these changes affected model performance, but also whether the high validation accuracy we were seeing would carry over to images the models hadn't encountered before.

## What we investigated

- How well can logistic regression classify rock, paper, and scissors using image pixels?
- Can PCA reduce the number of features without significantly affecting accuracy?
- How do training iterations and neural network settings affect performance?
- How well do the models perform on a separate test dataset?
- Why is there such a large difference between validation and test accuracy?

## Dataset

We used Laurence Moroney's Rock, Paper, Scissors dataset, which contains computer-generated images of different hands showing the three gestures.

The repository contains two image collections, each organized into `rock`, `paper`, and `scissors` folders.

| Collection | Images per class | Total images | Purpose |
| --- | ---: | ---: | --- |
| `Dataset/rps/` | 840 | 2,520 | Training and validation |
| `Dataset/rps-test-set/` | 124 | 372 | Final testing |

We used a stratified 80/20 split of the development dataset, giving us 2,016 training images and 504 validation images. The separate 372-image test dataset was kept aside for final evaluation.

### Image preprocessing

Each image was:

1. Converted to grayscale.
2. Resized to fit a 48 × 48 pixel canvas.
3. Normalized to pixel values between 0 and 1.
4. Flattened into a feature vector containing 2,304 pixel values.

We fitted the feature scaling and PCA transformations using the training data only, then applied the same transformations to validation and test data.

### Exploratory data analysis

We examined the development dataset's class distribution, image brightness, pixel statistics, and preprocessing results.

The development dataset contains 840 images in each class, so no class balancing was needed for our training and validation split.

The EDA figures are saved in the `results/` folder. The held-out test dataset was excluded from this exploratory analysis.

## Approach

Our experiments were organized in the following order:

1. Load and inspect the images, perform exploratory data analysis, and create the training and validation split.
2. Apply image preprocessing and investigate PCA.
3. Use linear regression as a short example of why continuous predictions are not appropriate for classification labels.
4. Train multinomial logistic regression using the original pixel features and different numbers of PCA components.
5. Compare training iteration limits and observe their effect on logistic regression.
6. Train a feedforward neural network and compare learning rates, batch sizes, hidden-layer architectures, and L2 regularization.
7. Select our model configurations using validation results and evaluate them on the separate test set.
8. Investigate the validation–test performance gap using near-duplicate analysis and grouped cross-validation.

The grouped cross-validation investigation was completed after final testing to help explain the performance gap. It was not used to select or retune our models.

## Results

### Logistic regression and PCA

Using all 2,304 pixel features, logistic regression achieved 100% validation accuracy but only 55.9% test accuracy.

We compared different PCA component counts and found that 100 components achieved the same 100% validation accuracy while reducing the number of features by approximately 95.7%.

The PCA-100 model achieved 58.6% test accuracy, slightly better than the original pixel-based model.

### Neural network

We also trained a multilayer perceptron (MLP) with a single hidden layer.

Our baseline neural network used 50 PCA features, 64 hidden units, a learning rate of 0.001, and L2 regularization strength of 0.0001.

After experimenting with different settings, we selected the following configuration:

| Parameter | Selected value |
| --- | --- |
| PCA components | 50 |
| Hidden layers | 1 |
| Hidden units | 64 |
| Activation | ReLU |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Batch size | 32 |
| L2 regularization (`alpha`) | 0.1 |

The tuned MLP achieved 99.8% validation accuracy and 60.8% test accuracy.

### Final model comparison

| Model | Validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Logistic regression (2,304 pixels) | 100.0% | 55.9% |
| Logistic regression (PCA 100) | 100.0% | 58.6% |
| Logistic regression (PCA 50) | 98.6% | 58.3% |
| Baseline MLP (PCA 50) | 100.0% | 53.8% |
| Tuned MLP (PCA 50) | 99.8% | 60.8% |

The tuned MLP performed best on the test dataset, achieving a macro F1-score of approximately 0.604 and a test log loss of 1.528.

Although tuning improved performance, even our best model correctly classified only about 61% of the unseen test images.

## Why was validation accuracy so high?

One of our biggest findings was the difference between validation and test accuracy.

The development dataset contains 21 continuous computer-generated hand sequences. Because our original 80/20 split was random, images from the same sequence could appear in both training and validation.

Our follow-up analysis found that 95.4% of validation images had their closest training match from the same hand sequence.

This meant the validation images were often very similar to images the models had already trained on.

To investigate this, we compared random 5-fold cross-validation with cross-validation grouped by hand sequence.

### Random vs. grouped cross-validation

| Evaluation method | Tuned MLP accuracy |
| --- | ---: |
| Random 5-fold cross-validation | 99.9% |
| Hand-grouped 5-fold cross-validation | 70.6% |
| Separate test dataset | 60.8% |

When we grouped images by hand sequence, cross-validation accuracy dropped significantly.

This suggests that the original random split overestimated how well the models would perform on genuinely unseen hands.

There was still a difference of approximately 9.8 percentage points between grouped cross-validation and test accuracy, suggesting that other differences between the datasets also affected performance.

## What we learned

Our results showed that reducing image features with PCA can make a model more efficient without necessarily reducing validation accuracy.

We also found that tuning and regularization helped the neural network perform better on the separate test dataset.

However, the most important finding was that high validation accuracy does not always mean a model will generalize well.

In our case, the similarity between images from the same hand sequences made random validation results look much better than the results on new hands.

Our models were also limited by the use of flattened 48 × 48 grayscale images, which can lose details and are sensitive to changes in hand position, size, and appearance.

## Repository contents

```text
ENGR-418-Machine-Learning-Project/
├── Dataset/
│   ├── rps/
│   └── rps-test-set/
├── notebooks/
│   └── rock_paper_scissors_classification.ipynb
├── results/
│   └── ... figures and CSV results
├── principal-component-analysis-visualization.ipynb
└── README.md
```

The shared classification notebook contains our experiments and results.

The separate PCA visualization notebook was retained as a reference from another author and is not work created by our team.

## Tools and libraries

- Python
- Jupyter Notebook / Google Colab / GitHub Codespaces
- NumPy
- pandas
- Pillow
- Matplotlib
- scikit-learn

## Reproducing the experiments

### 1. Clone the repository

```bash
git clone https://github.com/Nandini-Anaparti/ENGR-418-Machine-Learning-Project.git
cd ENGR-418-Machine-Learning-Project
```

### 2. Install the Python dependencies

```bash
python -m pip install numpy pandas pillow matplotlib scikit-learn ipython jupyter
```

### 3. Open the notebook

Open:

`notebooks/rock_paper_scissors_classification.ipynb`

You can run it using Jupyter Notebook, VS Code in GitHub Codespaces, or Google Colab.

[Open the notebook in Google Colab](https://colab.research.google.com/github/Nandini-Anaparti/ENGR-418-Machine-Learning-Project/blob/main/notebooks/rock_paper_scissors_classification.ipynb)

### 4. Run the experiments

Run the notebook cells in order.

The notebook uses `SEED = 42` for reproducibility and creates the training and validation split from the development dataset.

Figures and CSV results are saved in the `results/` folder.

The full notebook has not been independently rerun as part of this README update.

## References and acknowledgments

- **Course:** ENGR 418 – Applied Machine Learning, UBC Okanagan.
- **Dataset:** Laurence Moroney, *Rock, Paper, Scissors Dataset* (2019). [Original dataset and download links](https://laurencemoroney.com/datasets.html). The original author lists the dataset under Creative Commons Attribution 2.0 (CC BY 2.0).
- **TensorFlow dataset reference:** [Rock Paper Scissors – TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors).
- **PCA visualization reference:** [DrGFreeman's PCA visualization notebook on Kaggle](https://www.kaggle.com/code/drgfreeman/principal-component-analysis-visualization).

The dataset and external reference notebook belong to their respective original authors.
