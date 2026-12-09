# Competency 4: Neural Network with PyTorch

## Project Purpose

This project builds a PyTorch neural network to classify clothing images into 10 categories. It examines how the model learns, evaluates it on held-out images, and tests the effect of changing the learning rate.

## Dataset

The project uses Fashion-MNIST, which contains 60,000 training images and 10,000 test images. Each image is 28 by 28 pixels and grayscale. The dataset is distributed under the MIT License and is downloaded through Torchvision.

## Workflow

The official training set is split into 48,000 training and 12,000 validation images. The split is stratified to keep the category proportions similar, and a fixed random state makes it repeatable. The 10,000-image test set is held back until the final evaluation.

Images are converted to tensors and processed in batches of 16. The network flattens each image into 784 values, uses a hidden layer with 64 neurons and ReLU activation, and produces 10 category scores. Both runs use cross-entropy loss, the Adam optimizer, and five epochs. Training loss is averaged across batches as the model updates; validation loss is measured after each epoch.

## Training and Validation Results

| Epoch | Baseline training loss | Baseline validation loss | Smaller-rate training loss | Smaller-rate validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5513 | 0.4692 | 0.8200 | 0.5627 |
| 2 | 0.4123 | 0.3771 | 0.5289 | 0.4911 |
| 3 | 0.3707 | 0.3765 | 0.4765 | 0.4476 |
| 4 | 0.3450 | 0.3523 | 0.4489 | 0.4275 |
| 5 | 0.3282 | 0.3410 | 0.4307 | 0.4157 |

Both baseline losses decreased over the five epochs, suggesting continued learning without a clear sign of overfitting in this run. The notebook includes graphs of the baseline losses and the experiment's validation losses.

## Learning Rate Experiment

The baseline uses a learning rate of 0.001. Before running the modified model, the prediction was that reducing the learning rate to 0.0001 would slow learning and produce a higher validation loss after five epochs. The network, data split, optimizer, random seed, and epoch count stayed the same.

The prediction was supported in this run. After five epochs, the baseline reached 87.66% validation accuracy and 0.3410 validation loss. The smaller learning rate reached 85.77% validation accuracy and 0.4157 validation loss. Both models continued improving, so the result does not establish how the smaller rate would perform with more training.

## Final Evaluation and Recommendation

The baseline was selected using validation results before evaluating the test set. It achieved 86.49% accuracy and 0.3797 loss on the 10,000 held-out test images.

Before considering a larger prototype, the customer should test the smaller learning rate for more epochs and evaluate images from the retailer's own catalog. These results are a classroom prototype, not evidence that the model is ready for production.

## Limitations

The comparison uses one dataset, one training-validation split, and one random seed. Fashion-MNIST images may differ from the retailer's catalog images, and performance may change with different images or training conditions. Further testing is needed before relying on the model for product categorization.

## Setup

On macOS or Linux, create and activate a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment and activate it in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `competency4.ipynb` in VS Code, select the Python kernel from `.venv`, and run the cells in order. The notebook downloads Fashion-MNIST through Torchvision if the files are not already present, so the initial download requires an internet connection. The `.venv` environment is excluded from source control.

This run used Python 3.13.1, PyTorch 2.15.0, Torchvision 0.29.2, Matplotlib 3.11.2, ipykernel 7.4.0, and scikit-learn 1.9.1. The requirements file does not pin versions, so a new installation may use different versions and produce different results.

## Sources

Xiao, H., Rasul, K., and Vollgraf, R. (2017). *Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747. https://arxiv.org/abs/1708.07747. Licensed under the MIT License.

Torchvision. “FashionMNIST.” https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html

Scikit-learn. “train_test_split.” https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

Scikit-learn. “Cross-validation: evaluating estimator performance.” https://scikit-learn.org/stable/modules/cross_validation.html

## AI Assistance

GitHub Copilot was used to explain and decipher issues running the program on Apple's MPS (Metal) vs CUDA, and prioritizing use of CPU using Terminal commands. 