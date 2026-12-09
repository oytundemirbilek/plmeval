# Critical Evaluation of a Protein Language Model on Solubility Prediction Task

After cloning the repo, run the following command to install the package in editable mode:

$ pip install -e .

Most of the requirements are already included in pyproject.toml, but you may need to install pytorch separately to ensure compatibility with your system. You can install PyTorch by following the instructions on the official [PyTorch website](https://pytorch.org/get-started/locally/).

1. Run train.py to train the model on the solubility prediction task. You can specify various hyperparameters and configurations in the script.

2. Run inference.py to perform inference, loading the fine-tuned model. You can specify the input data and other parameters in the script.

3. Run evaluate.py to evaluate the model's performance on the output predictions of the inference step.