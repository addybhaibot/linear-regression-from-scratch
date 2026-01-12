Linear Regression From Scratch

Usage :-
This project is intended to be used by importing the module and running
experiments programmatically.

Overview

This project implements linear and polynomial regression from scratch using NumPy.
The goal of the project is educational: to understand how regression models are trained using gradient descent, how regularization affects learning, and how overfitting can be diagnosed using validation and visualization.

No machine learning libraries such as scikit learn are used. All optimization, feature engineering, and evaluation logic is implemented manually.

Features

* Linear regression using gradient descent
* Polynomial feature expansion
* L1 (Lasso) and L2 (Ridge) regularization
* Feature normalization
* Train and test data splitting
* Prediction on unseen data
* Training diagnostics and visualization tools

Model Details

The model optimizes the following objective function.

Loss equals mean squared error plus L1 regularization term plus L2 regularization term.

Gradient descent is used to update weights and bias iteratively until convergence or until a maximum number of iterations is reached.

Polynomial regression is implemented by explicitly constructing higher order and interaction features.

Visualizations

The project includes multiple plots to help understand model behavior.

* Loss vs iteration
* Weight values vs iteration
* Bias vs iteration
* Loss vs individual weights
* Loss vs bias
* Actual vs predicted values plotted against each input feature

These visualizations are intended to illustrate convergence behavior, regularization effects, and signs of overfitting.

Example Usage

A minimal example showing how to train and evaluate the model.

w, b, mean, std, history = regression(
train_data,
learning_rate=0.01,
lambda1=0.0,
lambda2=0.0,
polynomial=False,
store_history=True
)

y_test_pred = predict(
test_data,
w,
b,
mean=mean,
std=std,
polynomial=False
)

Expected Results

For a synthetic dataset generated from a known linear function, the learned parameters should be close to the true values, with small deviations due to noise.

Test loss is expected to be non zero when noise is present. A low but non zero test loss indicates correct learning and good generalization.

Project Structure

linear-regression-from-scratch/
│
├── regression.py
├── README.md
├── requirements.txt
├── LICENSE

Installation

Create and activate a virtual environment, then install dependencies.

pip install -r requirements.txt

Limitations

* This project is not intended for production use
* No automatic hyperparameter tuning is implemented
* Cross validation and early stopping are not included
* Performance is not optimized for large datasets

Future Improvements

* K fold cross validation
* Early stopping based on validation loss
* Closed form solution comparison
* Better experiment configuration utilities

License

This project is licensed under the MIT License.

---