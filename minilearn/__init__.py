"""Educational machine learning with NumPy as the only runtime dependency."""

from minilearn.cluster import KMeans
from minilearn.decomposition import PCA
from minilearn.linear_model import LinearRegression, LogisticRegression
from minilearn.neural_network import MLPClassifier, MLPRegressor
from minilearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

__all__ = [
    "LinearRegression",
    "LogisticRegression",
    "KMeans",
    "PCA",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "MLPClassifier",
    "MLPRegressor",
]

__version__ = "0.1.0"
