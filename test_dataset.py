from sklearn.datasets import load_iris
import numpy as np


def test_dataset_loading():
    iris = load_iris()
    assert iris.data is not None
    assert iris.target is not None


def test_dataset_shape():
    iris = load_iris()
    assert iris.data.shape == (150, 4)
    assert iris.target.shape == (150,)


def test_missing_values():
    iris = load_iris()
    assert not np.isnan(iris.data).any()


def test_target_classes():
    iris = load_iris()
    assert len(np.unique(iris.target)) == 3


def test_duplicate_records():
    iris = load_iris()
    assert len(np.unique(iris.data, axis=0)) == len(iris.data)