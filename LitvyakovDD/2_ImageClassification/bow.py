import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


class BagOfWords:
    def __init__(self, method, words, classifier, layer=None):
        self.method = method
        self.layer = layer
        self.dictionary = MiniBatchKMeans(n_clusters=words, random_state=42, n_init=3)
        self.classifier = (SVC(kernel="rbf", C=10) if classifier == "svm" else
                           RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
))

    def fit_dictionary(self, descriptors):
        if len(descriptors) < self.dictionary.n_clusters:
            raise ValueError("Недостаточно дескрипторов. Уменьшите --words или добавьте изображения.")
        self.dictionary.fit(descriptors)

    def histogram(self, descriptors):
        counts = np.zeros(self.dictionary.n_clusters, dtype=np.float32)
        if len(descriptors):
            # для каждого участка находим ближайший центр, затем считаем долю каждого слова.
            words = self.dictionary.predict(descriptors)
            counts = np.bincount(words, minlength=len(counts)).astype(np.float32)
            counts /= len(words)
        return counts

    def fit_classifier(self, histograms, labels):
        self.classifier.fit(histograms, labels)

    def predict(self, histograms):
        return self.classifier.predict(histograms)

    def save_model(self, path):
        joblib.dump(vars(self), path)

    @classmethod
    def load_model(cls, path):
        model = cls.__new__(cls)
        model.layer = None  # В старых моделях слой не записывался.
        vars(model).update(joblib.load(path))
        return model
