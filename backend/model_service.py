"""
Taxonomy Model Service for managing the machine learning model.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier

from .taxonomy_data import CATEGORY_LIST, TAXONOMY, build_seed_corpus

logger = logging.getLogger(__name__)


class TaxonomyModelService:
    """
    Taxonomy Model Service for managing the machine learning model.
    Uses an MLP classifier over normalized sentence-embedding features.
    """

    def __init__(self, artifact_dir: Path) -> None:
        """
        Initialize the TaxonomyModelService.
        :param artifact_dir: The directory where the model artifacts will be stored.
        """
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_file = self.artifact_dir / "taxonomy_model.joblib"
        # FastAPI runs sync endpoints in a threadpool, so /search, /feedback and
        # /retrain can touch the classifier concurrently. partial_fit mutates
        # weights in place and save() writes one shared file, so both are
        # serialized; embedding (the slow part) stays outside the lock.
        # ponytail: one process-wide lock; per-worker models or a queue if
        # online-update throughput ever matters.
        self._lock = threading.RLock()
        # Online updates change the model on most /search and every /feedback
        # call. Rewriting the whole artifact (~1 MB) under the lock on each one
        # serialized those requests behind disk I/O, so updates mark the model
        # dirty and it is written at most once per interval, plus on flush()
        # (retrain, shutdown). A one-shot timer writes pending updates when
        # the interval runs out even if no further request arrives, so a hard
        # crash loses at most one interval of updates. 0 restores a write on
        # every update.
        self.save_interval_seconds = max(
            0.0, float(os.getenv("MODEL_SAVE_INTERVAL_SECONDS", "30")))
        self._dirty = False
        self._last_save = 0.0
        self._flush_timer: Optional[threading.Timer] = None

        self.categories: List[str] = list(CATEGORY_LIST)
        self.embedding_model_name = "all-MiniLM-L6-v2"
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.embedding_dimensions = int(dimension) if dimension is not None else 384

        self.classifier = MLPClassifier(
            hidden_layer_sizes=(192, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            random_state=42,
            max_iter=350,
            early_stopping=False,
            n_iter_no_change=10,
            tol=1e-4,
        )
        self.category_prototypes = self._build_category_prototypes()
        self.is_trained = False

        self._load_or_train()

    def _load_or_train(self) -> None:
        """
        Load the model from the artifact file if it exists, otherwise train the initial model.
        """
        if self.artifact_file.exists():
            try:
                payload = joblib.load(self.artifact_file)
                loaded_classifier = payload.get("classifier")
                loaded_categories = payload.get("categories")
                loaded_embedding_model_name = payload.get(
                    "embedding_model_name")

                if (
                    isinstance(loaded_classifier, MLPClassifier)
                    and isinstance(loaded_categories, list)
                    and loaded_embedding_model_name == self.embedding_model_name
                ):
                    setattr(loaded_classifier, "early_stopping", False)
                    self.classifier = loaded_classifier
                    self.categories = [str(category)
                                       for category in loaded_categories]
                    self.category_prototypes = self._build_category_prototypes()
                    self.is_trained = True
                    return
            except Exception:  # pylint: disable=broad-except
                # A truncated/corrupt artifact (EOFError, UnpicklingError) or
                # one pickled by another sklearn version must not crash-loop
                # the service: fall back to retraining from the seed corpus.
                pass

        self.train_initial_model()

    def save(self) -> None:
        """
        Save the current model to the artifact file.
        """
        payload = {
            "classifier": self.classifier,
            "categories": self.categories,
            "embedding_model_name": self.embedding_model_name,
        }
        with self._lock:
            # Write then atomically rename so a crash or concurrent writer can
            # never leave a torn artifact behind.
            tmp_file = self.artifact_file.with_suffix(".joblib.tmp")
            joblib.dump(payload, tmp_file)
            os.replace(tmp_file, self.artifact_file)
            self._dirty = False
            self._last_save = time.monotonic()
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None

    def flush(self) -> None:
        """
        Write the model if online updates have changed it since the last save.
        """
        with self._lock:
            if self._dirty:
                self.save()

    def _mark_dirty(self) -> None:
        """
        Record an in-memory model change and save if the interval has passed.
        Must be called with ``self._lock`` held.
        """
        self._dirty = True
        elapsed = time.monotonic() - self._last_save
        if elapsed >= self.save_interval_seconds:
            self.save()
        elif self._flush_timer is None:
            self._arm_flush_timer(self.save_interval_seconds - elapsed)

    def _arm_flush_timer(self, delay: float) -> None:
        """
        Start the one-shot write timer. Must be called with ``self._lock`` held.
        """
        timer = threading.Timer(delay, self._timed_flush)
        timer.daemon = True
        self._flush_timer = timer
        timer.start()

    def _timed_flush(self) -> None:
        """
        Timer callback: write updates that arrived after the last save.
        """
        with self._lock:
            # cancel() cannot stop a callback that is already waiting for the
            # lock. If a save has since cleared or replaced this timer, it is
            # stale: leave the state, and any replacement timer, alone.
            if threading.current_thread() is not self._flush_timer:
                return
            self._flush_timer = None
            if not self._dirty:
                return
            try:
                self.save()
            except Exception:
                # No later request may come along to write this update, so
                # try again after another interval rather than drop it.
                logger.exception(
                    "Background model save failed; retrying in %.0fs",
                    self.save_interval_seconds,
                )
                self._arm_flush_timer(self.save_interval_seconds)

    def encode_query(self, query: str) -> np.ndarray:
        """
        Embed a query once so one request can reuse it for prediction, the
        user-embedding update and the online update.
        :param query: Query text.
        :return: 1D embedding vector.
        """
        return self._encode_texts([query])[0]

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """
        Encode text samples using the sentence embedding model.
        :param texts: Input text samples.
        :return: 2D embedding matrix.
        """
        if not texts:
            return np.zeros((0, self.embedding_dimensions), dtype=np.float64)

        vectors = self.embedding_model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float64)

    def train_initial_model(self) -> None:
        """
        Train the initial model using the seed corpus.
        """
        samples = build_seed_corpus()
        texts = [text for text, _ in samples]
        labels = np.array([label for _, label in samples])

        x_matrix = self._encode_texts(texts)
        # Fit a fresh copy and swap it in, so requests keep using the old model
        # instead of a half-trained one while /retrain runs.
        classifier = clone(self.classifier)
        classifier.fit(x_matrix, labels)

        with self._lock:
            self.classifier = classifier
            self.is_trained = True
            self.save()

    def _normalize_vector(self, vector: np.ndarray) -> np.ndarray:
        """
        Normalize a dense vector to unit length.
        :param vector: Dense vector.
        :return: Unit-normalized vector.
        """
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            return np.zeros_like(vector, dtype=np.float64)
        return vector.astype(np.float64) / norm

    def _encode_query_embedding(self, query: str) -> np.ndarray:
        """
        Encode a query into a normalized dense embedding vector.
        :param query: Query text.
        :return: Dense normalized embedding.
        """
        dense = self._encode_texts([query])[0]
        return self._normalize_vector(dense)

    def _build_category_prototypes(self) -> Dict[str, np.ndarray]:
        """
        Build normalized prototype vectors for each category.
        :return: Mapping of category to prototype vector.
        """
        grouped_texts: Dict[str, List[str]] = {
            category: [] for category in self.categories}

        for category, payload in TAXONOMY.items():
            grouped_texts.setdefault(category, [])
            grouped_texts[category].extend(payload.get("training_queries", []))
            grouped_texts[category].extend(payload.get("tags", []))

        for text, label in build_seed_corpus():
            grouped_texts.setdefault(label, [])
            grouped_texts[label].append(text)

        prototypes: Dict[str, np.ndarray] = {}
        for category in self.categories:
            texts = grouped_texts.get(category, [])
            if not texts:
                prototypes[category] = np.zeros(
                    self.embedding_dimensions, dtype=np.float64)
                continue

            dense = self._encode_texts(texts)
            mean_vector = dense.mean(axis=0)
            prototypes[category] = self._normalize_vector(mean_vector)

        return prototypes

    def predict_proba(
        self, query: str, embedding: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Predict the category probabilities for a given query.
        :param query: The search query to classify.
        :param embedding: Precomputed ``encode_query(query)``, if available.
        :return: A dictionary mapping categories to their predicted probabilities.
        """
        if not self.is_trained:
            self.train_initial_model()

        x_matrix = (self._encode_texts([query]) if embedding is None
                    else np.asarray(embedding, dtype=np.float64).reshape(1, -1))
        with self._lock:
            probabilities = self.classifier.predict_proba(x_matrix)[0]
            # predict_proba columns follow classifier.classes_ (sorted by
            # sklearn), not self.categories; pair them with the right labels.
            labels = [str(label) for label in self.classifier.classes_]

        paired = sorted(zip(labels, probabilities),
                        key=lambda item: item[1], reverse=True)
        total = sum(value for _, value in paired) or 1.0
        return {category: float(value / total) for category, value in paired}

    def _partial_fit_one(
        self,
        x_base: np.ndarray,
        category: str,
        sample_weight: float,
        classifier: Optional[MLPClassifier] = None,
    ) -> None:
        """
        Apply one weighted example to ``classifier`` (default: the live model,
        in which case ``self._lock`` must be held).
        """
        target = self.classifier if classifier is None else classifier
        repeat_count = max(1, int(round(max(0.1, sample_weight) * 4)))
        x_matrix = np.repeat(x_base.reshape(1, -1), repeat_count, axis=0)
        y = np.array([category] * repeat_count)
        if hasattr(target, "classes_"):
            target.partial_fit(x_matrix, y)
        else:
            target.partial_fit(
                x_matrix, y, classes=np.array(self.categories))

    def online_update(
        self,
        query: str,
        category: str,
        sample_weight: float = 0.5,
        embedding: Optional[np.ndarray] = None,
    ) -> None:
        """
        Update the model online with a new query and its corresponding category.
        :param query: The search query to update the model with.
        :param category: The category of the query.
        :param sample_weight: The weight of the sample for online learning.
        :param embedding: Precomputed ``encode_query(query)``, if available.
        """
        if category not in self.categories:
            return

        if not self.is_trained:
            self.train_initial_model()

        x_base = self.encode_query(query) if embedding is None else np.asarray(embedding, dtype=np.float64)

        with self._lock:
            self._partial_fit_one(x_base, category, sample_weight)
            self._mark_dirty()

    def replay_feedback(self, examples: Iterable[Tuple[str, str, float]]) -> int:
        """
        Apply stored feedback examples in order, as ``online_update`` would,
        but embed them in one batch and write the model once at the end.
        :param examples: ``(query, category, sample_weight)`` tuples.
        :return: Number of examples applied.
        """
        usable = [(query, category, weight) for query, category, weight in examples
                  if category in self.categories]
        if not usable:
            return 0
        if not self.is_trained:
            self.train_initial_model()

        x_matrix = self._encode_texts([query for query, _, _ in usable])
        # As in train_initial_model: fit a copy and swap it in, so /search and
        # /feedback keep using the current model instead of waiting on the
        # lock (or seeing a half-replayed model) while every example is fitted.
        with self._lock:
            classifier = copy.deepcopy(self.classifier)
        for x_base, (_, category, weight) in zip(x_matrix, usable):
            self._partial_fit_one(x_base, category, weight, classifier=classifier)
        with self._lock:
            self.classifier = classifier
            self.save()
        return len(usable)

    def update_user_embedding(
        self,
        user_vector: Sequence[float],
        query: str,
        decay: float = 0.95,
        learning_rate: float = 0.05,
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[float]:
        """
        Apply an embedding update from a query to the persistent user vector.
        :param user_vector: Existing user embedding vector.
        :param query: Query text to encode as an embedding delta.
        :param decay: Exponential decay factor for historical behavior.
        :param learning_rate: Update strength for the new query vector.
        :param query_embedding: Precomputed ``encode_query(query)``, if available.
        :return: Updated normalized user embedding vector.
        """
        clipped_decay = min(max(decay, 0.0), 1.0)
        clipped_learning = min(max(learning_rate, 0.0), 1.0)

        base = np.zeros(self.embedding_dimensions, dtype=np.float64)
        source = np.array(list(user_vector), dtype=np.float64)
        usable = min(source.shape[0], self.embedding_dimensions)
        if usable > 0:
            base[:usable] = source[:usable]

        base = self._normalize_vector(base)
        if query_embedding is None:
            query_vector = self._encode_query_embedding(query)
        else:
            query_vector = self._normalize_vector(np.asarray(query_embedding, dtype=np.float64))

        updated = clipped_decay * base + clipped_learning * query_vector
        return self._normalize_vector(updated).tolist()

    def category_probabilities_from_user_embedding(self, user_vector: Sequence[float]) -> Dict[str, float]:
        """
        Convert a user embedding into category probabilities via cosine similarity.
        :param user_vector: Current user embedding vector.
        :return: Category probability map.
        """
        base = np.zeros(self.embedding_dimensions, dtype=np.float64)
        source = np.array(list(user_vector), dtype=np.float64)
        usable = min(source.shape[0], self.embedding_dimensions)
        if usable > 0:
            base[:usable] = source[:usable]

        normalized_user = self._normalize_vector(base)
        if float(np.linalg.norm(normalized_user)) <= 1e-8:
            uniform = 1.0 / max(len(self.categories), 1)
            return {category: uniform for category in self.categories}

        raw_scores: Dict[str, float] = {}
        for category in self.categories:
            prototype = self.category_prototypes.get(category)
            if prototype is None:
                raw_scores[category] = 0.0
                continue
            similarity = float(np.dot(normalized_user, prototype))
            raw_scores[category] = max(similarity, 0.0)

        total = sum(raw_scores.values())
        if total <= 1e-12:
            uniform = 1.0 / max(len(self.categories), 1)
            return {category: uniform for category in self.categories}

        return {category: (score / total) for category, score in raw_scores.items()}
