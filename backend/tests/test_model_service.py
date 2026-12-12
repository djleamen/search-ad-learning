"""Model service robustness: corrupt artifacts and concurrent online updates.

sentence-transformers (and torch) are stubbed with a tiny deterministic
embedder so this runs in CI in seconds.
"""
import hashlib
import sys
import threading
import types

import joblib
import numpy as np


class _FakeEmbedder:
    def __init__(self, _name):
        pass

    @staticmethod
    def get_sentence_embedding_dimension():
        return 16

    @staticmethod
    def encode(texts, **_kwargs):
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()[:16]
            rows.append(np.frombuffer(digest, dtype=np.uint8).astype(np.float64) / 255.0)
        return np.vstack(rows)


sys.modules.setdefault(
    "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeEmbedder)
)

import backend.model_service as model_service_module  # noqa: E402
from backend.model_service import TaxonomyModelService  # noqa: E402
from backend.taxonomy_data import CATEGORY_LIST, build_seed_corpus  # noqa: E402


def _small_seed_corpus(per_category=3):
    """A few samples per category: same classes, a fraction of the fit time."""
    kept, seen = [], {}
    for text, label in build_seed_corpus():
        if seen.get(label, 0) < per_category:
            kept.append((text, label))
            seen[label] = seen.get(label, 0) + 1
    return kept


model_service_module.build_seed_corpus = _small_seed_corpus


def test_corrupt_artifact_retrains_instead_of_crashing(tmp_path):
    (tmp_path / "taxonomy_model.joblib").write_bytes(b"\x80\x04truncated")
    service = TaxonomyModelService(artifact_dir=tmp_path)
    assert service.is_trained
    assert "classifier" in joblib.load(tmp_path / "taxonomy_model.joblib")


def test_concurrent_updates_and_predictions_stay_consistent(tmp_path):
    service = TaxonomyModelService(artifact_dir=tmp_path)
    errors = []

    def worker(n):
        try:
            for i in range(10):
                category = CATEGORY_LIST[(n + i) % len(CATEGORY_LIST)]
                service.online_update(f"query {n} {i}", category, sample_weight=0.5)
                probs = service.predict_proba(f"query {n} {i}")
                assert abs(sum(probs.values()) - 1.0) < 1e-6
        except Exception as error:  # pylint: disable=broad-except
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert "classifier" in joblib.load(tmp_path / "taxonomy_model.joblib")
    assert not list(tmp_path.glob("*.tmp"))


def _count_saves(service):
    calls = []
    original = service.save

    def counting_save():
        calls.append(1)
        original()

    service.save = counting_save
    return calls


def test_online_updates_are_written_at_most_once_per_interval(tmp_path):
    service = TaxonomyModelService(artifact_dir=tmp_path)
    service.save_interval_seconds = 3600
    saves = _count_saves(service)

    for i in range(5):
        service.online_update(f"query {i}", CATEGORY_LIST[i], sample_weight=0.5)
    assert saves == []

    service.flush()
    assert len(saves) == 1
    service.flush()  # nothing new to write
    assert len(saves) == 1


def test_zero_interval_writes_every_update(tmp_path):
    service = TaxonomyModelService(artifact_dir=tmp_path)
    service.save_interval_seconds = 0
    saves = _count_saves(service)

    service.online_update("query", CATEGORY_LIST[0])
    service.online_update("query", CATEGORY_LIST[1])
    assert len(saves) == 2


def test_replay_feedback_embeds_in_one_batch_and_writes_once(tmp_path):
    service = TaxonomyModelService(artifact_dir=tmp_path)
    saves = _count_saves(service)
    batches = []
    original_encode = service._encode_texts
    service._encode_texts = lambda texts: (batches.append(len(texts)), original_encode(texts))[1]

    examples = [(f"feedback {i}", CATEGORY_LIST[i % 4], 1.0) for i in range(12)]
    examples.append(("ignored", "/Not A Category", 1.0))

    assert service.replay_feedback(examples) == 12
    assert batches == [12]
    assert len(saves) == 1


def test_probabilities_are_paired_with_the_classifiers_labels(tmp_path):
    """predict_proba columns follow classifier.classes_, whatever the order of
    service.categories (e.g. a taxonomy edited out of alphabetical order)."""
    service = TaxonomyModelService(artifact_dir=tmp_path)
    service.categories = list(reversed(service.categories))

    query = "cheap flights to toronto"
    probabilities = service.predict_proba(query)
    predicted = service.classifier.predict(service._encode_texts([query]))[0]

    assert max(probabilities, key=probabilities.get) == predicted


def test_shared_embedding_matches_encoding_inside_each_call(tmp_path):
    service = TaxonomyModelService(artifact_dir=tmp_path)
    query = "best hiking boots"
    embedding = service.encode_query(query)

    assert service.predict_proba(query, embedding=embedding) == service.predict_proba(query)
    user = [0.1] * service.embedding_dimensions
    assert service.update_user_embedding(user, query, query_embedding=embedding) == \
        service.update_user_embedding(user, query)
