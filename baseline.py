"""A small, standalone pairwise baseline for the public example."""

import csv
import json


def read_pairs(path):
    pairs = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"drug_id", "disease_id", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected CSV columns drug_id, disease_id, and label.")
        for row in reader:
            drug = (row["drug_id"] or "").strip()
            disease = (row["disease_id"] or "").strip()
            label = (row["label"] or "").strip()
            if not drug or not disease or label not in {"0", "1"}:
                raise ValueError(f"Expected nonempty IDs and label 0 or 1 at line {reader.line_num}.")
            if (drug, disease) in seen:
                raise ValueError(f"Duplicate drug-disease pair at line {reader.line_num}.")
            seen.add((drug, disease))
            pairs.append((drug, disease, int(label)))
    return pairs


def demo_split():
    from sklearn.model_selection import train_test_split

    pairs = [(f"drug_{i}", f"disease_{j}", int(i + j >= 9))
             for i in range(8) for j in range(10)]
    return train_test_split(pairs, test_size=0.25, random_state=42,
                            stratify=[label for _, _, label in pairs])


def train(pairs, output, demo):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    labels = [label for _, _, label in pairs]
    if set(labels) != {0, 1}:
        raise ValueError("Training pairs must contain both labels 0 and 1.")
    vectorizer = DictVectorizer()
    features = vectorizer.fit_transform([{"drug": drug, "disease": disease}
                                         for drug, disease, _ in pairs])
    model = LogisticRegression(max_iter=500).fit(features, labels)
    state = {"model": "pairwise_logistic_regression", "demo": demo,
             "intercept": float(model.intercept_[0]),
             "weights": dict(zip(vectorizer.get_feature_names_out(), model.coef_[0].tolist()))}
    output.mkdir(parents=True, exist_ok=False)
    path = output / "model.json"
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"Trained the pairwise baseline on {len(pairs)} pairs. Saved {path}")


def predict(pairs, run, demo):
    state = json.loads((run / "model.json").read_text(encoding="utf-8"))
    if state.get("model") != "pairwise_logistic_regression" or state.get("demo") != demo:
        raise ValueError("Run directory does not contain a checkpoint for this mode.")
    weights = state["weights"]
    scores = [state["intercept"] + weights.get(f"drug={drug}", 0.0)
              + weights.get(f"disease={disease}", 0.0) for drug, disease, _ in pairs]
    return [label for _, _, label in pairs], scores
