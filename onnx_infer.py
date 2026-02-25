import onnxruntime as ort
import numpy as np
import json


class SignONNX:
    def __init__(self, model_path, labels_path, mean_path, std_path):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )

        with open(labels_path) as f:
            self.labels = json.load(f)

        self.mean = np.load(mean_path)
        self.std = np.load(std_path)

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _softmax(self, logits):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, features, threshold=0.6, top_k=3):
        if features.shape[0] != 158:
            return "Invalid", 0.0, []

        x = (features - self.mean) / self.std
        x = x.astype(np.float32)[None, :]

        logits = self.session.run(
            [self.output_name],
            {self.input_name: x},
        )[0]

        probs = self._softmax(logits)
        top_indices = np.argsort(probs[0])[::-1][:top_k]

        results = [
            (self.labels[str(i)], float(probs[0, i]))
            for i in top_indices
        ]

        best_label, best_conf = results[0]

        if best_conf < threshold:
            return "Unknown", best_conf, results

        return best_label, best_conf, results