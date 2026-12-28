"""Small CPU inference models. Only public model files are cached on disk."""

from pathlib import Path
import os
import tempfile
import threading
import requests
import numpy as np

REVISIONS = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
BGE = ("Xenova/bge-m3", "Xenova/bge-reranker-base")
REVISION_MINI = tuple(REVISIONS)
REVISIONS.update(
    {
        BGE[0]: "4de13258303883538bd53b696b452bf8099f0858",
        BGE[1]: "280bcc27a84e0b898c251e06fddb25171bd9b101",
    }
)
LOCK = threading.RLock()


def artifact(repo, name):
    root = (
        Path(
            os.environ.get(
                "DOCUMIND_CACHE", Path(tempfile.gettempdir()) / "documind-models"
            )
        )
        / REVISIONS[repo]
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / Path(name).name
    with LOCK:
        if not path.exists():
            with requests.get(
                f"https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{name}",
                stream=True,
                timeout=(10, 100),
            ) as response:
                response.raise_for_status()
                with path.with_suffix(".part").open("wb") as out:
                    for b in response.iter_content(1024 * 256):
                        out.write(b)
                path.with_suffix(".part").replace(path)
    return path


class Encoder:
    def __init__(self, repo, limit):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.cls = repo == BGE[0]
        self.tokenizer = Tokenizer.from_file(str(artifact(repo, "tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=limit)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("[PAD]")
            or self.tokenizer.token_to_id("<pad>")
            or 0
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(
                artifact(
                    repo,
                    "onnx/model_quantized.onnx"
                    if repo in BGE
                    else "onnx/model_quint8_avx2.onnx",
                )
            ),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, items):
        result = []
        for i in range(0, len(items), 8):
            batch = self.tokenizer.encode_batch(items[i : i + 8])
            fields = {
                "input_ids": "ids",
                "attention_mask": "attention_mask",
                "token_type_ids": "type_ids",
            }
            feed = {
                v.name: np.array(
                    [getattr(x, fields[v.name]) for x in batch], dtype=np.int64
                )
                for v in self.session.get_inputs()
            }
            output = self.session.run(None, feed)[0]
            if output.ndim == 3:
                mask = feed["attention_mask"][:, :, None].astype("float32")
                output = (
                    output[:, 0, :]
                    if self.cls
                    else (output * mask).sum(1) / mask.sum(1)
                )
                output /= np.maximum(
                    np.linalg.norm(output, axis=1, keepdims=True), 1e-9
                )
            result.append(output)
        return np.concatenate(result)


def load_models(profile=None):
    if (profile or os.getenv("DOCUMIND_PROFILE", "compact")) == "bge":
        return Encoder(BGE[0], 256), Encoder(BGE[1], 384)
    dense, rerank = REVISION_MINI
    return Encoder(dense, 192), Encoder(rerank, 320)
