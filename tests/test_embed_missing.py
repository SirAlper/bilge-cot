"""Unit tests for scripts/embed_missing.py using a fake encoder (no model download)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class _FakeEncoder:
    def __init__(self, *, dims: int = 4, return_nan: bool = False) -> None:
        self.dims = dims
        self.return_nan = return_nan
        self.max_seq_length: int | None = None
        self.calls: list[dict[str, object]] = []

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(
            {
                "texts": list(texts),
                "prompt_name": prompt_name,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
            }
        )
        arr = np.zeros((len(texts), self.dims), dtype=np.float32)
        for i in range(len(texts)):
            arr[i, i % self.dims] = 3.0
            arr[i, (i + 1) % self.dims] = 4.0
        if self.return_nan:
            arr[0, 0] = np.nan
        return arr


def _write_inputs(tmp_path: Path, q_rows: list[dict], emb_ids: list[str], emb_arr: np.ndarray) -> tuple[Path, Path, Path]:
    q_path = tmp_path / "pool_questions_for_kaggle.jsonl"
    q_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in q_rows) + "\n", encoding="utf-8")
    emb_path = tmp_path / "pool_embeddings.npy"
    ids_path = tmp_path / "pool_embedding_ids.json"
    np.save(emb_path, emb_arr)
    ids_path.write_text(json.dumps(emb_ids), encoding="utf-8")
    return q_path, emb_path, ids_path


def test_select_device_priority_cuda_mps_cpu() -> None:
    import embed_missing

    assert embed_missing.select_device(cuda_available=True, mps_available=True) == "cuda"
    assert embed_missing.select_device(cuda_available=False, mps_available=True) == "mps"
    assert embed_missing.select_device(cuda_available=False, mps_available=False) == "cpu"


def test_embed_missing_encodes_only_missing_and_preserves_old_files(tmp_path: Path) -> None:
    import embed_missing

    old_arr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    q_rows = [
        {"id": "q1", "question": "Birinci soru"},
        {"id": "q2", "question": "İkinci soru"},
        {"id": "q3", "question": "Eksik soru A"},
        {"id": "q4", "question": "Eksik soru B"},
    ]
    q_path, emb_path, ids_path = _write_inputs(tmp_path, q_rows, ["q1", "q2"], old_arr)
    old_emb_bytes = emb_path.read_bytes()
    old_ids_bytes = ids_path.read_bytes()

    out_dir = tmp_path / "out_v1b"
    fake = _FakeEncoder(dims=4)
    factory_calls: list[dict[str, object]] = []

    def _recording_factory(model_id: str, device: str, *, trust_remote_code: bool = False):
        factory_calls.append(
            {"model_id": model_id, "device": device, "trust_remote_code": trust_remote_code}
        )
        return fake

    emb_cfg = {
        "model_id": "dummy/emb",
        "prompt_name": "sts",
        "max_seq_length": 512,
        "batch_size": 16,
        "trust_remote_code": True,
    }

    result = embed_missing.embed_missing_records(
        questions_path=q_path,
        embeddings_path=emb_path,
        embedding_ids_path=ids_path,
        embedding_cfg=emb_cfg,
        out_dir=out_dir,
        max_missing=200,
        encoder_factory=_recording_factory,
        device="cpu",
    )

    assert result["added_count"] == 2
    assert factory_calls == [
        {"model_id": "dummy/emb", "device": "cpu", "trust_remote_code": True}
    ]
    assert fake.max_seq_length == 512
    assert len(fake.calls) == 1
    assert fake.calls[0]["texts"] == ["Eksik soru A", "Eksik soru B"]
    assert fake.calls[0]["prompt_name"] == "sts"
    assert fake.calls[0]["batch_size"] == 16

    # Old files untouched
    assert emb_path.read_bytes() == old_emb_bytes
    assert ids_path.read_bytes() == old_ids_bytes

    # New files contain old + L2-normalized new rows
    merged_arr = np.load(out_dir / "pool_embeddings.npy")
    merged_ids = json.loads((out_dir / "pool_embedding_ids.json").read_text(encoding="utf-8"))
    assert merged_ids == ["q1", "q2", "q3", "q4"]
    assert merged_arr.shape == (4, 4)
    assert np.allclose(merged_arr[:2], old_arr)
    assert np.allclose(np.linalg.norm(merged_arr[2:], axis=1), 1.0, atol=1e-6)


def test_embed_missing_enforces_max_missing_and_nan_guard(tmp_path: Path) -> None:
    import embed_missing

    old_arr = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    q_rows = [
        {"id": "q1", "question": "Var"},
        {"id": "q2", "question": "Eksik 1"},
        {"id": "q3", "question": "Eksik 2"},
    ]
    q_path, emb_path, ids_path = _write_inputs(tmp_path, q_rows, ["q1"], old_arr)

    called = False

    def _should_not_load(model_id: str, device: str, *, trust_remote_code: bool = False):
        nonlocal called
        called = True
        return _FakeEncoder(dims=4)

    with pytest.raises(ValueError, match="max_missing|exceed|limit"):
        embed_missing.embed_missing_records(
            questions_path=q_path,
            embeddings_path=emb_path,
            embedding_ids_path=ids_path,
            embedding_cfg={"model_id": "dummy", "prompt_name": "sts", "max_seq_length": 512, "batch_size": 16, "trust_remote_code": True},
            out_dir=tmp_path / "out_over",
            max_missing=1,
            encoder_factory=_should_not_load,
            device="cpu",
        )
    assert called is False

    # NaN output must raise ValueError and NOT write corrupt output files
    out_nan = tmp_path / "out_nan"
    with pytest.raises(ValueError, match="NaN|inf|finite"):
        embed_missing.embed_missing_records(
            questions_path=q_path,
            embeddings_path=emb_path,
            embedding_ids_path=ids_path,
            embedding_cfg={"model_id": "dummy", "prompt_name": "sts", "max_seq_length": 512, "batch_size": 16, "trust_remote_code": True},
            out_dir=out_nan,
            max_missing=10,
            encoder_factory=lambda model_id, device, *, trust_remote_code=False: _FakeEncoder(dims=4, return_nan=True),
            device="cpu",
        )
    assert not (out_nan / "pool_embeddings.npy").exists()


def test_embed_missing_zero_missing_skips_encoder(tmp_path: Path) -> None:
    import embed_missing

    old_arr = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    q_rows = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]
    q_path, emb_path, ids_path = _write_inputs(tmp_path, q_rows, ["q1", "q2"], old_arr)

    out_dir = tmp_path / "out_zero"
    result = embed_missing.embed_missing_records(
        questions_path=q_path,
        embeddings_path=emb_path,
        embedding_ids_path=ids_path,
        embedding_cfg={"model_id": "dummy", "prompt_name": "sts", "max_seq_length": 512, "batch_size": 16, "trust_remote_code": True},
        out_dir=out_dir,
        max_missing=200,
        encoder_factory=lambda *_, **__: (_ for _ in ()).throw(AssertionError("encoder must not load")),
        device="cpu",
    )
    assert result["added_count"] == 0
    assert np.allclose(np.load(out_dir / "pool_embeddings.npy"), old_arr)
    assert json.loads((out_dir / "pool_embedding_ids.json").read_text(encoding="utf-8")) == ["q1", "q2"]
