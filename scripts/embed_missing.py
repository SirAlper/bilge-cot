"""Embed ONLY missing pool question IDs and write a new merged embeddings directory.

Never modifies the existing `.npy` / `ids.json` files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from bilgecot.data.pool import load_yaml_config


def select_device(
    *,
    cuda_available: bool | None = None,
    mps_available: bool | None = None,
) -> str:
    """Pick execution device in priority order: cuda > mps > cpu."""
    if cuda_available is None or mps_available is None:
        import torch

        if cuda_available is None:
            cuda_available = bool(torch.cuda.is_available())
        if mps_available is None:
            mps_fn = getattr(getattr(torch, "backends", None), "mps", None)
            mps_available = bool(mps_fn and mps_fn.is_available())
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"


def _default_encoder_factory(model_id: str, device: str, *, trust_remote_code: bool = True) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, trust_remote_code=trust_remote_code, device=device)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def embed_missing_records(
    *,
    questions_path: Path,
    embeddings_path: Path,
    embedding_ids_path: Path,
    embedding_cfg: dict[str, Any],
    out_dir: Path,
    max_missing: int = 200,
    encoder_factory: Callable[[str, str], Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Encode only IDs present in `questions_path` but absent from `embedding_ids_path`."""
    existing_arr = np.load(embeddings_path)
    existing_ids = [str(x) for x in json.loads(Path(embedding_ids_path).read_text(encoding="utf-8"))]
    if existing_arr.shape[0] != len(existing_ids):
        raise ValueError(
            f"Existing embeddings rows ({existing_arr.shape[0]}) != len(existing_ids) ({len(existing_ids)})."
        )
    if not np.isfinite(existing_arr).all():
        raise ValueError("Existing embeddings contain NaN or inf values.")

    seen_ids = set(existing_ids)
    missing_ids: list[str] = []
    missing_texts: list[str] = []
    with Path(questions_path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            row = json.loads(s)
            rid = str(row["id"])
            if rid not in seen_ids:
                seen_ids.add(rid)
                missing_ids.append(rid)
                missing_texts.append(str(row.get("question") or ""))

    if len(missing_ids) > max_missing:
        preview = ", ".join(missing_ids[:5])
        raise ValueError(
            f"{len(missing_ids)} missing IDs exceed max_missing limit ({max_missing}); e.g. {preview}."
        )

    chosen_device = device or select_device()
    model_id = str(embedding_cfg["model_id"])
    prompt_name = embedding_cfg.get("prompt_name", "sts")
    max_seq_length = int(embedding_cfg.get("max_seq_length", 512))
    batch_size = int(embedding_cfg.get("batch_size", 16))
    trust_remote_code = bool(embedding_cfg.get("trust_remote_code", True))

    if missing_ids:
        factory = encoder_factory or _default_encoder_factory
        encoder = factory(model_id, chosen_device, trust_remote_code=trust_remote_code)
        encoder.max_seq_length = max_seq_length
        new_embs = np.asarray(
            encoder.encode(
                missing_texts,
                prompt_name=prompt_name,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
        if new_embs.ndim != 2 or new_embs.shape[0] != len(missing_ids):
            raise ValueError(
                f"Unexpected encoded shape {new_embs.shape} for {len(missing_ids)} missing records."
            )
        if new_embs.shape[1] != existing_arr.shape[1]:
            raise ValueError(
                f"Encoded dim ({new_embs.shape[1]}) != existing dim ({existing_arr.shape[1]})."
            )
        if not np.isfinite(new_embs).all():
            raise ValueError("Newly encoded embeddings contain NaN or inf values.")
        new_embs = _l2_normalize(new_embs).astype(existing_arr.dtype, copy=False)
        merged_arr = np.concatenate([existing_arr, new_embs], axis=0)
        merged_ids = existing_ids + missing_ids
    else:
        merged_arr = np.array(existing_arr, copy=True)
        merged_ids = list(existing_ids)

    if not np.isfinite(merged_arr).all():
        raise ValueError("Merged embeddings contain NaN or inf values.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_emb = out_path / "pool_embeddings.npy"
    out_ids = out_path / "pool_embedding_ids.json"
    np.save(out_emb, merged_arr)
    out_ids.write_text(json.dumps(merged_ids, ensure_ascii=False), encoding="utf-8")

    return {
        "added_count": len(missing_ids),
        "total_count": len(merged_ids),
        "device": chosen_device,
        "out_embeddings": str(out_emb),
        "out_ids": str(out_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed only missing pool IDs into a new output directory.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/processed/pool_questions_for_kaggle.jsonl"),
    )
    parser.add_argument(
        "--pool-embeddings",
        type=Path,
        default=Path("data/kaggle/pool_v1/pool_embeddings.npy"),
    )
    parser.add_argument(
        "--pool-embedding-ids",
        type=Path,
        default=Path("data/kaggle/pool_v1/pool_embedding_ids.json"),
    )
    parser.add_argument("--pool-config", type=Path, default=Path("configs/pool.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/kaggle/pool_v1b/"))
    parser.add_argument("--max-missing", type=int, default=200)
    args = parser.parse_args()

    pool_cfg = load_yaml_config(args.pool_config)
    emb_cfg = dict(pool_cfg["embedding"])

    res = embed_missing_records(
        questions_path=args.questions,
        embeddings_path=args.pool_embeddings,
        embedding_ids_path=args.pool_embedding_ids,
        embedding_cfg=emb_cfg,
        out_dir=args.out,
        max_missing=args.max_missing,
    )
    print(
        f"Added {res['added_count']:,} missing embeddings (total={res['total_count']:,}, "
        f"device={res['device']}) -> {res['out_embeddings']} & {res['out_ids']}"
    )


if __name__ == "__main__":
    main()
