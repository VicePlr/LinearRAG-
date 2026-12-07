import json
import os
import subprocess
import sys
import time
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

PRESETS = {
    "hotpotqa": {
        "spacy_model": "en_core_web_trf",
        "max_iterations": 3,
        "passage_ratio": 0.05,
        "iteration_threshold": 0.4,
        "top_k_sentence": 1,
        "paper_contain_acc": 64.30,
        "paper_gpt_acc": 66.50,
        "paper_dpr_top5_contain": 55.70,
    },
    "musique": {
        "spacy_model": "en_core_web_trf",
        "max_iterations": 5,
        "passage_ratio": 2.0,
        "iteration_threshold": 0.1,
        "top_k_sentence": 4,
        "paper_contain_acc": 33.90,
        "paper_gpt_acc": 37.00,
        "paper_dpr_top5_contain": 26.10,
    },
    "medical": {
        "spacy_model": "en_core_sci_scibert",
        "max_iterations": 3,
        "passage_ratio": 1.5,
        "iteration_threshold": 0.5,
        "top_k_sentence": 1,
        "paper_contain_acc": None,
        "paper_gpt_acc": 63.72,
        "paper_dpr_top5_contain": None,
    },
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "of", "off", "over", "under", "and", "or", "but",
    "as", "such", "that", "this", "these", "those", "it", "its", "most", "can"
}


def run_cmd(cmd):
    print(f"[CMD] {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def setup_environment():
    run_cmd(f"{sys.executable} -m pip install -q python-igraph spacy-transformers huggingface_hub conllu pysbd joblib")
    run_cmd(f"{sys.executable} -m spacy download en_core_web_trf")
    run_cmd(
        f"{sys.executable} -m pip install -q --no-deps scispacy "
        f"https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz"
    )


def has_answer(gold_answer, passages_k, normalize_fn):
    if not gold_answer or not str(gold_answer).strip():
        return 0
    ng = normalize_fn(str(gold_answer))
    if not ng:
        return 0
    return 1 if ng in normalize_fn(" ".join(passages_k)) else 0


def token_recall(gold_text, passages_k, normalize_fn):
    tokens = [t for t in normalize_fn(str(gold_text)).split() if t not in STOPWORDS]
    if not tokens:
        return 0.0
    doc_tokens = set(normalize_fn(" ".join(passages_k)).split())
    return sum(1 for t in tokens if t in doc_tokens) / len(tokens)


def run_ds(ds_name, preset, embedding_model, hf_hub_download, LinearRAGConfig, LinearRAG, normalize_answer):
    import numpy as np
    import torch

    chunks_file = hf_hub_download("Zly0523/linear-rag", f"{ds_name}/chunks.json", repo_type="dataset", local_dir="/tmp/dataset")
    questions_file = hf_hub_download("Zly0523/linear-rag", f"{ds_name}/questions.json", repo_type="dataset", local_dir="/tmp/dataset")
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]

    safe_max_workers = max(1, len(passages) // 24)
    config = LinearRAGConfig(
        dataset_name=ds_name,
        embedding_model=embedding_model,
        spacy_model=preset["spacy_model"],
        working_dir="/tmp/import",
        batch_size=128,
        max_workers=safe_max_workers,
        llm_model=None,
        retrieval_top_k=5,
        max_iterations=preset["max_iterations"],
        iteration_threshold=preset["iteration_threshold"],
        passage_ratio=preset["passage_ratio"],
        top_k_sentence=preset["top_k_sentence"],
        use_vectorized_retrieval=False,
    )

    rag = LinearRAG(global_config=config)
    t_idx = time.perf_counter()
    rag.index(passages)
    idx_sec = time.perf_counter() - t_idx

    t_ret = time.perf_counter()
    res = rag.retrieve(questions)
    ret_sec = time.perf_counter() - t_ret

    q_embs = embedding_model.encode([q["question"] for q in questions], normalize_embeddings=True, show_progress_bar=False, batch_size=128)
    dpr_sims = np.dot(q_embs, rag.passage_embeddings.T)
    dpr_top5 = np.argsort(dpr_sims, axis=1)[:, ::-1][:, :5]

    n = len(questions)
    lin_hits = {1: 0, 3: 0, 5: 0}
    dpr_hits = {1: 0, 3: 0, 5: 0}
    lin_tok_rec5, dpr_tok_rec5 = [], []

    for idx, (q, r) in enumerate(zip(questions, res)):
        ans = q["answer"]
        lin_p = r["sorted_passage"]
        dpr_p = [rag.passage_embedding_store.texts[i] for i in dpr_top5[idx]]
        for k in (1, 3, 5):
            lin_hits[k] += has_answer(ans, lin_p[:k], normalize_answer)
            dpr_hits[k] += has_answer(ans, dpr_p[:k], normalize_answer)
        lin_tok_rec5.append(token_recall(ans, lin_p[:5], normalize_answer))
        dpr_tok_rec5.append(token_recall(ans, dpr_p[:5], normalize_answer))

    return {
        "dataset": ds_name,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "indexing_sec": round(idx_sec, 2),
        "retrieval_avg_ms": round(ret_sec / n * 1000, 2),
        "linearrag_answer_hit": {f"hit@{k}": round(lin_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "vanilla_dpr_answer_hit": {f"hit@{k}": round(dpr_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "answer_token_recall@5": {
            "linearrag": round(sum(lin_tok_rec5) / n * 100, 2),
            "vanilla_dpr": round(sum(dpr_tok_rec5) / n * 100, 2),
        },
    }


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return

    work_repo = "/tmp/LinearRAG"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 https://github.com/DEEP-PolyU/LinearRAG.git {work_repo}")
    sys.path.insert(0, work_repo)

    import spacy
    import torch
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    from src.config import LinearRAGConfig
    from src.LinearRAG import LinearRAG
    from src.utils import normalize_answer, setup_logging

    os.makedirs("/kaggle/working/logs", exist_ok=True)
    setup_logging("/kaggle/working/logs/gpu_hp_msq.log")
    try:
        spacy.prefer_gpu()
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    out = {}
    for ds in ["hotpotqa", "musique", "medical"]:
        out[ds] = run_ds(ds, PRESETS[ds], embedding_model, hf_hub_download, LinearRAGConfig, LinearRAG, normalize_answer)
        with open("/kaggle/working/gpu_hp_msq_summary.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
