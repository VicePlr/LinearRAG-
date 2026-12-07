import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict


def run_cmd(cmd):
    print(f"[CMD] {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def setup_environment():
    run_cmd(f"{sys.executable} -m pip install -q spacy-transformers huggingface_hub")
    run_cmd(f"{sys.executable} -m spacy download en_core_web_trf")


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return

    work_repo = "/tmp/LinearRAG_exp"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 -b exp/innovation https://github.com/VicePlr/LinearRAG-.git {work_repo}")
    sys.path.insert(0, work_repo)

    import spacy
    import torch
    from huggingface_hub import hf_hub_download
    from src.subquery_dag import SyntacticDAGDecomposer

    torch.set_num_threads(os.cpu_count() or 4)
    nlp = spacy.load("en_core_web_trf")
    decomposer = SyntacticDAGDecomposer(nlp, max_hops=4)

    datasets = ["2wikimultihop", "hotpotqa", "musique", "medical"]
    report = {"benchmarks": {}, "showcase_examples": {}}

    for ds in datasets:
        q_file = hf_hub_download("Zly0523/linear-rag", f"{ds}/questions.json", repo_type="dataset", local_dir="/tmp/dataset")
        with open(q_file, "r", encoding="utf-8") as f:
            questions = json.load(f)

        q_texts = [q["question"] for q in questions]
        t0 = time.perf_counter()
        dags = decomposer.batch_decompose(q_texts, batch_size=64)
        elapsed = time.perf_counter() - t0

        type_counts = Counter(d.dag_type for d in dags)
        node_counts = Counter(len(d.nodes) for d in dags)
        layer_counts = Counter(len(d.topological_layers()) for d in dags)
        valid_count = sum(1 for d in dags if d.validate_acyclic())
        multihop_rate = sum(1 for d in dags if len(d.nodes) > 1) / len(dags) * 100.0

        by_gold_qtype = defaultdict(lambda: Counter())
        for q, d in zip(questions, dags):
            qt = q.get("question_type") or (str(q.get("id", "")).split("__")[0] if "__" in str(q.get("id", "")) else "default")
            by_gold_qtype[qt][f"{d.dag_type}(nodes={len(d.nodes)})"] += 1

        report["benchmarks"][ds] = {
            "num_questions": len(questions),
            "total_sec": round(elapsed, 2),
            "avg_ms_per_query": round(elapsed / len(questions) * 1000.0, 2),
            "valid_acyclic_pct": round(valid_count / len(questions) * 100.0, 2),
            "decomposed_multi_node_pct": round(multihop_rate, 2),
            "dag_type_distribution": dict(type_counts),
            "num_nodes_distribution": {str(k): v for k, v in sorted(node_counts.items())},
            "num_layers_distribution": {str(k): v for k, v in sorted(layer_counts.items())},
            "by_dataset_question_subtype": {k: dict(v) for k, v in by_gold_qtype.items()},
        }

        # Collect diverse showcase examples per dataset
        seen_types = set()
        examples = []
        for q, d in zip(questions, dags):
            sig = (d.dag_type, len(d.nodes), q.get("question_type", ""))
            if sig not in seen_types and len(examples) < 8:
                seen_types.add(sig)
                d_dict = d.to_dict()
                d_dict["gold_answer"] = q.get("answer")
                d_dict["gold_question_type"] = q.get("question_type", "")
                examples.append(d_dict)
        report["showcase_examples"][ds] = examples
        print(f"[{ds}] Done in {elapsed:.2f}s | Multi-node={multihop_rate:.1f}% | Types={dict(type_counts)}", flush=True)

    with open("/kaggle/working/dag_decomposer_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["benchmarks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
