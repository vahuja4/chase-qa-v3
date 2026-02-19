"""
Flask Web Interface for Chase Q&A (V3 Pipeline)
"""

from flask import Flask, render_template, request, jsonify
import json as jsonlib
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from v2.selector import load_documents
from v3.pipeline import answer as v3_answer

app = Flask(__name__)

# Load documents once at startup
DOCUMENTS = load_documents("data/documents_with_metadata.json")
print(f"Loaded {len(DOCUMENTS)} documents")

# Load rubrics for judge scoring
RUBRICS = {}
rubrics_path = Path(__file__).parent / "eval" / "rubrics.json"
if rubrics_path.exists():
    with open(rubrics_path) as f:
        RUBRICS = jsonlib.load(f)
    print(f"Loaded {len(RUBRICS)} rubrics")

# Import judge scorer
sys.path.insert(0, str(Path(__file__).parent / "eval"))
from run_rubric_eval import score_answer


def build_conversation_history(conversation: list) -> list:
    """Convert frontend conversation format to rewriter format."""
    history = []
    for turn in conversation:
        history.append({"role": "user", "content": turn.get("query", "")})
        response = turn.get("response", {})
        if response.get("answer"):
            history.append({"role": "assistant", "content": response["answer"]})
        elif response.get("reason"):
            history.append({"role": "assistant", "content": response["reason"]})
    return history


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Process a query through V3 pipeline with optional judge scoring."""
    data = request.json
    query = data.get("query", "").strip()
    conversation = data.get("conversation", [])
    eval_id = data.get("eval_id")
    run_judge = data.get("run_judge", False)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    # Build conversation history for query rewriting
    history = build_conversation_history(conversation) if conversation else None

    # Run V3 pipeline
    result = v3_answer(
        query=query,
        documents=DOCUMENTS,
        conversation_history=history,
        skip_verification=True
    )

    # Run judge if requested and rubric exists
    if run_judge and eval_id and eval_id in RUBRICS:
        answer_text = result.get("answer", "")
        if answer_text and result.get("status") not in ("out_of_scope", "needs_clarification"):
            try:
                judge_result = score_answer(query, answer_text, RUBRICS[eval_id])
                result["judge"] = judge_result
            except Exception as e:
                result["judge_error"] = str(e)

    return jsonify(result)


@app.route("/api/eval-queries")
def get_eval_queries():
    """Return eval set queries with rubric availability."""
    eval_name = request.args.get("set", "test")
    filemap = {
        "test": "eval/test_eval_set.json",
        "dev": "eval/dev_eval_set.json",
    }
    filepath = filemap.get(eval_name)
    if not filepath or not Path(filepath).exists():
        return jsonify({"error": f"Eval set '{eval_name}' not found"}), 404

    with open(filepath) as f:
        eval_set = jsonlib.load(f)

    queries = []
    for entry in eval_set:
        eval_id = f"{eval_name}_Q{entry['id']}"
        q = {
            "id": entry["id"],
            "eval_id": eval_id,
            "query": entry["query"],
            "category": entry.get("category", []),
            "difficulty": entry.get("difficulty", ""),
            "expected_status": entry.get("expected_status"),
            "has_rubric": eval_id in RUBRICS,
        }
        if eval_id in RUBRICS:
            rubric = RUBRICS[eval_id]
            q["rubric"] = {
                "max_score": rubric["max_score"],
                "num_criteria": rubric["num_criteria"],
                "criteria": rubric["criteria"],
            }
        queries.append(q)
    return jsonify({"queries": queries, "set": eval_name})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
