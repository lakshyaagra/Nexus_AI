DEFAULT_THRESHOLDS = {
    "retrieval_recall": 0.70,
    "retrieval_precision": 0.70,
    "faithfulness": 0.80,
    "answer_correctness": 0.80,
    "citation_precision": 0.80,
    "citation_recall": 0.80
}

def analyze_failure(metrics,thresholds=None):

    thresholds = thresholds or DEFAULT_THRESHOLDS
    failures = []

    precision = metrics.get("precision_at_k")
    recall = metrics.get("recall_at_k")
    faithfulness = metrics.get("faithfulness")
    correctness = metrics.get("answer_correctness")
    citation_precision = metrics.get("citation_precision")
    citation_recall = metrics.get("citation_recall")

    # Retrieval diagnostics
    if recall is not None and (recall < thresholds["retrieval_recall"]):
        failures.append({
            "stage": "retrieval",
            "reason": (
                "Relevant evidence may be missing "
                "from retrieved chunks."
            )
        })

    if precision is not None and (precision < thresholds["retrieval_precision"]):
        failures.append({
            "stage": "retrieval",
            "reason": (
                "Retrieved results contain too much "
                "irrelevant information."
            )
        })

    # Generation diagnostics
    if faithfulness is not None and (faithfulness < thresholds["faithfulness"]):
        failures.append({
            "stage": "generation",
            "reason": (
                "Generated claims may not be supported "
                "by the supplied context."
            )
        })

    if correctness is not None and (correctness < thresholds["answer_correctness"]):
        failures.append({
            "stage": "answer_quality",
            "reason": (
                "Generated answer does not sufficiently "
                "match the expected answer."
            )
        })

    # Citation diagnostics
    if citation_precision is not None and (citation_precision < thresholds["citation_precision"]):
        failures.append({
            "stage": "citation",
            "reason": (
                "Some generated citations may not "
                "support their associated claims."
            )
        })

    if citation_recall is not None and (citation_recall < thresholds["citation_recall"]):
        failures.append({
            "stage": "citation",
            "reason": (
                "Some expected supporting sources "
                "may be missing from the citations."
            )
        })

    return {
        "has_failure": len(failures) > 0,
        "failures": failures
    }


def diagnose_context_selection(relevant_chunks_found,relevant_chunks_preserved):

    if not relevant_chunks_found:
        return {
            "stage": "retrieval",
            "reason": "Relevant chunks were not retrieved."
        }

    if not relevant_chunks_preserved:
        return {
            "stage": "context_selection",
            "reason": (
                "Relevant chunks were retrieved but "
                "were not preserved in final context."
            )
        }

    return {
        "stage": "context_selection",
        "reason": (
            "Required evidence was preserved in "
            "the final context."
        )
    }


def analyze_abstention(is_answerable,final_status):
    
    if is_answerable and final_status == "abstained":
        return {
            "failure": True,
            "reason": (
                "Nexus abstained despite the question "
                "being answerable."
            )
        }

    if not is_answerable and final_status == "answered":
        return {
            "failure": True,
            "reason": (
                "Nexus generated an answer for a question "
                "without supporting evidence."
            )
        }

    return {
        "failure": False,
        "reason": "Abstention behavior appears appropriate."
    }