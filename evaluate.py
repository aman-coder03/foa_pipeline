"""
evaluate.py - Tagging Evaluation Module

Measures tagging consistency and baseline accuracy by comparing
the hybrid tagger output against a hand-labelled ground truth set.

Outputs:
    eval_dataset.json  : ground truth FOA snippets with expected tags
    eval_results.json  : per-category precision, recall, F1, agreement
    eval_report.txt    : human-readable summary

Usage:
    python evaluate.py --out_dir ./eval
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from tagger import hybrid_tag

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# 10 FOA text snippets with manually assigned expected tags per category
EVAL_DATASET = [
    {
        "id": "EVAL-001",
        "source": "NIH - Health Data Science Infrastructure",
        "text": (
            "This program supports development of health data science infrastructure "
            "for community-based research. Projects should focus on machine learning, "
            "natural language processing, and statistical analysis applied to public "
            "health datasets. Special emphasis on underserved and rural populations. "
            "Award range $250,000 to $500,000. Workforce development for graduate "
            "students encouraged."
        ),
        "expected": {
            "research_domains": ["biomedical", "computer_science", "social_science"],
            "methods": ["machine_learning", "statistical_analysis", "nlp", "data_collection"],
            "populations": ["underserved_communities", "researchers_academics"],
            "sponsor_themes": ["infrastructure", "workforce_development"],
        },
    },
    {
        "id": "EVAL-002",
        "source": "NSF - AI Ethics and Fairness",
        "text": (
            "The Ethical and Responsible AI program supports foundational research on "
            "artificial intelligence systems that are transparent and accountable. "
            "Projects should address bias mitigation, algorithmic fairness, and "
            "human-computer interaction. Machine learning and deep learning research "
            "with societal impact. Awards up to $600,000. Broadening participation "
            "and diversity in AI research strongly encouraged."
        ),
        "expected": {
            "research_domains": ["computer_science", "social_science"],
            "methods": ["machine_learning"],
            "populations": ["researchers_academics"],
            "sponsor_themes": ["basic_research", "diversity_inclusion"],
        },
    },
    {
        "id": "EVAL-003",
        "source": "DOD - Basic Scientific Research",
        "text": (
            "The Army Research Laboratory seeks information on multidisciplinary "
            "innovation ecosystems supporting basic scientific research and technology "
            "development. This RFI does not constitute a funding commitment. "
            "Responses from universities and industry partners welcome."
        ),
        "expected": {
            "research_domains": ["engineering"],
            "methods": [],
            "populations": ["researchers_academics"],
            "sponsor_themes": ["basic_research", "innovation_entrepreneurship"],
        },
    },
    {
        "id": "EVAL-004",
        "source": "NSF - Social Science Infrastructure (RISBS)",
        "text": (
            "The Research Infrastructure in the Social and Behavioral Sciences Program "
            "supports projects that create computational tools and data to facilitate "
            "basic research in social and behavioral sciences. Data collection efforts "
            "resulting in new resources for a community of researchers are especially "
            "encouraged. Supports longitudinal surveys and panel studies."
        ),
        "expected": {
            "research_domains": ["social_science", "computer_science"],
            "methods": ["computational_modeling", "data_collection", "statistical_analysis"],
            "populations": ["general_public", "researchers_academics"],
            "sponsor_themes": ["basic_research", "infrastructure"],
        },
    },
    {
        "id": "EVAL-005",
        "source": "NIH - Cancer Genomics",
        "text": (
            "This initiative supports genomics and computational biology research "
            "focused on cancer mechanisms. Projects must include molecular biology "
            "experiments and bioinformatics analysis. Clinical translation of "
            "findings to patient care is a priority. International collaboration "
            "is welcomed. Award minimum $500,000."
        ),
        "expected": {
            "research_domains": ["biomedical", "life_sciences", "computer_science"],
            "methods": ["experimental", "computational_modeling", "data_collection"],
            "populations": ["patients"],
            "sponsor_themes": ["basic_research", "applied_research", "international_collaboration"],
        },
    },
    {
        "id": "EVAL-006",
        "source": "ED - STEM Education Workforce",
        "text": (
            "This grant supports STEM education and workforce development programs "
            "targeting K-12 students and underrepresented minority youth. Projects "
            "should include mentorship, internship, and career pathway components. "
            "Applications from HBCUs and tribal colleges are especially encouraged. "
            "Award range $100,000 to $300,000."
        ),
        "expected": {
            "research_domains": ["social_science"],
            "methods": [],
            "populations": ["children_youth", "underserved_communities"],
            "sponsor_themes": ["workforce_development", "diversity_inclusion"],
        },
    },
    {
        "id": "EVAL-007",
        "source": "NSF - Climate Modeling",
        "text": (
            "This solicitation supports computational modeling and simulation of "
            "climate systems and atmospheric dynamics. Projects should use "
            "numerical methods and agent-based models to study ocean-atmosphere "
            "interactions and carbon cycle feedback. Data collection from remote "
            "sensing instruments is a key component."
        ),
        "expected": {
            "research_domains": ["environmental_science", "physical_sciences"],
            "methods": ["computational_modeling", "data_collection"],
            "populations": [],
            "sponsor_themes": ["basic_research"],
        },
    },
    {
        "id": "EVAL-008",
        "source": "HHS - Veteran Mental Health",
        "text": (
            "This funding opportunity supports behavioral health research targeting "
            "veterans and active military service members experiencing PTSD, "
            "substance use disorders, and suicide risk. Randomized controlled trials "
            "and longitudinal cohort studies are preferred methodologies. "
            "Community-based interventions for rural veteran populations are "
            "a priority."
        ),
        "expected": {
            "research_domains": ["biomedical", "social_science"],
            "methods": ["experimental", "statistical_analysis"],
            "populations": ["veterans", "underserved_communities"],
            "sponsor_themes": ["applied_research"],
        },
    },
    {
        "id": "EVAL-009",
        "source": "DARPA - Quantum Computing",
        "text": (
            "This program advances foundational quantum computing research including "
            "quantum algorithms, error correction, and qubit engineering. Projects "
            "may involve laboratory experiments with superconducting or photonic "
            "qubit systems. Technology transfer and commercialization pathways "
            "to small business partners are encouraged."
        ),
        "expected": {
            "research_domains": ["physical_sciences", "engineering", "computer_science"],
            "methods": ["experimental"],
            "populations": [],
            "sponsor_themes": ["basic_research", "innovation_entrepreneurship"],
        },
    },
    {
        "id": "EVAL-010",
        "source": "USDA - Rural Community Health",
        "text": (
            "This grant funds applied research and implementation science to improve "
            "health outcomes in rural and agricultural communities. Survey-based "
            "data collection and community-based participatory research are central "
            "methodologies. Elderly populations, migrant workers, and low-income "
            "families are priority groups. Partnerships with community health centers "
            "required."
        ),
        "expected": {
            "research_domains": ["biomedical", "social_science"],
            "methods": ["statistical_analysis", "data_collection"],
            "populations": ["elderly", "underserved_communities", "general_public"],
            "sponsor_themes": ["applied_research"],
        },
    },
]

# Tag categories evaluated in every example
CATEGORIES = ["research_domains", "methods", "populations", "sponsor_themes"]


def precision_recall_f1(predicted: set, expected: set) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 for a single predicted vs expected label set."""
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    if not predicted:
        return 0.0, 0.0, 0.0
    if not expected:
        return 0.0, 1.0, 0.0
    tp = len(predicted & expected)
    precision = tp / len(predicted)
    recall = tp / len(expected)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def exact_match(predicted: set, expected: set) -> bool:
    """True if predicted and expected label sets are identical."""
    return predicted == expected


def jaccard(predicted: set, expected: set) -> float:
    """Intersection over union of predicted and expected label sets."""
    union = predicted | expected
    if not union:
        return 1.0
    return round(len(predicted & expected) / len(union), 4)


def evaluate(out_dir: str):
    """Run the tagger on all eval examples, compute metrics, and save outputs."""
    os.makedirs(out_dir, exist_ok=True)

    dataset_path = os.path.join(out_dir, "eval_dataset.json")
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(EVAL_DATASET, f, indent=2)
    log.info("Eval dataset saved: %s (%d examples)", dataset_path, len(EVAL_DATASET))

    results = []
    # Accumulate per-category metric lists for macro averaging
    category_metrics = {
        cat: {"precision": [], "recall": [], "f1": [], "jaccard": [], "exact": []}
        for cat in CATEGORIES
    }

    for example in EVAL_DATASET:
        tags = hybrid_tag(example["text"])
        predicted = {cat: set(tags.get(f"tags_{cat}", [])) for cat in CATEGORIES}
        expected  = {cat: set(example["expected"].get(cat, [])) for cat in CATEGORIES}

        example_result = {"id": example["id"], "source": example["source"], "categories": {}}

        for cat in CATEGORIES:
            p, r, f1 = precision_recall_f1(predicted[cat], expected[cat])
            j = jaccard(predicted[cat], expected[cat])
            em = exact_match(predicted[cat], expected[cat])

            example_result["categories"][cat] = {
                "predicted": sorted(predicted[cat]),
                "expected":  sorted(expected[cat]),
                "precision": p, "recall": r, "f1": f1,
                "jaccard": j, "exact_match": em,
            }

            category_metrics[cat]["precision"].append(p)
            category_metrics[cat]["recall"].append(r)
            category_metrics[cat]["f1"].append(f1)
            category_metrics[cat]["jaccard"].append(j)
            category_metrics[cat]["exact"].append(int(em))

        results.append(example_result)

    def avg(lst): return round(sum(lst) / len(lst), 4) if lst else 0.0

    # Macro-average each metric across all examples per category
    summary = {}
    for cat in CATEGORIES:
        m = category_metrics[cat]
        summary[cat] = {
            "macro_precision":  avg(m["precision"]),
            "macro_recall":     avg(m["recall"]),
            "macro_f1":         avg(m["f1"]),
            "macro_jaccard":    avg(m["jaccard"]),
            "exact_match_pct":  round(avg(m["exact"]) * 100, 1),
        }

    overall_f1      = avg([summary[c]["macro_f1"]     for c in CATEGORIES])
    overall_jaccard = avg([summary[c]["macro_jaccard"] for c in CATEGORIES])

    eval_output = {
        "evaluated_at": datetime.utcnow().isoformat() + "Z",
        "n_examples": len(EVAL_DATASET),
        "tagging_method": "hybrid_tfidf_rule",
        "overall": {
            "macro_f1_all_categories":      overall_f1,
            "macro_jaccard_all_categories": overall_jaccard,
        },
        "per_category": summary,
        "per_example":  results,
    }

    results_path = os.path.join(out_dir, "eval_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(eval_output, f, indent=2)
    log.info("Eval results saved: %s", results_path)

    # Write human-readable summary report
    report_path = os.path.join(out_dir, "eval_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("FOA Semantic Tagging - Evaluation Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Date:            {eval_output['evaluated_at']}\n")
        f.write(f"Examples:        {len(EVAL_DATASET)}\n")
        f.write(f"Method:          {eval_output['tagging_method']}\n")
        f.write(f"Overall F1:      {overall_f1}\n")
        f.write(f"Overall Jaccard: {overall_jaccard}\n\n")
        f.write("Per-Category Summary\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Category':<25} {'Precision':>9} {'Recall':>7} {'F1':>6} {'Jaccard':>8} {'Exact%':>7}\n")
        f.write("-" * 50 + "\n")
        for cat in CATEGORIES:
            s = summary[cat]
            f.write(
                f"{cat:<25} {s['macro_precision']:>9.4f} {s['macro_recall']:>7.4f} "
                f"{s['macro_f1']:>6.4f} {s['macro_jaccard']:>8.4f} {s['exact_match_pct']:>6.1f}%\n"
            )
        f.write("\nPer-Example Detail\n")
        f.write("-" * 50 + "\n")
        for ex in results:
            f.write(f"\n{ex['id']} - {ex['source']}\n")
            for cat, m in ex["categories"].items():
                # + exact match, ~ partial (F1 > 0.5), x poor match
                status = "+" if m["exact_match"] else "~" if m["f1"] > 0.5 else "x"
                f.write(
                    f"  {status} {cat:<22} F1={m['f1']:.2f}  "
                    f"pred={m['predicted']}  exp={m['expected']}\n"
                )
    log.info("Report saved: %s", report_path)

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"  Examples:        {len(EVAL_DATASET)}")
    print(f"  Overall F1:      {overall_f1}")
    print(f"  Overall Jaccard: {overall_jaccard}\n")
    print(f"  {'Category':<25} {'F1':>6} {'Exact%':>7}")
    print(f"  {'-'*40}")
    for cat in CATEGORIES:
        s = summary[cat]
        print(f"  {cat:<25} {s['macro_f1']:>6.4f} {s['exact_match_pct']:>6.1f}%")
    print("=" * 50)

    return eval_output


def main():
    parser = argparse.ArgumentParser(description="Evaluate FOA semantic tagger")
    parser.add_argument("--out_dir", default="./eval", help="Output directory")
    args = parser.parse_args()
    evaluate(args.out_dir)


if __name__ == "__main__":
    main()