"""
tagger.py - Hybrid Semantic Tagging Module
Two layers: rule-based keyword matching + TF-IDF embedding similarity
"""
import json
from collections import defaultdict
from typing import Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ONTOLOGY_ANCHORS = {
    "research_domains": {
        "biomedical": "biomedical health medicine disease cancer genomics neuroscience immunology epidemiology public health mental health clinical patient therapeutic",
        "computer_science": "artificial intelligence machine learning deep learning data science natural language processing computer vision cybersecurity software algorithm computing robotics",
        "environmental_science": "climate environment ecology sustainability energy renewable carbon atmospheric ocean geoscience biodiversity conservation",
        "social_science": "sociology psychology economics political science education anthropology communication social community policy criminology demography survey panel behavioral",
        "engineering": "engineering materials manufacturing infrastructure aerospace civil mechanical electrical chemical nanotechnology sensors systems",
        "physical_sciences": "physics chemistry mathematics astronomy astrophysics quantum optics nuclear particle theoretical",
        "life_sciences": "biology botany zoology microbiology biochemistry genetics molecular cell biology organisms evolution",
    },
    "methods": {
        "machine_learning": "machine learning neural network deep learning classification regression clustering reinforcement learning transformer large language model generative ai supervised unsupervised",
        "statistical_analysis": "statistical analysis regression hypothesis testing survey randomized controlled trial meta-analysis longitudinal cohort cross-sectional causal inference",
        "computational_modeling": "simulation modeling computational finite element agent-based monte carlo numerical methods mathematical model",
        "data_collection": "data collection assembly database repository interview observation questionnaire remote sensing sensor imaging",
        "nlp": "natural language processing text mining sentiment analysis information extraction named entity topic modeling text classification",
        "experimental": "laboratory experiment clinical trial in vitro in vivo randomized placebo double blind controlled study",
    },
    "populations": {
        "children_youth": "children youth adolescent pediatric k-12 student early childhood juvenile young people",
        "elderly": "elderly aging older adult geriatric senior long term care age related",
        "underserved_communities": "underserved low income minority rural disadvantaged marginalized equity disparity indigenous tribal historically excluded",
        "veterans": "veteran military armed forces service member combat deployment",
        "general_public": "general population community public citizen nationwide representative sample",
        "researchers_academics": "researcher faculty graduate student postdoctoral academic university institution principal investigator scholar",
        "patients": "patient caregiver survivor chronic illness disability rehabilitation",
    },
    "sponsor_themes": {
        "basic_research": "fundamental research basic research discovery exploratory curiosity foundational scientific knowledge theory",
        "applied_research": "applied research translational implementation practical real world technology transfer use-inspired",
        "workforce_development": "workforce training education fellowship career capacity building mentorship internship professional development",
        "innovation_entrepreneurship": "innovation startup commercialization entrepreneur small business sbir sttr technology development venture",
        "infrastructure": "infrastructure facility equipment instrumentation core facility shared resource platform data repository",
        "international_collaboration": "international global partnership collaboration bilateral multilateral foreign exchange cross-border",
        "diversity_inclusion": "diversity inclusion broadening participation underrepresented hbcu minority-serving tribal college equity",
    },
}

KEYWORD_RULES = {
    "research_domains": {
        "biomedical": ["biomedical","clinical","health","medicine","disease","cancer","genomics","neuroscience","immunology","pharmacology","epidemiology","public health","mental health","behavioral health"],
        "computer_science": ["artificial intelligence","machine learning","deep learning","data science","natural language processing","computer vision","cybersecurity","software","algorithm","computing","robotics"],
        "environmental_science": ["climate","environment","ecology","sustainability","energy","renewable","carbon","atmospheric","ocean","geoscience","biodiversity","conservation"],
        "social_science": ["sociology","psychology","economics","political science","education","anthropology","social","community","policy","criminology","demography"],
        "engineering": ["engineering","materials","manufacturing","infrastructure","aerospace","civil","mechanical","electrical","chemical","nanotechnology","sensors"],
        "physical_sciences": ["physics","chemistry","mathematics","astronomy","astrophysics","quantum","optics","nuclear","particle"],
        "life_sciences": ["biology","botany","zoology","microbiology","biochemistry","genetics","molecular","cell biology"],
    },
    "methods": {
        "machine_learning": ["machine learning","neural network","deep learning","classification","regression","clustering","reinforcement learning","transformer","llm","large language model","generative ai"],
        "statistical_analysis": ["statistical","regression analysis","hypothesis testing","survey","randomized controlled","meta-analysis","longitudinal","cohort","cross-sectional"],
        "computational_modeling": ["simulation","modeling","computational","finite element","agent-based","monte carlo","numerical"],
        "data_collection": ["data collection","ethnography","interview","observation","questionnaire","remote sensing","sensor","imaging"],
        "nlp": ["natural language processing","text mining","sentiment analysis","information extraction","named entity","topic modeling"],
        "experimental": ["laboratory","experiment","clinical trial","in vitro","in vivo","randomized","placebo","double-blind"],
    },
    "populations": {
        "children_youth": ["children","youth","adolescent","pediatric","k-12","student","early childhood"],
        "elderly": ["elderly","aging","older adult","geriatric","senior"],
        "underserved_communities": ["underserved","low-income","minority","rural","disadvantaged","marginalized","equity","disparity","indigenous","tribal"],
        "veterans": ["veteran","military","armed forces","service member"],
        "general_public": ["general population","community","public","citizen"],
        "researchers_academics": ["researcher","faculty","graduate student","postdoctoral","academic","university","institution"],
        "patients": ["patient","caregiver","survivor","chronic","disability"],
    },
    "sponsor_themes": {
        "basic_research": ["fundamental research","basic research","discovery","exploratory","curiosity-driven","foundational"],
        "applied_research": ["applied research","translational","implementation","practical","real-world","technology transfer"],
        "workforce_development": ["workforce","training","education","fellowship","career","capacity building","mentorship","internship"],
        "innovation_entrepreneurship": ["innovation","startup","commercialization","entrepreneur","small business","sbir","sttr","technology development"],
        "infrastructure": ["infrastructure","facility","equipment","instrumentation","core facility","shared resource"],
        "international_collaboration": ["international","global","partnership","collaboration","bilateral","multilateral"],
        "diversity_inclusion": ["diversity","inclusion","broadening participation","underrepresented","hbcu","minority-serving"],
    },
}


def rule_tag(text: str) -> dict:
    text_lower = text.lower()
    return {
        category: [
            label for label, kws in subcats.items()
            if any(kw in text_lower for kw in kws)
        ]
        for category, subcats in KEYWORD_RULES.items()
    }


class TfidfEmbedder:
    """
    Lightweight embedding layer using TF-IDF cosine similarity.
    Conceptually equivalent to sentence-transformers — encode text,
    compare in vector space — but fully offline with no model download.

    To upgrade to neural embeddings, replace with:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
    """
    def __init__(self, threshold: float = 0.07):
        self.threshold = threshold
        self._labels = []
        self._anchors = []
        for category, subcats in ONTOLOGY_ANCHORS.items():
            for label, anchor in subcats.items():
                self._labels.append((category, label))
                self._anchors.append(anchor)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True)
        self._anchor_matrix = self._vectorizer.fit_transform(self._anchors)

    def score(self, text: str) -> dict:
        vec = self._vectorizer.transform([text])
        sims = cosine_similarity(vec, self._anchor_matrix)[0]
        results = defaultdict(dict)
        for (category, label), score in zip(self._labels, sims):
            if score >= self.threshold:
                results[category][label] = round(float(score), 4)
        return dict(results)

    def tag(self, text: str) -> dict:
        return {cat: list(labels.keys()) for cat, labels in self.score(text).items()}


_embedder: Optional[TfidfEmbedder] = None


def get_embedder() -> TfidfEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = TfidfEmbedder()
    return _embedder


def hybrid_tag(text: str) -> dict:
    """Union of rule-based + embedding tags, with per-label confidence scores."""
    rule = rule_tag(text)
    emb_scores = get_embedder().score(text)
    emb = {cat: list(labels.keys()) for cat, labels in emb_scores.items()}

    result = {}
    for cat in set(list(rule.keys()) + list(emb.keys())):
        union = sorted(set(rule.get(cat, [])) | set(emb.get(cat, [])))
        result[f"tags_{cat}"] = union
        result[f"tags_{cat}_scores"] = emb_scores.get(cat, {})
    result["tagging_method"] = "hybrid_tfidf_rule"
    return result


def tag_record(record: dict) -> dict:
    """Apply hybrid tagging to a FOA record dict. Updates tag fields in place."""
    corpus = " ".join(filter(None, [
        record.get("title", ""),
        record.get("program_description", ""),
        record.get("eligibility", ""),
        record.get("agency", ""),
    ]))
    tags = hybrid_tag(corpus)
    record["tags_research_domains"] = tags.get("tags_research_domains", [])
    record["tags_methods"]           = tags.get("tags_methods", [])
    record["tags_populations"]       = tags.get("tags_populations", [])
    record["tags_sponsor_themes"]    = tags.get("tags_sponsor_themes", [])
    record["_tag_scores"] = {
        "research_domains": tags.get("tags_research_domains_scores", {}),
        "methods":          tags.get("tags_methods_scores", {}),
        "populations":      tags.get("tags_populations_scores", {}),
        "sponsor_themes":   tags.get("tags_sponsor_themes_scores", {}),
    }
    record["_tagging_method"] = "hybrid_tfidf_rule"
    return record


if __name__ == "__main__":
    test = "machine learning and NLP for public health research in underserved rural communities. workforce development for graduate students."
    print("Hybrid tags:", json.dumps(hybrid_tag(test), indent=2))