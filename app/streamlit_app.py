"""ScopeGuard web app.  Run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scopeguard.changes import draft_change_request  # noqa: E402
from scopeguard.config import DATA_DIR, ConfigError, Settings  # noqa: E402
from scopeguard.dataset import load_cases  # noqa: E402
from scopeguard.evaluation.metrics import LABELS  # noqa: E402
from scopeguard.ingestion import BlueprintError, parse_blueprint  # noqa: E402
from scopeguard.models import AnalysisResult, Blueprint, Classification, ScopeStatus  # noqa: E402
from scopeguard.pipeline import ScopeGuard  # noqa: E402
from scopeguard.retrieval import build_embedder  # noqa: E402
from scopeguard.utils.security import InputError, decode_blueprint_upload, escape_markdown  # noqa: E402

RESULTS = ROOT / "evaluation" / "results" / "metrics.json"
STATUS_LABEL = {ScopeStatus.APPROVED: "Approved", ScopeStatus.EXCLUDED: "Excluded", ScopeStatus.PENDING: "Open item"}
BANNER = {
    Classification.IN_SCOPE: (st.success, "IN SCOPE"),
    Classification.OUT_OF_SCOPE: (st.error, "OUT OF SCOPE"),
    Classification.AMBIGUOUS: (st.warning, "AMBIGUOUS"),
}
PIPELINE_DIAGRAM = """
digraph {
  rankdir=LR; node [shape=box, style=rounded, fontname="sans-serif", fontsize=11]; edge [color="#666666"];
  request [label="Client request"]; retrieve [label="Retrieve\\nrelevant requirements"];
  signals [label="Signal\\nanalysis"]; reason [label="Classify\\n(local model, optional LLM)"];
  validate [label="Validate and\\nguardrails"]; ai [label="AI recommendation"]; human [label="Human review"];
  request -> retrieve -> signals -> reason -> validate;
  validate -> ai [label="confident", fontsize=9]; validate -> human [label="uncertain", fontsize=9];
}
"""


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedder(backend: str, model_dir: str):
    return build_embedder(Settings(embedding_backend=backend, model_dir=model_dir))


@st.cache_resource(show_spinner="Indexing the blueprint...", max_entries=8)
def load_guard(text: str, source: str, threshold: float, _settings: Settings) -> ScopeGuard:
    blueprint = parse_blueprint(text, source)
    embedder, warning = load_embedder(_settings.embedding_backend, _settings.model_dir)
    guard = ScopeGuard(blueprint, replace(_settings, confidence_threshold=threshold), embedder=embedder)
    if warning:
        guard.warnings.insert(0, warning)
    return guard


def safe(text: str) -> str:
    return escape_markdown(text)


def choose_blueprint(settings: Settings) -> tuple[str, str] | None:
    choice = st.radio(
        "Blueprint", ["Sample project (fictional)", "Upload a blueprint"], label_visibility="collapsed"
    )
    if choice == "Sample project (fictional)":
        path = DATA_DIR / "sample_blueprint.md"
        return path.read_text(encoding="utf-8"), path.name
    upload = st.file_uploader("Markdown, text or JSON", type=["md", "txt", "json"])
    if upload is None:
        return None
    text = decode_blueprint_upload(upload.name, upload.getvalue(), settings.max_blueprint_kb)
    return text, Path(upload.name).name


def overview_tab(guard: ScopeGuard) -> None:
    st.markdown(
        "ScopeGuard checks a client's change request against the approved project scope, shows the evidence, "
        "and hands uncertain cases to a person. **AI assists the decision. People make it.**"
    )
    st.graphviz_chart(PIPELINE_DIAGRAM)
    st.markdown(f"**Loaded blueprint:** {safe(guard.blueprint.name)}")
    columns = st.columns(3)
    for column, status, label in zip(
        columns, ScopeStatus, ["Approved requirements", "Explicit exclusions", "Open items"]
    ):
        column.metric(label, len(guard.blueprint.by_status(status)))
    history = st.session_state.get("history", [])
    if history:
        st.markdown("**This session**")
        st.dataframe(history, hide_index=True, width="stretch")
    st.caption("Use it in three steps: load a blueprint (sidebar), open **Analyze**, enter the request.")


def blueprint_tab(blueprint: Blueprint) -> None:
    statuses = st.multiselect("Status", list(STATUS_LABEL.values()), default=list(STATUS_LABEL.values()))
    shown = [r for r in blueprint.requirements if STATUS_LABEL[r.scope_status] in statuses]
    st.dataframe(
        [
            {
                "ID": r.id,
                "Title": r.title,
                "Status": STATUS_LABEL[r.scope_status],
                "Category": r.category,
                "Criteria": len(r.acceptance_criteria),
            }
            for r in shown
        ],
        hide_index=True,
        width="stretch",
    )
    if shown:
        picked = st.selectbox("Inspect a requirement", [r.id for r in shown])
        requirement = blueprint.get(picked)
        with st.container(border=True):
            st.markdown(f"**{requirement.id}** · {safe(requirement.title)}")
            if requirement.description:
                st.markdown(safe(requirement.description))
            for criterion in requirement.acceptance_criteria:
                st.markdown(f"- {safe(criterion)}")
    st.download_button(
        "Download structured requirements (JSON)",
        json.dumps(blueprint.model_dump(mode="json"), indent=2, ensure_ascii=False),
        file_name="requirements.json",
        mime="application/json",
    )


def analyze_tab(guard: ScopeGuard) -> None:
    scenarios = {case.name: case.request for case in load_cases(DATA_DIR / "demo_scenarios.json")}

    def use_scenario() -> None:
        if st.session_state.scenario in scenarios:
            st.session_state.request_text = scenarios[st.session_state.scenario]

    st.selectbox("Demo scenario", ["(write your own)", *scenarios], key="scenario", on_change=use_scenario)
    text = st.text_area(
        "Client change request", key="request_text", height=100, max_chars=guard.settings.max_request_chars
    )
    if st.button("Analyze request", type="primary"):
        for key in ("result", "draft", "review"):
            st.session_state.pop(key, None)
        try:
            result = guard.analyze(text)
        except InputError as exc:
            st.error(str(exc))
            return
        st.session_state.result = result
        st.session_state.setdefault("history", []).append(
            {
                "Time (UTC)": result.analyzed_at[11:19],
                "Request": result.request[:80],
                "Result": result.classification.value,
                "Extra review": "Flagged" if result.needs_human_review else "Not flagged",
            }
        )
    if result := st.session_state.get("result"):
        show_result(result)


def show_result(result: AnalysisResult) -> None:
    st.divider()
    box, label = BANNER[result.classification]
    review = st.session_state.get("review")
    status = f"REVIEWED ({review['decision']})" if review else "PENDING REVIEW"
    box(f"**{label}**\n\nAI recommendation — human approval required.\n\nStatus: {status}")

    escalated = bool(result.escalation_reasons)
    first, second, third = st.columns(3)
    if result.decided_by == "explicit exclusion":
        first.metric(
            "Decided by",
            "Exclusion",
            help="The request asks for something the scope explicitly excludes, so no model score is involved.",
        )
    else:
        first.metric(
            "Model score" if not escalated else f"Score for suggested {result.suggested_classification.value}",
            f"{result.confidence:.0%}",
            help="The classifier's own probability. It is not calibrated: do not read it as a chance of being right.",
        )
    second.metric("Matched requirements", ", ".join(m.requirement_id for m in result.matched_requirements) or "None")
    third.metric(
        "Extra review",
        "Flagged" if result.needs_human_review else "Not flagged",
        help="Every result needs approval. Flagged means the checks found a reason to look more closely.",
    )

    if escalated:
        st.markdown(f"**Escalated.** The suggestion was {result.suggested_classification.value}, but:")
        for reason in result.escalation_reasons:
            st.markdown(f"- {safe(reason)}")
    for notice in result.notices:
        st.info(safe(notice))
    st.markdown("**Why**")
    st.markdown(safe(result.reason))
    st.markdown("**Recommended action**")
    st.markdown(safe(result.recommended_action))
    if result.clarifying_questions:
        st.markdown("**Questions to ask**")
        for question in result.clarifying_questions:
            st.markdown(f"- {safe(question)}")

    evidence, signals, impact, change, review = st.tabs(
        ["Evidence", "Signals and score", "Impact", "Change request", "Reviewer decision"]
    )
    with evidence:
        show_evidence(result)
    with signals:
        show_signals(result)
    with impact:
        show_impact(result)
    with change:
        show_change_request(result)
    with review:
        show_review(result)


def show_evidence(result: AnalysisResult) -> None:
    if not result.evidence:
        st.info("No requirement in the blueprint is clearly related to this request.")
    for item in result.evidence:
        with st.container(border=True):
            st.markdown(
                f"**{item.requirement_id}** · {safe(item.title)} · {STATUS_LABEL[item.status]} ({item.section_type}) · "
                f"similarity {item.similarity:.2f}"
            )
            st.markdown(f"> {safe(item.excerpt)}")
    st.markdown("**Top retrieved items**")
    st.dataframe(
        [
            {
                "ID": r.requirement.id,
                "Title": r.requirement.title,
                "Status": STATUS_LABEL[r.requirement.scope_status],
                "Similarity": r.similarity,
                "BM25": r.lexical,
                "Ranking score": r.score,
            }
            for r in result.retrieved
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("Similarity: cosine similarity of the best passage. Ranking score: 0.75 × similarity + 0.25 × BM25.")


def show_signals(result: AnalysisResult) -> None:
    st.markdown("**Signals** (what the deterministic checks noticed)")
    for s in result.signals:
        towards = "for information" if s.direction == "INFO" else f"points to {s.direction}"
        ids = f" ({', '.join(s.requirement_ids)})" if s.requirement_ids else ""
        st.markdown(f"- `{s.code}`, {towards}: {safe(s.message)}{safe(ids)}")
    if not result.signals:
        st.caption("No signals fired.")
    left, right = st.columns(2)
    left.markdown("**Local model class scores**")
    left.dataframe([{"Class": k, "Score": v} for k, v in result.class_scores.items()], hide_index=True)
    right.markdown("**What raised the local model's leading class**")
    if result.score_drivers:
        right.dataframe(
            [{"Feature": k, "Contribution": v} for k, v in result.score_drivers.items()], hide_index=True
        )
    else:
        right.caption("No feature pushed strongly towards it.")
    st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in result.model_info.items()))


def show_impact(result: AnalysisResult) -> None:
    st.markdown("**Areas to assess**")
    for area in result.impact.areas:
        st.markdown(f"- {safe(area)}")
    if not result.impact.areas:
        st.caption("None identified.")
    note = (
        "illustrative estimate from the language model"
        if result.mode == "local+llm"
        else "ScopeGuard does not estimate effort or price"
    )
    st.caption(f"Complexity: {result.impact.estimated_complexity} ({note}).")


def show_change_request(result: AnalysisResult) -> None:
    review = st.session_state.get("review")
    ruled_out = bool(review and review["decision"] == "OUT_OF_SCOPE")
    ruled_otherwise = bool(review and not ruled_out)
    offered = (result.classification == Classification.OUT_OF_SCOPE and not ruled_otherwise) or ruled_out
    if not offered:
        st.info(
            "A draft is offered for OUT_OF_SCOPE results. If you judge this request out of scope, "
            "record that under **Reviewer decision**."
        )
        return
    if st.button("Generate change request draft"):
        st.session_state.draft = draft_change_request(
            result, confirmed_by_reviewer=ruled_out, reviewer_note=review["note"] if review else ""
        )
    if draft := st.session_state.get("draft"):
        markdown = draft.to_markdown()
        # Safe to render: to_markdown escapes every dynamic field and fences the request.
        with st.container(border=True):
            st.markdown(markdown.replace("\n## ", "\n##### ").replace("# Change request", "#### Change request", 1))
        st.download_button(
            "Download draft (.md)", markdown, file_name=f"{draft.reference}.md", mime="text/markdown"
        )


def show_review(result: AnalysisResult) -> None:
    st.caption("The recorded decision is yours, not the model's. It is kept for this session; download it to keep it.")
    with st.form("review_form"):
        decision = st.radio(
            "Your decision", ["IN_SCOPE", "OUT_OF_SCOPE", "NEEDS_CLARIFICATION"], index=None, horizontal=True
        )
        reviewer = st.text_input("Reviewer name or initials", max_chars=60)
        note = st.text_area("Note", max_chars=1000)
        submitted = st.form_submit_button("Record decision")
    if submitted:
        if not decision or not reviewer.strip():
            st.error("Choose a decision and enter your name or initials.")
        else:
            entry = {
                "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "blueprint": result.blueprint_name,
                "request": result.request,
                "scopeguard_result": result.classification.value,
                "model_suggestion": result.suggested_classification.value,
                "model_score": result.confidence,
                "evidence_ids": [e.requirement_id for e in result.evidence],
                "decision": decision,
                "reviewer": reviewer.strip(),
                "note": note.strip(),
            }
            st.session_state.review = entry
            st.session_state.setdefault("audit", []).append(entry)
            st.session_state.pop("draft", None)
            st.rerun()
    if current := st.session_state.get("review"):
        st.success(f"Recorded: {current['decision']} by {safe(current['reviewer'])}.")
    if log := st.session_state.get("audit"):
        st.download_button(
            "Download decision log (JSON)",
            json.dumps(log, indent=2, ensure_ascii=False),
            file_name="audit_log.json",
            mime="application/json",
        )


def evaluation_tab() -> None:
    if not RESULTS.is_file():
        st.info("No results file yet. Run `python evaluation/evaluate.py` from the project folder.")
        return
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    run = data["run"]
    st.caption(
        f"Stored results from `evaluation/results/metrics.json`: {run['Date']}, code {run['Code version']}, "
        f"embeddings {data['settings']['embedding_model']}, review threshold "
        f"{data['settings']['confidence_threshold']}. Synthetic data from one fictional project."
    )
    for key, title in (("holdout", "Held-out set"), ("development", "Development set (leave-one-out)")):
        split = data.get(key)
        if not split:
            continue
        st.subheader(f"{title}, n={split['n']}")
        st.dataframe(
            [
                {
                    "Method": name,
                    "Accuracy": f"{m['accuracy']:.1%}",
                    "Macro precision": round(m["macro_precision"], 3),
                    "Macro recall": round(m["macro_recall"], 3),
                    "Macro F1": round(m["macro_f1"], 3),
                    "F1 95% CI": "{:.2f} to {:.2f}".format(*m["macro_f1_ci95"]),
                    "Unsafe accepts": m["unsafe_accept_count"],
                    "False rejects": m["false_reject_count"],
                }
                for name, m in split["methods"].items()
            ],
            hide_index=True,
            width="stretch",
        )
        matrix = split["methods"]["ScopeGuard (hybrid + guardrails)"]["confusion_matrix"]
        st.markdown("Confusion matrix for ScopeGuard (rows: true class, columns: predicted)")
        st.dataframe(
            [{"True": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, matrix)], hide_index=True
        )
        with st.expander(f"Errors in the {title.lower()}"):
            st.dataframe(
                [c for c in split["cases"] if c["scopeguard"] != c["expected"]], hide_index=True, width="stretch"
            )
    st.subheader("Evidence retrieval")
    st.dataframe(
        [
            {"Set": key, "Ranking": name, **{k: round(v, 3) for k, v in m.items()}}
            for key in ("holdout", "development")
            if data.get(key)
            for name, m in data[key]["retrieval"].items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.subheader("Review threshold sweep (development)")
    st.dataframe(data["development"]["threshold_sweep"], hide_index=True, width="stretch")


def methodology_tab() -> None:
    st.markdown(
        """
**Retrieve.** Each requirement is split into passages and embedded with all-MiniLM-L6-v2. A request is ranked
against them by cosine similarity, blended with BM25 keyword scoring.

**Observe.** Deterministic checks look for explicit exclusions, open items, new channels, methods, formats,
platforms or roles, changed values, vague wording and defect reports.

**Classify.** A logistic regression over retrieval and signal features proposes a class. When a language model is
configured, it sees only the retrieved evidence and its answer must pass schema and grounding checks.

**Escalate.** Guardrails can only move a result towards AMBIGUOUS and human review: low score, weak evidence,
open items, conflicts, or a check that contradicts an in-scope reading.

**Limits.** On 40 unseen requests the local mode was right only half the time (see Evaluation), so treat its
label as a prompt to read the evidence, not as an answer. The data is synthetic and small. The score is not calibrated. Hinglish handling is a small word list,
and only mostly non-Latin scripts are detected and escalated; other languages are not. Lists inside a requirement (for example, which events send an
email) are not reasoned about reliably. Nothing here is a contractual or commercial decision.
"""
    )


def main() -> None:
    st.set_page_config(page_title="ScopeGuard", layout="wide")
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    with st.sidebar:
        st.title("ScopeGuard")
        st.caption("Scope and change intelligence. Proof of concept.")
        st.subheader("Approved blueprint")
        try:
            chosen = choose_blueprint(settings)
        except InputError as exc:
            st.error(str(exc))
            st.stop()
        st.subheader("Review threshold")
        threshold = st.slider(
            "Escalate below this model score", 0.0, 0.95, float(settings.confidence_threshold), 0.05
        )

    if chosen is None:
        st.info("Upload a blueprint in the sidebar, or switch back to the sample project.")
        st.stop()
    try:
        guard = load_guard(*chosen, threshold, settings)
    except BlueprintError as exc:
        st.error(f"This blueprint cannot be used. {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Mode")
        if guard.reasoner:
            st.markdown(f"Language model: {safe(guard.reasoner.provider.model)}")
            st.caption("Retrieved requirements and the request are sent to the configured provider.")
        else:
            st.markdown("Local (no language model)")
        st.caption(f"Embeddings: {guard.embedder.model_id}")
        for warning in guard.warnings:
            st.warning(safe(warning))

    # Results belong to one blueprint and threshold.
    key = (hash(chosen), threshold)
    if st.session_state.get("result_key") != key:
        for name in ("result", "draft", "review"):
            st.session_state.pop(name, None)
        st.session_state.result_key = key

    overview, blueprint, analyze, evaluation, methodology = st.tabs(
        ["Overview", "Blueprint", "Analyze", "Evaluation", "Methodology"]
    )
    with overview:
        overview_tab(guard)
    with blueprint:
        blueprint_tab(guard.blueprint)
    with analyze:
        analyze_tab(guard)
    with evaluation:
        evaluation_tab()
    with methodology:
        methodology_tab()


main()
