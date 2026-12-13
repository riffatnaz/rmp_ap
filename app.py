import json
import os
from typing import Any

import streamlit as st
from groq import Groq

# -------------------------------------------------------------------
# AI Learning Roadmap Generator
# Architecture note:
# - This version is intentionally stateless: no database or progress tracker.
# - Database operations are isolated behind small helper functions so a
#   future Supabase/PostgreSQL integration can be added without rewriting
#   the roadmap-generation and presentation layers.
# -------------------------------------------------------------------

st.set_page_config(
    page_title="AI Learning Roadmap Generator",
    #page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main .block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(115deg, rgba(55,105,190,.16), rgba(33,165,135,.12));
        border: 1px solid rgba(128,128,128,.22); margin-bottom: 1.3rem;
      }
      .muted {color: var(--text-color); opacity: .72;}
      .phase-card {
        border: 1px solid rgba(128,128,128,.25); border-radius: 14px;
        padding: 1rem 1.1rem; margin: .5rem 0 1rem 0;
      }
      div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.2);
        padding: .8rem; border-radius: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Configuration -----------------------------

DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT_TOKENS = 10000


def get_secret(name: str, default: str = "") -> str:
    """Read a secret from Streamlit Secrets, then environment variables."""
    try:
        value = st.secrets.get(name, None)
        if value:
            return str(value).strip()
    except Exception:
        # st.secrets may not exist when running locally without secrets.toml.
        pass
    return os.getenv(name, default).strip()


def get_groq_client() -> Groq:
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it under App settings → Secrets "
            "in Streamlit Community Cloud."
        )
    return Groq(api_key=api_key)


# ----------------------------- Future database layer -----------------------------
# Keep future persistence code in this section. For now these functions are
# intentionally no-ops; no user data is stored outside the current session.


def save_roadmap_for_user(user_id: str, roadmap: dict[str, Any]) -> None:
    """Future extension point for saving a roadmap to Supabase/PostgreSQL."""
    return None


def load_user_roadmaps(user_id: str) -> list[dict[str, Any]]:
    """Future extension point for retrieving a user's saved roadmaps."""
    return []


# ----------------------------- AI generation -----------------------------

def build_prompt(
    skill: str,
    current_level: str,
    duration: int,
    hours_per_week: float,
    learning_goal: str,
    focus_preferences: str,
) -> str:
    return f"""
Create a realistic, personalized learning roadmap using the learner details below.

LEARNER DETAILS
- Skill: {skill}
- Current level: {current_level}
- Target duration: {duration} weeks
- Available study time: {hours_per_week} hours per week
- Learning goal: {learning_goal or "Build practical competence"}
- Focus/preferences: {focus_preferences or "No additional preferences"}

DESIGN REQUIREMENTS
1. Adapt the starting point and depth to the learner's current level. Do not teach
   basic concepts at length to an advanced beginner/intermediate learner.
2. Divide the plan into sequential phases. Each phase must have a clear purpose,
   estimated duration, and measurable outcome.
3. Include topics and subtopics in a logical prerequisite order.
4. Estimate study hours for each topic. Keep the total workload realistic for the
   available weekly hours and requested duration. Explain any trade-offs.
5. Include practical exercises, small projects, review sessions, and checkpoints.
6. Provide a week-by-week schedule. Avoid overloading any week.
7. Recommend useful learning resources. Only include URLs you are confident are
   genuine and relevant. If uncertain about a URL, provide the resource name and
   publisher without inventing a link.
8. End with a capstone project that demonstrates the acquired skill.
9. Be specific and actionable. Avoid generic advice such as "practice regularly."

Return ONLY a valid JSON object with this structure:
{{
  "title": "A clear roadmap title",
  "overview": "A concise explanation of the learning journey",
  "starting_point": "How the plan is adapted to the current level",
  "target_outcome": "What the learner should be able to do by the end",
  "duration_weeks": {duration},
  "hours_per_week": {hours_per_week},
  "estimated_total_hours": 0,
  "workload_note": "A realistic note about workload and scope",
  "phases": [
    {{
      "name": "Phase name",
      "purpose": "What this phase achieves",
      "duration_weeks": 1,
      "outcome": "Measurable phase outcome",
      "topics": [
        {{
          "name": "Topic name",
          "estimated_hours": 2,
          "description": "What to learn and why it matters",
          "subtopics": ["Subtopic 1", "Subtopic 2"],
          "practice": ["Specific exercise or task"]
        }}
      ],
      "mini_project": "A small practical deliverable"
    }}
  ],
  "weekly_plan": [
    {{
      "week": 1,
      "focus": "Main focus",
      "activities": ["Activity 1", "Activity 2"],
      "deliverable": "What should be completed this week"
    }}
  ],
  "resources": [
    {{
      "name": "Resource name",
      "type": "Course / documentation / book / tutorial / practice platform",
      "provider": "Publisher or organization",
      "url": "https://...",
      "why_useful": "How it supports this roadmap"
    }}
  ],
  "milestones": [
    {{
      "name": "Milestone",
      "when": "Week or phase",
      "success_criteria": "How the learner can verify achievement"
    }}
  ],
  "capstone_project": {{
    "title": "Project title",
    "description": "Project brief",
    "requirements": ["Requirement 1", "Requirement 2"],
    "suggested_deliverables": ["Deliverable 1", "Deliverable 2"]
  }},
  "study_method": ["Practical study recommendation 1", "Recommendation 2"]
}}

Important: Ensure phases and weekly_plan fit the requested {duration}-week duration.
Do not add markdown fences or text outside the JSON object.
"""


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse a JSON response, tolerating accidental Markdown code fences."""
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("The AI response did not contain a valid JSON object.")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("The AI response was not a JSON object.")
    return data


def validate_roadmap(data: dict[str, Any], duration: int) -> dict[str, Any]:
    required = ["title", "overview", "phases", "weekly_plan"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError("The generated roadmap is missing: " + ", ".join(missing))
    if not isinstance(data["phases"], list) or not data["phases"]:
        raise ValueError("The AI did not return any learning phases.")
    if not isinstance(data["weekly_plan"], list):
        data["weekly_plan"] = []
    data["duration_weeks"] = duration
    data.setdefault("resources", [])
    data.setdefault("milestones", [])
    data.setdefault("study_method", [])
    data.setdefault("capstone_project", {})
    data.setdefault("target_outcome", "")
    data.setdefault("starting_point", "")
    data.setdefault("workload_note", "")
    return data


def generate_roadmap(
    skill: str,
    current_level: str,
    duration: int,
    hours_per_week: float,
    learning_goal: str,
    focus_preferences: str,
    model: str,
) -> dict[str, Any]:
    client = get_groq_client()
    prompt = build_prompt(
        skill, current_level, duration, hours_per_week,
        learning_goal, focus_preferences
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert instructional designer and learning coach. "
                    "Create realistic, structured learning plans. Follow the user's "
                    "requested output schema exactly and return valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.35,
        max_tokens=MAX_OUTPUT_TOKENS,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or ""
    return validate_roadmap(parse_json_response(content), duration)


# ----------------------------- Presentation helpers -----------------------------

def render_bullets(items: Any) -> None:
    if isinstance(items, list):
        for item in items:
            st.markdown(f"- {item}")
    elif items:
        st.markdown(f"- {items}")


def render_roadmap(roadmap: dict[str, Any]) -> None:
    st.markdown(f"## {roadmap.get('title', 'Your learning roadmap')}")
    st.write(roadmap.get("overview", ""))

    metric_cols = st.columns(3)
    metric_cols[0].metric("Target duration", f"{roadmap.get('duration_weeks', '—')} weeks")
    metric_cols[1].metric("Study time", f"{roadmap.get('hours_per_week', '—')} hrs/week")
    metric_cols[2].metric("Estimated total", f"{roadmap.get('estimated_total_hours', '—')} hrs")

    with st.expander("Your starting point and target outcome", expanded=True):
        if roadmap.get("starting_point"):
            st.markdown("**How this plan is tailored to your level**")
            st.write(roadmap["starting_point"])
        if roadmap.get("target_outcome"):
            st.markdown("**Expected outcome**")
            st.write(roadmap["target_outcome"])
        if roadmap.get("workload_note"):
            st.info(roadmap["workload_note"])

    st.markdown("## Learning phases")
    for index, phase in enumerate(roadmap.get("phases", []), start=1):
        phase_name = phase.get("name", f"Phase {index}")
        with st.expander(
            f"Phase {index}: {phase_name} "
            f"({phase.get('duration_weeks', '?')} week(s))",
            expanded=(index == 1),
        ):
            if phase.get("purpose"):
                st.write(phase["purpose"])
            if phase.get("outcome"):
                st.markdown(f"**Outcome:** {phase['outcome']}")
            topics = phase.get("topics", [])
            for topic_index, topic in enumerate(topics, start=1):
                st.markdown(f"### {topic_index}. {topic.get('name', 'Topic')}")
                if topic.get("description"):
                    st.write(topic["description"])
                if topic.get("estimated_hours") is not None:
                    st.caption(f"Estimated study time: {topic['estimated_hours']} hours")
                subtopics = topic.get("subtopics", [])
                if subtopics:
                    st.markdown("**Subtopics**")
                    render_bullets(subtopics)
                practice = topic.get("practice", [])
                if practice:
                    st.markdown("**Practice tasks**")
                    render_bullets(practice)
            if phase.get("mini_project"):
                st.markdown("**Mini-project**")
                st.write(phase["mini_project"])

    st.markdown("## Week-by-week plan")
    weekly_plan = roadmap.get("weekly_plan", [])
    if weekly_plan:
        for item in weekly_plan:
            week = item.get("week", "")
            with st.expander(f"Week {week}: {item.get('focus', 'Learning focus')}"):
                render_bullets(item.get("activities", []))
                if item.get("deliverable"):
                    st.markdown(f"**Weekly deliverable:** {item['deliverable']}")
    else:
        st.info("A detailed weekly schedule was not returned. Use the phase sequence as your guide.")

    st.markdown("## Recommended learning resources")
    resources = roadmap.get("resources", [])
    if resources:
        for resource in resources:
            name = resource.get("name", "Learning resource")
            provider = resource.get("provider", "")
            resource_type = resource.get("type", "")
            st.markdown(f"**{name}** — {provider} · {resource_type}")
            if resource.get("why_useful"):
                st.write(resource["why_useful"])
            url = resource.get("url", "")
            if isinstance(url, str) and url.startswith(("https://", "http://")):
                st.markdown(f"[Open resource]({url})")
            st.divider()
    else:
        st.info("No specific resources were provided. Use the topic list to find trusted learning materials.")

    st.markdown("## Milestones")
    milestones = roadmap.get("milestones", [])
    if milestones:
        for milestone in milestones:
            st.markdown(f"**{milestone.get('name', 'Milestone')}** · {milestone.get('when', '')}")
            if milestone.get("success_criteria"):
                st.write(milestone["success_criteria"])
    else:
        st.info("No separate milestones were returned.")

    capstone = roadmap.get("capstone_project", {})
    if capstone:
        st.markdown("## Final capstone project")
        st.markdown(f"### {capstone.get('title', 'Capstone project')}")
        if capstone.get("description"):
            st.write(capstone["description"])
        if capstone.get("requirements"):
            st.markdown("**Requirements**")
            render_bullets(capstone["requirements"])
        if capstone.get("suggested_deliverables"):
            st.markdown("**Suggested deliverables**")
            render_bullets(capstone["suggested_deliverables"])

    study_method = roadmap.get("study_method", [])
    if study_method:
        st.markdown("## Recommended study approach")
        render_bullets(study_method)




def roadmap_to_markdown(roadmap: dict[str, Any]) -> str:
    """Create a readable Markdown copy for the learner (not a data-store format)."""
    lines = [
        f"# {roadmap.get('title', 'Learning Roadmap')}",
        "",
        roadmap.get("overview", ""),
        "",
        f"- **Duration:** {roadmap.get('duration_weeks', '—')} weeks",
        f"- **Study time:** {roadmap.get('hours_per_week', '—')} hours/week",
        f"- **Estimated total:** {roadmap.get('estimated_total_hours', '—')} hours",
        "",
    ]
    if roadmap.get("target_outcome"):
        lines += ["## Target outcome", roadmap["target_outcome"], ""]
    if roadmap.get("starting_point"):
        lines += ["## Starting point", roadmap["starting_point"], ""]
    if roadmap.get("workload_note"):
        lines += ["## Workload note", roadmap["workload_note"], ""]
    for i, phase in enumerate(roadmap.get("phases", []), 1):
        lines += [
            f"## Phase {i}: {phase.get('name', 'Learning phase')}",
            "",
            phase.get("purpose", ""),
            "",
            f"**Duration:** {phase.get('duration_weeks', '?')} week(s)",
            "",
        ]
        if phase.get("outcome"):
            lines += [f"**Outcome:** {phase['outcome']}", ""]
        for topic in phase.get("topics", []):
            lines += [f"### {topic.get('name', 'Topic')}", ""]
            if topic.get("description"):
                lines += [topic["description"], ""]
            if topic.get("subtopics"):
                lines += ["**Subtopics**"]
                lines += [f"- {x}" for x in topic["subtopics"]]
                lines += [""]
            if topic.get("practice"):
                lines += ["**Practice**"]
                lines += [f"- {x}" for x in topic["practice"]]
                lines += [""]
        if phase.get("mini_project"):
            lines += ["**Mini-project**", phase["mini_project"], ""]
    if roadmap.get("weekly_plan"):
        lines += ["## Weekly plan", ""]
        for week in roadmap["weekly_plan"]:
            lines += [f"### Week {week.get('week', '')}: {week.get('focus', '')}", ""]
            lines += [f"- {x}" for x in week.get("activities", [])]
            if week.get("deliverable"):
                lines += [f"**Deliverable:** {week['deliverable']}"]
            lines += [""]
    if roadmap.get("resources"):
        lines += ["## Resources", ""]
        for resource in roadmap["resources"]:
            lines += [f"### {resource.get('name', 'Resource')}", ""]
            lines += [f"- Provider: {resource.get('provider', '')}"]
            if resource.get("type"):
                lines += [f"- Type: {resource['type']}"]
            if resource.get("url", "").startswith(("https://", "http://")):
                lines += [f"- Link: {resource['url']}"]
            if resource.get("why_useful"):
                lines += [resource["why_useful"]]
            lines += [""]
    if roadmap.get("milestones"):
        lines += ["## Milestones", ""]
        for item in roadmap["milestones"]:
            lines += [f"### {item.get('name', 'Milestone')} — {item.get('when', '')}", ""]
            lines += [item.get("success_criteria", ""), ""]
    capstone = roadmap.get("capstone_project", {})
    if capstone:
        lines += ["## Capstone project", "", f"### {capstone.get('title', 'Final project')}", ""]
        lines += [capstone.get("description", ""), ""]
        for requirement in capstone.get("requirements", []):
            lines += [f"- {requirement}"]
        lines += [""]
    return "\\n".join(lines).strip() + "\\n"


# ----------------------------- User interface -----------------------------

st.markdown(
    """
    <div class="hero">
      <h1>🎓 AI-Powered Learning Roadmap Generator</h1>
      <p class="muted">
        Turn your learning goal into a structured, practical plan tailored to
        your current knowledge, available time, and target duration.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Build your roadmap")
    with st.form("roadmap_form"):
        skill = st.text_input(
            "What skill do you want to learn?",
            placeholder="e.g. Python, data analysis, digital marketing",
        )
        current_level = st.selectbox(
            "Your current knowledge level",
            ["Beginner", "Intermediate", "Good knowledge"],
            help="Choose the level that best describes what you already know.",
        )
        duration = st.slider(
            "Target completion duration (weeks)",
            min_value=2,
            max_value=52,
            value=12,
            step=1,
        )
        hours_per_week = st.number_input(
            "Study hours available per week",
            min_value=1.0,
            max_value=60.0,
            value=7.0,
            step=1.0,
        )
        learning_goal = st.text_area(
            "What do you want to achieve? (optional)",
            placeholder="e.g. Build a portfolio and become job-ready",
            height=85,
        )
        focus_preferences = st.text_area(
            "Any preferred focus or learning style? (optional)",
            placeholder="e.g. More hands-on projects, free resources, practical applications",
            height=85,
        )
        model = st.text_input(
            "Groq model",
            value=get_secret("GROQ_MODEL", DEFAULT_MODEL),
            help="The default model can be changed in Streamlit Secrets using GROQ_MODEL.",
        )
        submitted = st.form_submit_button(
            "Generate my learning roadmap",
            type="primary",
            use_container_width=True,
        )

    #st.caption("Your API key is read securely from Streamlit Secrets.")
    #st.caption("This initial version does not save roadmaps or track completion.")

if "roadmap" not in st.session_state:
    st.session_state.roadmap = None

if submitted:
    if not skill.strip():
        st.sidebar.error("Please enter a skill you want to learn.")
    elif hours_per_week * duration <= 0:
        st.sidebar.error("Please enter a valid study schedule.")
    else:
        try:
            with st.spinner("Designing your personalized learning roadmap..."):
                st.session_state.roadmap = generate_roadmap(
                    skill=skill.strip(),
                    current_level=current_level,
                    duration=duration,
                    hours_per_week=float(hours_per_week),
                    learning_goal=learning_goal.strip(),
                    focus_preferences=focus_preferences.strip(),
                    model=model.strip() or DEFAULT_MODEL,
                )
            st.success("Your learning roadmap is ready!")
        except Exception as exc:
            st.session_state.roadmap = None
            st.error(f"Could not generate the roadmap: {exc}")
            st.caption(
                "Check that GROQ_API_KEY is set correctly in Streamlit Secrets "
                "and that the selected Groq model is available to your account."
            )

if st.session_state.roadmap:
    render_roadmap(st.session_state.roadmap)
    st.download_button(
        "Download roadmap as Markdown",
        data=roadmap_to_markdown(st.session_state.roadmap),
        file_name="my_learning_roadmap.md",
        mime="text/markdown",
        help="Download a readable copy of your learning roadmap.",
    )
else:
    st.markdown("### How it works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 1. Set your goal")
        st.write("Enter the skill, your current level, target duration, and weekly study time.")
    with col2:
        st.markdown("#### 2. Generate a plan")
        st.write("Groq creates a structured roadmap with phases, topics, exercises, and resources.")
    with col3:
        st.markdown("#### 3. Start learning")
        st.write("Follow the weekly plan and use the milestones to review your progress.")
    st.info("Complete the form in the sidebar and select **Generate my learning roadmap** to begin.")

st.divider()
st.caption(
    "Prototype version · Roadmaps exist in the active app session only. "
    "Database-backed accounts and progress tracking will be added in a later version."
)
