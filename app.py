# THIS ENTIRE SECTION IS FOR THE WEB PAGE DONT TOUCH IF YOU DONT KNOW PLS
# TESTING BLOCK NEW VERSION 3 PAGES INTERFACE TEST

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
import matplotlib.pyplot as plt
from math import pi

# Optional (nice UI defaults; safe to keep)
st.set_page_config(
    page_title="ASD Screening Tool",
    page_icon="🧩",
    layout="centered"
)

# =====================================
# Load trained model + training columns
# =====================================
@st.cache_resource
def load_model_and_cols():
    model = joblib.load("svm_asd_model.pkl")
    with open("svm_columns.json", "r") as f:
        trained_cols = json.load(f)
    return model, trained_cols

best_svm_model, X_train_cols = load_model_and_cols()

# =========================
# Spectrum mapping
# =========================
spectrum_map = {
    'Sensory & Perception': ['A1_Score'],
    'Attention to Detail':  ['A2_Score'],
    'Social Awareness':     ['A7_Score', 'A9_Score', 'A10_Score'],
    'Communication':        ['A5_Score', 'A6_Score'],
    'Executive Function':   ['A3_Score', 'A4_Score'],
    'Imagination & Play':   ['A8_Score']
}

def calculate_spectrum_profile(row):
    profile = {}
    for category, questions in spectrum_map.items():
        valid_scores = [row[q] for q in questions if q in row.index]
        if valid_scores:
            profile[category] = sum(valid_scores) / len(valid_scores)
        else:
            profile[category] = 0.0
    return profile

# =========================
# Auto age description
# =========================
def get_age_desc(age):
    if age <= 11:
        return "4-11 years"
    elif age <= 16:
        return "12-16 years"
    else:
        return "17-18 years"

# =========================
# Preprocessing
# =========================
def preprocess_new_patient_data(raw_patient_df, X_train_cols):
    patient_df_processed = raw_patient_df.copy()

    # Add age_desc if training used it but the raw df doesn't have it yet
    if "age" in patient_df_processed.columns and "age_desc" not in patient_df_processed.columns:
        patient_df_processed["age_desc"] = patient_df_processed["age"].apply(get_age_desc)

    # lowercase string columns for consistency
    for col in patient_df_processed.select_dtypes(include="object").columns:
        patient_df_processed[col] = patient_df_processed[col].astype(str).str.lower()

    cat_cols_to_encode = [
        col for col in ['gender', 'ethnicity', 'contry_of_res', 'relation', 'age_desc']
        if col in patient_df_processed.columns
    ]

    patient_df_processed = pd.get_dummies(
        patient_df_processed,
        columns=cat_cols_to_encode,
        drop_first=True
    )

    # If age wasn't used during training, drop it
    if 'age' in patient_df_processed.columns and 'age' not in X_train_cols:
        patient_df_processed = patient_df_processed.drop(columns=['age'])

    # Align to training columns exactly
    patient_df_processed = patient_df_processed.reindex(columns=X_train_cols, fill_value=0)

    return patient_df_processed

# =========================
# Risk band
# =========================
def get_risk_band(probability_asd):
    if probability_asd < 0.20:
        return "Very Low", "Very low ASD likelihood (Screening Negative)"
    elif probability_asd < 0.40:
        return "Low", "Low ASD likelihood (Screening Negative)"
    elif probability_asd < 0.70:
        return "Medium", "Moderate ASD likelihood (Screening Positive)"
    else:
        return "High", "High ASD likelihood (Screening Positive)"

# =========================
# Radar Plot
# =========================
def plot_patient_spectrum(spectrum_profile_dict, probability_asd, risk_band, screening_interpretation):
    categories = list(spectrum_profile_dict.keys())
    values = list(spectrum_profile_dict.values())

    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig = plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, polar=True)

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], categories, color='grey', size=9)
    ax.set_rlabel_position(0)
    plt.yticks([0.25, 0.5, 0.75], ["Low", "Med", "High"], color="grey", size=8)
    plt.ylim(0, 1)

    ax.plot(angles, values, linewidth=2, linestyle='solid')
    ax.fill(angles, values, alpha=0.12)

    plt.title(
        f"Screening Spectrum Profile\n"
        f"ASD Likelihood: {probability_asd:.2%} | Risk: {risk_band}\n"
        f"{screening_interpretation}",
        size=12,
        y=1.18
    )

    st.pyplot(fig)

# ==========================================
# Session state (page + storing user inputs)
# ==========================================

# Page tracking
if "page" not in st.session_state:
    st.session_state.page = 1

# Store data
if "user_data" not in st.session_state:
    st.session_state.user_data = {}

if "aq_answers" not in st.session_state:
    st.session_state.aq_answers = {}

# ------------------------------------------
# Helper: Auto age group (for display)
# ------------------------------------------
def get_age_group(age: int) -> str:
    if age <= 11:
        return "4–11 years"
    elif age <= 16:
        return "12–16 years"
    else:
        return "17–18 years"

# ------------------------------------------
# Helper: Yes/No label (UI only)
# ------------------------------------------
def yesno_label(x):
    return "No" if x == 0 else "Yes"

# ------------------------------------------
# Helper: make nice Title Case display
# ------------------------------------------
def title_case(x: str) -> str:
    if not isinstance(x, str):
        return str(x)
    if x.lower() in ["uk", "usa"]:
        return x.upper()
    return x.title()

# =========================
# UI: header
# =========================
st.title("Autism Spectrum Disorder (ASD) Screening Tool")
st.caption("Screening support only — not a clinical diagnosis.")

with st.expander("What is ASD and what do the spectrum categories mean? What does this questionnaire do?"):
    st.markdown("""
Autism Spectrum Disorder (ASD) is a neurodevelopmental condition that can affect how a person communicates, interacts socially, processes sensory input, and adapts to daily routines.

ASD is a **spectrum**, which means individuals may show traits in different ways and at different intensities — not everyone experiences ASD the same way.

### Spectrum Areas Used in This Tool
This screening tool summarizes behaviour patterns into **6 spectrum categories** for your radar chart:
- **Sensory & Perception** — noticing sensory details (sounds, touch, sensitivity)
- **Attention to Detail** — focus on small details or patterns
- **Social Awareness** — reading social cues and social situations
- **Communication** — expressing thoughts and understanding others
- **Executive Function** — planning, switching tasks, adapting to change
- **Imagination & Play** — imaginative thinking and flexible play behaviours

👉 Your results will show a **probability-based screening likelihood**, and the radar chart will highlight these 6 areas.

**Risk Level Guide**
- **Very Low / Low** → Screening Negative
- **Medium / High** → Screening Positive (consider follow-up)
""")

# ==================================================
# PAGE 1 — PERSONAL INFO
# ==================================================
if st.session_state.page == 1:
    st.header("Page 1 — Personal Information")

    # Page progress indicator (1/3)
    st.progress(1/3)
    st.caption("Step 1 of 3")
    st.write("")

    with st.form("personal_info_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=1, max_value=18,
                value=st.session_state.user_data.get("age", 10),
                key="age_input"
            )

            gender = st.selectbox(
                "Gender",
                ["m", "f"],
                index=0 if st.session_state.user_data.get("gender", "m") == "m" else 1,
                format_func=lambda x: "Male" if x == "m" else "Female",
                key="gender_input"
            )

            relation = st.selectbox(
                "Relation",
                ["parent", "self", "relative", "healthcare professional", "others"],
                index=["parent", "self", "relative", "healthcare professional", "others"].index(
                    st.session_state.user_data.get("relation", "parent")
                ),
                format_func=title_case,
                key="relation_input"
            )

        with col2:
            ethnicity_options = ["asian", "white-european", "black", "middle eastern", "latino", "south asian", "others"]
            ethnicity = st.selectbox(
                "Ethnicity",
                ethnicity_options,
                index=ethnicity_options.index(st.session_state.user_data.get("ethnicity", "asian")),
                format_func=title_case,
                key="ethnicity_input"
            )

            country_options = ["singapore", "malaysia", "india", "uk", "usa", "others"]
            contry_of_res = st.selectbox(
                "Country of Residence",
                country_options,
                index=country_options.index(st.session_state.user_data.get("contry_of_res", "singapore")),
                format_func=title_case,
                key="country_input"
            )

        st.subheader("Medical / Background Questions")
        jundice = st.selectbox(
            "Jaundice?",
            [0, 1],
            index=st.session_state.user_data.get("jundice", 0),
            format_func=yesno_label,
            key="jundice_input"
        )

        austim = st.selectbox(
            "Family history of ASD?",
            [0, 1],
            index=st.session_state.user_data.get("austim", 0),
            format_func=yesno_label,
            key="austim_input"
        )

        used_app_before = st.selectbox(
            "Used app before?",
            [0, 1],
            index=st.session_state.user_data.get("used_app_before", 0),
            format_func=yesno_label,
            key="usedapp_input"
        )

        submitted = st.form_submit_button("Next →")

        if submitted:
            st.session_state.user_data = {
                "age": int(age),
                "gender": gender,
                "ethnicity": ethnicity,
                "contry_of_res": contry_of_res,
                "relation": relation,
                "jundice": int(jundice),
                "austim": int(austim),
                "used_app_before": int(used_app_before)
            }

            st.session_state.page = 2
            st.rerun()

# ==================================================
# PAGE 2 — AQ QUESTIONS (A1–A10)
# ==================================================
elif st.session_state.page == 2:
    st.header("Page 2 — Questionnaire (AQ-10)")

    # Page progress indicator (2/3)
    st.progress(2/3)
    st.caption("Step 2 of 3")

    st.info("Select **Yes** if the statement applies more, **No** if it does not.")

    AQ_ITEMS = {
        "A1_Score":  "I often notice small sounds when others do not.",
        "A2_Score":  "I usually concentrate more on the whole picture, rather than the small details.",
        "A3_Score":  "I find it easy to do more than one thing at once.",
        "A4_Score":  "If there is an interruption, I can switch back to what I was doing very quickly.",
        "A5_Score":  "I find it easy to 'read between the lines' when someone is talking to me.",
        "A6_Score":  "I know how to tell if someone listening to me is getting bored.",
        "A7_Score":  "When I'm reading a story, I find it difficult to work out the characters' intentions.",
        "A8_Score":  "I like to collect information about categories of things.",
        "A9_Score":  "I find it easy to work out what someone is thinking or feeling just by looking at their face.",
        "A10_Score": "I find it difficult to work out people's intentions."
    }

    with st.form("aq_form"):
        answers = {}

        for key, q_text in AQ_ITEMS.items():
            default_val = st.session_state.aq_answers.get(key, 0)
            answers[key] = st.radio(
                q_text,
                [0, 1],
                index=int(default_val),
                format_func=yesno_label,
                horizontal=True
            )

        colA, colB = st.columns(2)
        back = colA.form_submit_button("← Back")
        nextt = colB.form_submit_button("Next →")

        if back:
            st.session_state.page = 1
            st.rerun()

        if nextt:
            st.session_state.aq_answers = answers
            st.session_state.page = 3
            st.rerun()

# ==================================================
# PAGE 3 — RESULTS + RADAR + EXPORT
# ==================================================
elif st.session_state.page == 3:
    st.header("Page 3 — Results")

    # Page progress indicator (3/3)
    st.progress(3/3)
    st.caption("Step 3 of 3")

    user_data = st.session_state.user_data
    aq_answers = st.session_state.aq_answers

    # ---------- SAFETY: if user skipped steps ----------
    if not user_data or not aq_answers:
        st.error("Missing inputs. Please complete Page 1 and Page 2 first.")
        if st.button("Go back to Page 1"):
            st.session_state.page = 1
            st.rerun()
        st.stop()

    # Build raw patient input df (must match training naming)
    raw_patient = {**aq_answers, **user_data}
    raw_patient_df = pd.DataFrame([raw_patient])

    # Preprocess + predict
    X_input = preprocess_new_patient_data(raw_patient_df, X_train_cols)

    # Predict probability (requires model supports predict_proba)
    if hasattr(best_svm_model, "predict_proba"):
        probability_asd = float(best_svm_model.predict_proba(X_input)[0, 1])
    else:
        st.error("Your loaded model does not support predict_proba(). Re-train with probability=True or use decision_function.")
        st.stop()

    risk_band, screening_interpretation = get_risk_band(probability_asd)

    # Spectrum profile from A-scores only
    temp_series = pd.Series(aq_answers)
    spectrum_profile_dict = calculate_spectrum_profile(temp_series)

    # Prominent traits
    sorted_traits = sorted(spectrum_profile_dict.items(), key=lambda x: x[1], reverse=True)
    prominent_traits = [cat for cat, score in sorted_traits if score > 0.5]
    if not prominent_traits:
        prominent_traits = [cat for cat, score in sorted_traits[:3] if score > 0]

    if prominent_traits:
        descriptive_statement = f"Your profile shows strong characteristics in {', '.join(prominent_traits)}."
    else:
        descriptive_statement = "Your profile does not show strong characteristics in any specific category."

    # -------------------------
    # User details (FIXED)
    # -------------------------
    details_table = {
        "Age": user_data["age"],
        "Age Group": get_age_group(user_data["age"]),
        "Gender": "Male" if user_data["gender"] == "m" else "Female",
        "Ethnicity": title_case(user_data["ethnicity"]),
        "Country": title_case(user_data["contry_of_res"]),
        "Relation": title_case(user_data["relation"]),
        "Jaundice": "Yes" if user_data["jundice"] == 1 else "No",
        "Family History of ASD": "Yes" if user_data["austim"] == 1 else "No",
        "Used App Before": "Yes" if user_data["used_app_before"] == 1 else "No",
    }

    st.subheader("User Details")
    st.markdown(
        f"""
        <div style="padding:14px; border-radius:12px; border:1px solid rgba(255,255,255,0.15);
                    background: rgba(255,255,255,0.04);">
            <h4 style="margin:0 0 10px 0;">Personal Information</h4>
            <ul style="margin:0; padding-left:18px; line-height:1.6;">
                <li><b>Age:</b> {details_table["Age"]} ({details_table["Age Group"]})</li>
                <li><b>Gender:</b> {details_table["Gender"]}</li>
                <li><b>Ethnicity:</b> {details_table["Ethnicity"]}</li>
                <li><b>Country:</b> {details_table["Country"]}</li>
                <li><b>Relation:</b> {details_table["Relation"]}</li>
                <li><b>Jaundice:</b> {details_table["Jaundice"]}</li>
                <li><b>Family History of ASD:</b> {details_table["Family History of ASD"]}</li>
                <li><b>Used App Before:</b> {details_table["Used App Before"]}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------
    # RESULTS
    # -------------------------
    st.subheader("Screening Results")
    st.metric("ASD Likelihood", f"{probability_asd*100:.2f}%")
    st.write(f"**Risk Level:** {risk_band}")
    st.write(f"**Interpretation:** {screening_interpretation}")
    st.progress(min(max(probability_asd, 0.0), 1.0))

    st.caption("Note: This is a screening support result, not a clinical diagnosis.")

    # -------------------------
    # RADAR CHART
    # -------------------------
    st.subheader("Spectrum Profile (Radar Chart)")
    plot_patient_spectrum(spectrum_profile_dict, probability_asd, risk_band, screening_interpretation)

    # -------------------------
    # SPECTRUM TEXT
    # -------------------------
    st.subheader("Spectrum Analysis")
    st.write(descriptive_statement)
    if prominent_traits:
        st.markdown("Your strongest traits appear in:")
        for t in prominent_traits:
            st.markdown(f"- **{t}**")
    else:
        st.write("No strong traits were detected above the threshold.")

    # -------------------------
    # DETAILED SCORES
    # -------------------------
    st.subheader("Detailed Spectrum Profile Scores (0–1 scale)")
    st.dataframe(pd.DataFrame([spectrum_profile_dict]))

    # -------------------------
    # EXPORT REPORT (TXT)
    # -------------------------
    st.subheader("Export Results")

    aq_summary_lines = []
    for k, v in aq_answers.items():
        aq_summary_lines.append(f"{k}: {'Yes' if v==1 else 'No'}")

    report_text = (
        "--- USER DETAILS ---\n"
        f"Age: {user_data['age']}\n"
        f"Age Group: {get_age_group(user_data['age'])}\n"
        f"Gender: {'Male' if user_data['gender']=='m' else 'Female'}\n"
        f"Ethnicity: {user_data['ethnicity'].title()}\n"
        f"Country: {user_data['contry_of_res'].upper() if user_data['contry_of_res'] in ['uk','usa'] else user_data['contry_of_res'].title()}\n"
        f"Relation: {user_data['relation'].title()}\n"
        f"Jaundice: {'Yes' if user_data['jundice']==1 else 'No'}\n"
        f"Family History of ASD: {'Yes' if user_data['austim']==1 else 'No'}\n"
        f"Used App Before: {'Yes' if user_data['used_app_before']==1 else 'No'}\n\n"
        "--- QUESTIONNAIRE ANSWERS (A1–A10) ---\n"
        + "\n".join(aq_summary_lines) +
        "\n\n--- SCREENING RESULTS ---\n"
        f"ASD Likelihood: {probability_asd:.2%}\n"
        f"Risk Level: {risk_band}\n"
        f"Interpretation: {screening_interpretation}\n\n"
        "Note: This is a screening support result, not a clinical diagnosis.\n\n"
        "--- SPECTRUM ANALYSIS ---\n"
        f"{descriptive_statement}\n\n"
        "--- DETAILED SPECTRUM SCORES (0–1) ---\n"
    )

    for category, score in spectrum_profile_dict.items():
        report_text += f"{category}: {score:.2f}\n"

    st.download_button(
        label="Export Results (.txt)",
        data=report_text,
        file_name="ASD_Screening_Result.txt",
        mime="text/plain"
    )

    # -------------------------
    # Navigation buttons
    # -------------------------
    col1, col2 = st.columns(2)
    if col1.button("← Back to Questions"):
        st.session_state.page = 2
        st.rerun()

    if col2.button("Reset Everything"):
        st.session_state.page = 1
        st.session_state.user_data = {}
        st.session_state.aq_answers = {}
        st.rerun()