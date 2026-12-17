
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import pymupdf4llm
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


st.set_page_config(
    page_title="ATS Resume Evaluator",
    page_icon="📄",
    layout="wide"
)

st.title("📄 ATS Resume Evaluator")
st.caption("Analyze your resume against a job description using AI.")

class ResumeEvaluation(BaseModel):
    ats_score: int
    match_level: str
    matched_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    improvement_suggestions: list[str]
    final_recommendation: str


model = ChatGroq(
    model="openai/gpt-oss-120b"
).with_structured_output(
    ResumeEvaluation,
    method="json_mode"
)


# Job Description Input
st.subheader("1. Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=250,
    placeholder="Enter the job description..."
)


# Resume Upload
st.subheader("2. Upload Resume")

uploaded_file = st.file_uploader(
    "Upload your resume (PDF)",
    type=["pdf"]
)


# Evaluate Button
if st.button("Evaluate Resume", type="primary", use_container_width=True):

    if not uploaded_file:
        st.warning("Please upload a resume PDF.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        try:
            with st.spinner("Extracting resume data and evaluating..."):

                # requirement 1:
                with open("temp_resume.pdf", "wb") as file:
                    file.write(uploaded_file.getbuffer())

                resume_text = pymupdf4llm.to_markdown("./temp_resume.pdf")

                # requirement 2:
                # job_description is received from Streamlit input above.

                # requirement 3:
                prompt = PromptTemplate(
                    input_variables=["resume_data", "job_description"],
                    template="""
You are an expert Applicant Tracking System (ATS) Resume Evaluator.

Your task is to analyze a candidate's resume against a given job description.

### Resume Data:
{resume_data}

### Job Description:
{job_description}

### Evaluation Instructions:

1. Analyze how well the candidate's skills match the job requirements.
2. Evaluate relevant work experience.
3. Evaluate educational qualifications.
4. Identify relevant projects and certifications.
5. Identify important missing skills and qualifications.
6. Calculate an ATS compatibility score between 0 and 100.

### Scoring Criteria:

- Skills Match: 40 points
- Work Experience: 25 points
- Education: 15 points
- Projects: 10 points
- Certifications: 10 points

### Important Rules:

- Give scores based on actual information present in the resume.
- Never assume missing skills or experience.
- Do not reward keyword stuffing.
- Do not penalize candidates for missing information that is not required.
- Consider equivalent skills and technologies.
- Evaluate candidates based on job-related qualifications only.

### Expected Output:

Return the result in the following JSON format:

{{
    "ats_score": 0,
    "match_level": "Good",
    "matched_skills": [],
    "missing_skills": [],
    "strengths": [],
    "improvement_suggestions": [],
    "final_recommendation": ""
}}

Return only valid JSON without Markdown formatting.
""")

                formatted_prompt = prompt.invoke({
                    "resume_data": resume_text,
                    "job_description": job_description
                })

                response = model.invoke(formatted_prompt)

                json_data = response.model_dump()

            # Display Results
            st.success("Resume evaluation completed!")

            st.divider()

            st.subheader("3. ATS Evaluation Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "ATS Score",
                    f"{json_data['ats_score']}/100"
                )

            with col2:
                st.metric(
                    "Match Level",
                    json_data["match_level"]
                )

            st.progress(
                max(0, min(100, json_data["ats_score"])) / 100
            )

            st.divider()

            # Matched Skills
            st.subheader("✅ Matched Skills")

            if json_data["matched_skills"]:
                st.write(", ".join(json_data["matched_skills"]))
            else:
                st.info("No matched skills found.")

            # Missing Skills
            st.subheader("❌ Missing Skills")

            if json_data["missing_skills"]:
                st.write(", ".join(json_data["missing_skills"]))
            else:
                st.info("No missing skills found.")

            st.divider()

            # Strengths and Improvements
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("💪 Strengths")

                for strength in json_data["strengths"]:
                    st.markdown(f"- {strength}")

            with col2:
                st.subheader("🚀 Improvement Suggestions")

                for suggestion in json_data["improvement_suggestions"]:
                    st.markdown(f"- {suggestion}")

            st.divider()

            # Final Recommendation
            st.subheader("📝 Final Recommendation")

            st.write(json_data["final_recommendation"])

            # JSON Output
            with st.expander("View Complete JSON Response"):
                st.json(json_data)

            # Download JSON
            st.download_button(
                label="Download Evaluation JSON",
                data=__import__("json").dumps(json_data, indent=4),
                file_name="resume_evaluation.json",
                mime="application/json"
            )

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")
