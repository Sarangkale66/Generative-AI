from dotenv import load_dotenv
load_dotenv()

import pymupdf4llm
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


class ResumeEvaluation(BaseModel):
    ats_score: int
    match_level: str
    matched_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    improvement_suggestions: list[str]
    final_recommendation: str

model = ChatGroq(model="openai/gpt-oss-120b").with_structured_output(ResumeEvaluation, method="json_mode")

# requirement 1: 
resume_text = pymupdf4llm.to_markdown("./public/resume.pdf")

# requirement 2: 
job_description="""
We are looking for a skilled Web Developer to join our team, responsible for designing and developing websites that meet the company's standards. The ideal candidate will have a strong foundation in web development principles and technologies.
Roles and Responsibility
Design and develop visually appealing and user-friendly websites using HTML, CSS, and JavaScript.
Collaborate with cross-functional teams to identify project requirements and deliver high-quality solutions.
Develop and maintain website content, including text, images, and multimedia features.
Ensure website compatibility across various browsers, devices, and operating systems.
Troubleshoot and resolve website issues, such as bugs and performance problems.
Stay up-to-date with the latest web development trends, technologies, and best practices.
Job Requirements
Proficiency in HTML, CSS, JavaScript, and related web development frameworks.
Strong understanding of web design principles, human-computer interaction, and user experience.
Experience with database management systems, such as MySQL or MongoDB.
Familiarity with front-end development tools, such as React or Angular.
Excellent problem-solving skills, attention to detail, and ability to work under deadlines.
Strong communication and teamwork skills, with the ability to collaborate effectively with designers, developers, and stakeholders.
Role: Back End Developer
Industry Type: IT Services & Consulting
Department: Engineering - Software & QA
Employment Type: Full Time, Permanent
Role Category: Software Development
Education
UG: Any Graduate
PG: Any Postgraduate
Key Skills
css python operating systems javascript sql angular database management react. js computer java microsoft windows web application framework j2ee html web development mysql design principles web designing agile mongodb communication 
skills jira
"""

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
print("response: ", json_data)