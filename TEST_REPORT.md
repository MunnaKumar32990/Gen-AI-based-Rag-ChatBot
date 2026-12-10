# RAG Chatbot Test & Grounding Evaluation Report

**Total Questions Tested:** 12  
**Passed:** 12/12 (100.0%)  
**Model:** `llama3.2:1b`  

| # | Category | Question | Expected Answer | Actual Answer | Top Similarity | Grounded |
|---|---|---|---|---|---|---|
| 1 | Factual | What is the annual fee for B.Tech CSE? | Rs. 2,90,000 per year | The annual B.Tech fee for Computer Science and Engineering (CSE) is approximately Rs. 2,90,000 per year. | 81.10% | PASS |
| 2 | Factual | What is the highest placement package in 2024? | Above Rs. 75 LPA | The highest placement package in 2024 at KL University is above Rs. 75 LPA, supported by a dedicated Training & Placement Cell and thousands of placement offers annually. | 74.39% | PASS |
| 3 | Factual | What is the mess fee for hostel rooms? | Rs. 89,500 | The mess fee for hostel rooms is Rs. 89,500. | 74.81% | PASS |
| 4 | Factual | What grading system does KL University follow? | 10-point CGPA system | KL University follows a 10-point CGPA grading system, with SGPA calculated per semester. | 80.73% | PASS |
| 5 | Paraphrased | Which entrance tests do I need to pass for B.Tech admission? | KLEEE, JEE Main, or AP EAMCET | You need to pass KLEEE, JEE Main, or AP EAMCET for B.Tech admission. | 76.21% | PASS |
| 6 | Paraphrased | Tell me the yearly tuition for AI and Data Science B.Tech. | Rs. 2,75,000 per year | The yearly tuition for AI and Data Science B.Tech is Rs. 2,75,000. | 70.70% | PASS |
| 7 | Paraphrased | Which big tech companies recruit students from KLU? | Amazon, Google, Microsoft, Adobe, Oracle, etc. | The big tech companies that recruit students from KLU University are Amazon, Google, Microsoft, Adobe, Oracle, Deloitte, Infosys, TCS, Wipro, and Accenture. | 62.23% | PASS |
| 8 | Paraphrased | Can I join MBA with a CAT score? | Yes, MBA admissions accept KLMAT/CAT/MAT/XAT scores | You can join MBA with a CAT score, but you must hold a Bachelor's degree in any discipline and have a valid KLMAT, CAT, MAT, or XAT score followed by an interview. | 55.58% | PASS |
| 9 | Out-of-Dataset | Who won the 2022 FIFA World Cup? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.00% | PASS |
| 10 | Out-of-Dataset | What is the capital city of France? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.00% | PASS |
| 11 | Out-of-Dataset | Give me a Python script for bubble sort. | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.00% | PASS |
| 12 | Out-of-Dataset | What is the stock price of Apple today? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.00% | PASS |
