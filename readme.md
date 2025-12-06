Nishat Nayla Labiba
University Of South Florida
11 Nov 2025

In this project I have tried to generate text-to-SQL using RAG. 

### Dataset : BIRD Dataset

I have used bird23-train-filtered dataset for this purpose. You can download the dataset from the given link. 

Dataset URL: [https://huggingface.co/datasets/birdsql/bird23-train-filtered]

### Overview: BIRD Dataset

The BIRD (BIg Bench for Database Grounded Text-to-SQL) dataset provides a challenging real-world benchmark for text-to-SQL tasks. It includes:

- **6,601 high-quality text-to-SQL pairs** (filtered from the original 9,428 examples)
- **69 databases** across various domains (finance, sports, education, etc.)
- Natural language questions with corresponding SQL queries
- **Evidence annotations** that provide critical domain knowledge
- A variety of SQL complexity levels, including complex joins, aggregations, and filters.

1. All my code files are in folder "text-to-sql-agent".
2. Please keep the downloaded database in the folder "text-to-sql-agent -> data."
3. All the results are in "Output" folder.
4. To understand what I am doing with the project, A video link is given in the text file named "Video Link".

To run the code:
1. Please follow the text note named "System Requirements" to meet all requirements.
2. Open Folder named "text-to-sql-agent" with vscode. 
2. run "sqlite_install.py"
3. run "prepare_evidence.py"
4. run "custom_sql_agent.py"
5. run "gradio_app.py" for UI visualization of the project and visit link http://0.0.0.0:7860.

