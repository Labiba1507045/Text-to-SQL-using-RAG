"""
Gradio Application for Custom SQL Agent with RAG
"""
import gradio as gr
from custom_sql_agent import CustomSQLAgent
import os
import json
import pandas as pd

# Global agent variable
agent = None
current_db_id = None

def get_available_databases():
    """Get list of available databases"""
    db_dir = "data/bird/train/train_databases"
    evidence_dir = "data/evidence_store"
    
    if not os.path.exists(db_dir):
        return []
    
    databases = []
    for db_folder in os.listdir(db_dir):
        db_path = os.path.join(db_dir, db_folder, f"{db_folder}.sqlite")
        evidence_file = os.path.join(evidence_dir, f"{db_folder}.json")
        
        if os.path.exists(db_path) and os.path.exists(evidence_file):
            databases.append(db_folder)
    
    return sorted(databases)

def load_database(db_name):
    """Load a database and initialize the agent"""
    global agent, current_db_id
    
    if not db_name:
        return "Please select a database", "", ""
    
    db_path = f"data/bird/train/train_databases/{db_name}/{db_name}.sqlite"
    evidence_path = "data/evidence_store"
    
    status_msg = f"Loading database: {db_name}...\n"
    
    agent = CustomSQLAgent(
        db_path=db_path,
        db_id=db_name,
        evidence_path=evidence_path,
        model="llama3"
    )
    current_db_id = db_name
    
    status_msg += "✓ Database loaded successfully!\n"
    
    # Get schema
    schema = agent.schema_loader.get_schema_string()
    
    # Get sample questions
    evidence_file = os.path.join(evidence_path, f"{db_name}.json")
    sample_questions = ""
    with open(evidence_file, 'r') as f:
        evidence_data = json.load(f)
        sample_questions = "Sample Questions:\n"
        for i, entry in enumerate(evidence_data[:5], 1):
            if entry.get('question'):
                sample_questions += f"{i}. {entry['question']}\n"
    
    return status_msg, schema, sample_questions

def process_query(question):
    """Process a user query"""
    global agent, current_db_id
    
    if agent is None:
        return (
            "❌ Please load a database first!",
            "",
            "",
            None,
            "",
            None
        )
    
    if not question or question.strip() == "":
        return (
            "❌ Please enter a question!",
            "",
            "",
            None,
            "",
            None
        )
    
    # Process the query
    result = agent.process_query(question)
    
    # Format status
    if result['success']:
        status = f"✓ Query executed successfully\n"
        status += f"Database: {current_db_id}\n"
        status += f"Rows returned: {result['results']['row_count']}"
    else:
        status = f"❌ Query execution failed\n"
        status += f"Error: {result['results']['error']}"
    
    # Format SQL
    sql = result['sql']
    
    # Format evidence (text block)
    evidence_text = "Retrieved Evidence:\n" + "="*50 + "\n"
    for i, ev in enumerate(result['evidence'], 1):
        evidence_text += f"\nEvidence {i}:\n"
        if 'question' in ev:
            evidence_text += f"Related Q: {ev['question']}\n"
        if 'evidence' in ev:
            evidence_text += f"Context: {ev['evidence']}\n"
        sim_val = ev.get("similarity_score", None)
        if sim_val is None:
            sim_str = "N/A"
        else:
            # similarity_score we set as negative L2 distance; show 3 decimals safely
            try:
                sim_str = f"{float(sim_val):.3f}"
            except Exception:
                sim_str = "N/A"
        # Also include quality scores if present
        rel = ev.get("relevance_score", None)
        uti = ev.get("utility_score", None)
        rel_str = "N/A" if rel is None else f"{float(rel):.3f}"
        uti_str = "N/A" if uti is None else f"{float(uti):.3f}"
        evidence_text += f"Similarity (FAISS-ish): {sim_str}\n"
        evidence_text += f"Relevance: {rel_str} | Utility: {uti_str}\n"

    # Build a small DF for evidence quality
    evidence_quality_df = None
    if result['evidence']:
        rows = []
        for i, ev in enumerate(result['evidence'], 1):
            # defensive casting/rounding
            try:
                sim_disp = round(float(ev.get("similarity_score", 0.0)), 3)
            except Exception:
                sim_disp = None
            rows.append({
                "Rank": i,
                "Similarity (FAISS)": sim_disp,
                "Relevance": ev.get("relevance_score", 0.0),
                "Utility": ev.get("utility_score", 0.0),
                "Snippet": (ev.get("question") or ev.get("evidence") or "")[:80] + "..."
            })
        evidence_quality_df = pd.DataFrame(rows)

    # Format results as DataFrame
    results_df = None
    if result['success'] and result['results']['data']:
        results_df = pd.DataFrame(result['results']['data'])
    
    # Get insights
    insights = result['insights']
    
    # Return also the evidence quality DF for display
    return status, sql, evidence_text, results_df, insights, evidence_quality_df

def use_sample_question(question):
    """Use a sample question"""
    return question

# Create Gradio interface
with gr.Blocks(title="SQL Agent with RAG", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown(
        """
        # 🤖 Custom SQL Agent with RAG
        ### Text-to-SQL Query System with Retrieval-Augmented Generation
        
        This application uses AI to convert natural language questions into SQL queries,
        execute them on BIRD datasets, and provide intelligent insights.
        """
    )
    
    # Database selection section
    with gr.Row():
        with gr.Column(scale=2):
            db_dropdown = gr.Dropdown(
                choices=get_available_databases(),
                label="Select Database",
                info="Choose a database to query"
            )
            load_btn = gr.Button("Load Database", variant="primary")
        
        with gr.Column(scale=3):
            status_output = gr.Textbox(
                label="Status",
                lines=3,
                interactive=False
            )
    
    # Schema and sample questions
    with gr.Row():
        with gr.Column():
            schema_output = gr.Textbox(
                label="Database Schema",
                lines=10,
                interactive=False
            )
        
        with gr.Column():
            samples_output = gr.Textbox(
                label="Sample Questions",
                lines=10,
                interactive=False
            )
    
    gr.Markdown("---")
    gr.Markdown("## 💬 Ask Your Question")
    
    # Query input section
    with gr.Row():
        with gr.Column():
            question_input = gr.Textbox(
                label="Enter your question",
                placeholder="e.g., What is the average score for schools in a specific county?",
                lines=3
            )
            
            with gr.Row():
                submit_btn = gr.Button("🚀 Generate SQL & Get Answer", variant="primary", scale=2)
                clear_btn = gr.Button("Clear", scale=1)
    
    # Results section
    gr.Markdown("---")
    gr.Markdown("## 📊 Results")
    
    with gr.Row():
        with gr.Column():
            query_status = gr.Textbox(
                label="Query Status",
                lines=3,
                interactive=False
            )
            
            sql_output = gr.Code(
                label="Generated SQL Query",
                language="sql",
                lines=5
            )
            
            evidence_output = gr.Textbox(
                label="Retrieved Evidence (RAG)",
                lines=12,
                interactive=False
            )
        
        with gr.Column():
            results_table = gr.Dataframe(
                label="Query Results",
                wrap=True
            )
            
            insights_output = gr.Textbox(
                label="AI-Generated Insights",
                lines=10,
                interactive=False
            )

    # NEW: Evidence Quality table (Relevance / Utility)
    with gr.Row():
        evidence_scores_table = gr.Dataframe(
            label="Evidence Quality Scores",
            wrap=True
        )
    
    # Event handlers
    load_btn.click(
        fn=load_database,
        inputs=[db_dropdown],
        outputs=[status_output, schema_output, samples_output]
    )
    
    submit_btn.click(
        fn=process_query,
        inputs=[question_input],
        outputs=[
            query_status,
            sql_output,
            evidence_output,
            results_table,
            insights_output,
            evidence_scores_table,   # <-- new output
        ]
    )
    
    clear_btn.click(
        fn=lambda: ("", "", "", None, "", None),
        outputs=[
            query_status,
            sql_output,
            evidence_output,
            results_table,
            insights_output,
            evidence_scores_table,   # <-- clear the new table too
        ]
    )
    
    # Footer
    gr.Markdown(
        """
        ---
        ### 🔍 How to Use:
        1. **Select a database** from the dropdown and click "Load Database"
        2. **Review the schema** to understand available tables and columns
        3. **Enter your question** in natural language or use a sample question
        4. **Click "Generate SQL & Get Answer"** to see the SQL query, results, insights, and evidence quality
        5. The system uses RAG to retrieve context and also scores evidence quality (Relevance, Utility)
        
        **Powered by:** LangChain • Ollama • FAISS • BIRD Dataset
        """
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )