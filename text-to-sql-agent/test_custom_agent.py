"""
Test script for Custom SQL Agent
"""
from custom_sql_agent import CustomSQLAgent

def main():
    # Example: Using california_schools database
    db_path = "data/bird/train/train_databases/movie_platform/movie_platform.sqlite"
    db_id = "movie_platform"
    evidence_path = "data/evidence_store"
    
    # Initialize agent
    agent = CustomSQLAgent(
        db_path=db_path,
        db_id=db_id,
        evidence_path=evidence_path,
        model="llama3"
    )
    
    # Test questions
    questions = [
        "What are the top 5 movies by average rating?",
        "How many movies were released after 2015?",
        "Which movie has the most critic reviews?"
    ]
    
    # Process each question
    for question in questions:
        result = agent.process_query(question)
        
        print("\n" + "="*80)
        print("FINAL RESULTS")
        print("="*80)
        print(f"\nQuestion: {result['question']}")
        print(f"\nSQL: {result['sql']}")
        print(f"\nInsights:\n{result['insights']}")
        print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()