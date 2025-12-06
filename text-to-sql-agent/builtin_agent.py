"""
Built-in SQL Agent using LangChain
This script demonstrates LangChain's pre-built SQL agent capabilities
"""

import time
import sqlite3
from pathlib import Path

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.llms import Ollama

# Initialize database connection
RAW_DB_PATH = Path("Chinook.db")
db = SQLDatabase.from_uri("sqlite:///Chinook.db")

# Initialize Ollama LLM
llm = Ollama(model="llama3", temperature=0)

# Create SQL agent
agent = create_sql_agent(
    llm=llm,
    db=db,
    agent_type="zero-shot-react-description",
    verbose=True,
    agent_executor_kwargs={"handle_parsing_errors": True},  
    top_k=50,
)

# Test agent with queries
def run_agent_query(agent, question):
    start = time.perf_counter()
    try:
        try:
            # Prefer .invoke to avoid legacy .run parser path
            resp = agent.invoke({"input": question})
        except Exception:
            # Retry with a stricter instruction to avoid tool text in final output
            strict = question + " Return ONLY the final answer text. Do not include tools, actions, or thoughts."
            resp = agent.invoke({"input": strict})
        answer = (resp.get("output")
                  or resp.get("final_answer")
                  or str(resp))
    finally:
        elapsed = time.perf_counter() - start
    return answer, elapsed



# --- Manual SQL verification helpers ----------------------------------------

def sql_rows(query: str, params: tuple | None = None):
    """Return rows from raw sqlite for verification."""
    with sqlite3.connect(RAW_DB_PATH.as_posix()) as conn:
        cur = conn.cursor()
        cur.execute(query, params or ())
        return cur.fetchall()


def verify_query_1():
    """
    Query 1:
      'List total sales per country and which country spent the most.'
    We can verify using invoices.Total (already tax/shipping-included totals in Chinook).
    """
    per_country_sql = """
        SELECT BillingCountry AS Country, ROUND(SUM(Total), 2) AS TotalSales
        FROM Invoice
        GROUP BY BillingCountry
        ORDER BY TotalSales DESC;
    """
    rows = sql_rows(per_country_sql)
    top_country = rows[0][0] if rows else None
    return rows, top_country


def verify_query_2():
    sql = """
        SELECT ar.Name AS Artist, COUNT(al.AlbumId) AS AlbumCount
        FROM Artist ar
        JOIN Album al ON al.ArtistId = ar.ArtistId
        GROUP BY ar.ArtistId, ar.Name
        ORDER BY AlbumCount DESC, Artist ASC
        LIMIT 1;
    """
    rows = sql_rows(sql)
    return rows[0] if rows else (None, None)

def verify_query_3():
    sql = """
        SELECT g.Name AS Genre, COUNT(t.TrackId) AS TrackCount
        FROM Genre g
        JOIN Track t ON t.GenreId = g.GenreId
        GROUP BY g.GenreId, g.Name
        ORDER BY TrackCount DESC, Genre ASC
        LIMIT 5;
    """
    return sql_rows(sql)

def print_verification(title: str, rows):
    print(f"\n[Manual SQL Verification] {title}")
    if not rows:
        print("No rows returned.")
        return
    # Pretty print simple tables
    widths = [max(len(str(x)) for x in col) for col in zip(*rows)]
    for r in rows:
        print(" | ".join(str(v).ljust(w) for v, w in zip(r, widths)))


if __name__ == "__main__":
    # Ensure DB exists
    if not RAW_DB_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {RAW_DB_PATH}. "
            "Create it first by executing the Chinook SQL script into 'Chinook.db'."
        )

    tests = [
        ("Query 1",
         "List total sales per country and which country spent the most."),
        ("Query 2",
         "Which artist has the most albums in the database?"),
        ("Query 3",
         "What are the top 5 most popular music genres by number of tracks?"),
    ]

    # Run agent queries
    for label, q in tests:
        print("\n" + "=" * 80)
        print(f"{label}: {q}")
        answer, seconds = run_agent_query(agent, q)
        print(f"\n[Agent Answer] ({seconds:.2f}s):\n{answer}")

        # Manual verification
        if label == "Query 1":
            rows, top_country = verify_query_1()
            print_verification("Total Sales per Country (country, total)", rows)
            print(f"\n[Manual SQL] Top spender country: {top_country}")
        elif label == "Query 2":
            artist, count = verify_query_2()
            print(f"\n[Manual SQL] Artist with most albums: {artist} (Albums={count})")
        elif label == "Query 3":
            rows = verify_query_3()
            print_verification("Top 5 Genres by Track Count (genre, count)", rows)

    print("\nAll queries executed. Capture your terminal as screenshots to submit.")