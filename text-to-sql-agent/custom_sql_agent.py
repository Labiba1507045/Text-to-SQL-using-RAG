"""
Custom SQL Agent with RAG Capabilities
"""
import sqlite3
from typing import List, Dict, Any
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from langchain_community.llms import Ollama
import re
import os, hashlib

class DatabaseSchemaLoader:
    """Loads and analyzes database schema from BIRD SQLite databases"""
    
    def __init__(self, db_path: str):
        """
        Initialize with path to a BIRD SQLite database
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        self.schema = None
        self.tables = []
        
    def load_schema(self) -> Dict[str, Any]:
        """
        Load complete database schema including tables, columns, and relationships
        
        Returns:
            Dictionary containing schema information
        """
        # 1. connect to the database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 2. get list of all tables
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)
        self.tables = [row[0] for row in cursor.fetchall()]
        
        # 3. For each table, get column information (name, type, constraints)
        schema = {
            'database': self.db_path,
            'tables': {},
            'relationships': []
        }
        
        for table_name in self.tables:
            cursor.execute(f"PRAGMA table_info('{table_name}')")
            columns = cursor.fetchall()
            
            table_info = {
                'name': table_name,
                'columns': [],
                'primary_keys': [],
                'foreign_keys': []
            }
            
            for col in columns:
                col_id, col_name, col_type, not_null, default_val, is_pk = col
                column_info = {
                    'name': col_name,
                    'type': col_type,
                    'not_null': bool(not_null),
                    'default': default_val,
                    'primary_key': bool(is_pk)
                }
                table_info['columns'].append(column_info)
                
                if is_pk:
                    table_info['primary_keys'].append(col_name)
            
            # 4. Identify foreign key relationships
            cursor.execute(f"PRAGMA foreign_key_list('{table_name}')")
            foreign_keys = cursor.fetchall()
            
            for fk in foreign_keys:
                fk_id, seq, ref_table, from_col, to_col, on_update, on_delete, match = fk
                table_info['foreign_keys'].append({
                    'from': from_col,
                    'table': ref_table,
                    'to': to_col,
                    'on_update': on_update,
                    'on_delete': on_delete
                })
                
                schema['relationships'].append({
                    'from_table': table_name,
                    'from_column': from_col,
                    'to_table': ref_table,
                    'to_column': to_col
                })
            
            # 5. store in structured format
            schema['tables'][table_name] = table_info
        
        conn.close()
        self.schema = schema
        return schema
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific table
        
        Args:
            table_name: Name of the table
            
        Returns:
            Dictionary with table structure
        """
        if self.schema is None:
            self.load_schema()
        
        if table_name in self.schema['tables']:
            return self.schema['tables'][table_name]
        else:
            raise ValueError(f"Table '{table_name}' not found in database")
    
    def get_schema_string(self) -> str:
        """
        Generate a formatted string representation of the schema
        Useful for providing context to the LLM
        
        Returns:
            Human-readable schema description
        """
        if self.schema is None:
            self.load_schema()
        
        schema_lines = []
        schema_lines.append(f"Database Schema:")
        schema_lines.append("=" * 80)
        schema_lines.append("")
        
        for table_name, table_info in self.schema['tables'].items():
            schema_lines.append(f"Table: {table_name}")
            schema_lines.append("-" * 40)
            
            create_stmt = f"CREATE TABLE {table_name} (\n"
            column_defs = []
            
            for col in table_info['columns']:
                col_def = f"  {col['name']} {col['type']}"
                
                if col['primary_key']:
                    col_def += " PRIMARY KEY"
                if col['not_null'] and not col['primary_key']:
                    col_def += " NOT NULL"
                if col['default'] is not None:
                    col_def += f" DEFAULT {col['default']}"
                
                column_defs.append(col_def)
            
            for fk in table_info['foreign_keys']:
                fk_def = f"  FOREIGN KEY ({fk['from']}) REFERENCES {fk['table']}({fk['to']})"
                column_defs.append(fk_def)
            
            create_stmt += ",\n".join(column_defs)
            create_stmt += "\n);"
            
            schema_lines.append(create_stmt)
            schema_lines.append("")
        
        if self.schema['relationships']:
            schema_lines.append("Relationships:")
            schema_lines.append("-" * 40)
            for rel in self.schema['relationships']:
                rel_str = (f"{rel['from_table']}.{rel['from_column']} -> "
                          f"{rel['to_table']}.{rel['to_column']}")
                schema_lines.append(rel_str)
            schema_lines.append("")
        
        return "\n".join(schema_lines)


class EvidenceRetriever:
    """Retrieves relevant evidence and context for queries using RAG"""
    
    def __init__(self, db_id: str, evidence_store_path: str):
        """
        Initialize with database ID and path to evidence store
        
        Args:
            db_id: Database identifier (e.g., 'financial', 'california_schools')
            evidence_store_path: Path to the directory containing evidence files
        """
        self.db_id = db_id
        self.evidence_store_path = evidence_store_path
        self.embeddings_model = None
        self.evidence_data = []
        self.evidence_embeddings = None
        self.faiss_index = None
        
    def load_evidence(self) -> List[Dict[str, str]]:
        """
        Load evidence from JSON file for this database
        
        Returns:
            List of evidence dictionaries
        """
        # 1. Load the JSON file for this db_id
        evidence_file = f"{self.evidence_store_path}/{self.db_id}.json"
        # 2. Store in self.evidence_data
        with open(evidence_file, 'r') as f:
            self.evidence_data = json.load(f)
        # 3. Return the loaded evidence
        return self.evidence_data
    
    def build_vector_store(self):
        """
        Build FAISS vector index from evidence for similarity search
        """
        # 1. Initialize sentence transformer model
        self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
        # 2. Create embeddings for all evidence texts
        evidence_texts = []
        for evidence in self.evidence_data:
            text = f"{evidence.get('question', '')} {evidence.get('evidence', '')}"
            evidence_texts.append(text)
        
        self.evidence_embeddings = self.embeddings_model.encode(evidence_texts, convert_to_numpy=True)
        # 3. Build FAISS index
        dimension = self.evidence_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatL2(dimension)
        # 4. Store for later retrieval
        self.faiss_index.add(self.evidence_embeddings.astype('float32'))
    
    def retrieve_evidence(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant evidence for a query
        
        Args:
            query: Natural language question
            k: Number of evidence items to retrieve
            
        Returns:
            List of relevant evidence with similarity scores
        """
        # 1. Encode the query
        query_embedding = self.embeddings_model.encode([query], convert_to_numpy=True)
        # 2. Search FAISS index for similar evidence
        distances, indices = self.faiss_index.search(query_embedding.astype('float32'), k)
        # 3. Return top-k results with scores
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.evidence_data):
                evidence_item = self.evidence_data[idx].copy()
                evidence_item['similarity_score'] = float(distances[0][i])
                results.append(evidence_item)
        
        return results


class SQLGenerator:
    """Generate SQL queries from natural language using RAG"""
    
    def __init__(self, model_name: str, temperature: float = 0.1):
        """
        Initialize SQL generator with LLM
        
        Args:
            model_name: Name of Ollama model to use
            temperature: LLM temperature (lower = more deterministic)
        """
        self.model_name = model_name
        self.temperature = temperature
        self.llm = Ollama(model=model_name, temperature=temperature)
        
    def generate_sql(self,
                     question: str,
                     schema: str,
                     evidence: List[Dict[str, Any]]) -> str:
        """
        Generate SQL query using question, schema, and retrieved evidence
        
        Args:
            question: Natural language question
            schema: Database schema information
            evidence: Retrieved evidence from RAG system
            
        Returns:
            Generated SQL query string
        """
        # 1. Construct a detailed prompt with schema and evidence
        prompt = self._construct_prompt(question, schema, evidence)
        # 2. Call the LLM to generate SQL
        response = self.llm.invoke(prompt)
        # 3. Extract and clean the SQL from the response
        sql = response.strip()
        sql = re.sub(r'^```sql\s*', '', sql)
        sql = re.sub(r'^```\s*', '', sql)
        sql = re.sub(r'\s*```$', '', sql)
        sql = sql.strip()
        # 4. Validate basic SQL syntax
        if not sql.upper().startswith('SELECT'):
            lines = sql.split('\n')
            for line in lines:
                if line.strip().upper().startswith('SELECT'):
                    sql = line.strip()
                    break
        
        return sql
    
    def _construct_prompt(self, question: str, schema: str,
                         evidence: List[Dict[str, Any]]) -> str:
        """
        Helper method to construct the prompt for SQL generation
        """
        prompt = f"""You are an expert SQL query generator. Your task is to generate a SQL query based on the given database schema, question, and evidence.

DATABASE SCHEMA:
{schema}

EVIDENCE AND CONTEXT:
"""
        
        for i, ev in enumerate(evidence, 1):
            prompt += f"\nEvidence {i}:\n"
            if 'question' in ev:
                prompt += f"Related Question: {ev['question']}\n"
            if 'evidence' in ev:
                prompt += f"Context: {ev['evidence']}\n"
        
        prompt += f"""

QUESTION:
{question}

INSTRUCTIONS:
1. Generate a valid SQL query that answers the question
2. Use only tables and columns from the provided schema
3. Consider the evidence to understand domain-specific terminology and relationships
4. Return ONLY the SQL query without any explanation or markdown formatting
5. The query should be a single SELECT statement

SQL Query:"""
        
        return prompt


class QueryExecutor:
    """Execute SQL queries safely on BIRD databases"""
    
    def __init__(self, db_path: str, timeout: int = 30):
        """
        Initialize with database connection parameters
        
        Args:
            db_path: Path to the SQLite database
            timeout: Maximum query execution time in seconds
        """
        self.db_path = db_path
        self.timeout = timeout
        
    def execute_query(self, sql: str) -> Dict[str, Any]:
        """
        Execute SQL query with safety checks and timeout
        
        Args:
            sql: SQL query to execute
            
        Returns:
            Dictionary with execution results
        """
        # 1. Validate SQL (check for dangerous operations)
        is_valid, error_msg = self._validate_sql(sql)
        if not is_valid:
            return {
                'success': False,
                'data': None,
                'error': error_msg,
                'row_count': 0
            }
        # 2. Execute with timeout protection
        conn = sqlite3.connect(self.db_path, timeout=self.timeout)
        cursor = conn.cursor()
        
        cursor.execute(sql)
        results = cursor.fetchall()
        columns = [description[0] for description in cursor.description] if cursor.description else []
        
        conn.close()
        
        formatted_results = []
        for row in results:
            row_dict = {}
            for i, col_name in enumerate(columns):
                row_dict[col_name] = row[i]
            formatted_results.append(row_dict)
        # 3. Return results in structured format
        return {
            'success': True,
            'data': formatted_results,
            'error': None,
            'row_count': len(formatted_results),
            'columns': columns
        }
    
    def _validate_sql(self, sql: str) -> tuple:
        """
        Validate SQL query for safety
        
        Returns:
            (is_valid, error_message)
        """
        sql_upper = sql.upper().strip()
        
        dangerous_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'CREATE', 'TRUNCATE']
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return False, f"Dangerous operation detected: {keyword}"
        
        if sql.count(';') > 1:
            return False, "Multiple statements not allowed"
        
        if not sql_upper.startswith('SELECT'):
            return False, "Only SELECT queries are allowed"
        
        return True, ""


class InsightsGenerator:
    """Generate natural language insights from SQL results with evidence support"""
    
    def __init__(self, model_name: str, temperature: float = 0.7):
        """
        Initialize with LLM configuration
        
        Args:
            model_name: Name of Ollama model
            temperature: Higher temperature for more creative insights
        """
        self.model_name = model_name
        self.temperature = temperature
        self.llm = Ollama(model=model_name, temperature=temperature)
        
    def generate_insights(self,
                         question: str,
                         sql: str,
                         results: Dict[str, Any],
                         evidence: List[Dict[str, Any]]) -> str:
        """
        Generate natural language insights from query results
        
        Args:
            question: Original question
            sql: SQL query that was executed
            results: Query execution results
            evidence: Evidence used for SQL generation
            
        Returns:
            Natural language insight string
        """
        if not results['success']:
            return f"Unable to generate insights due to query error: {results['error']}"
        # 1. Format results in readable way
        formatted_results = self._format_results(results)
        
        prompt = f"""You are a data analyst providing insights based on database query results.

ORIGINAL QUESTION:
{question}

SQL QUERY EXECUTED:
{sql}

QUERY RESULTS:
{formatted_results}

CONTEXT AND EVIDENCE:
"""
        
        for i, ev in enumerate(evidence, 1):
            if 'evidence' in ev:
                prompt += f"\n{i}. {ev['evidence']}"
        
        prompt += f"""

TASK:
Provide a clear, comprehensive answer to the original question based on the query results. 
Include:
1. Direct answer to the question
2. Key findings from the data
3. Relevant context from the evidence
4. Any notable patterns or insights

Answer:"""
        
        insights = self.llm.invoke(prompt)
        return insights.strip()
    
    def _format_results(self, results: Dict[str, Any]) -> str:
        """
        Helper to format SQL results for LLM
        """
        if not results['success'] or not results['data']:
            return "No results returned"
        
        data = results['data']
        row_count = results['row_count']
        
        if row_count == 0:
            return "No rows returned"
        
        formatted = f"Total rows: {row_count}\n\n"
        
        if row_count <= 10:
            for i, row in enumerate(data, 1):
                formatted += f"Row {i}:\n"
                for key, value in row.items():
                    formatted += f"  {key}: {value}\n"
                formatted += "\n"
        else:
            formatted += "First 5 rows:\n"
            for i, row in enumerate(data[:5], 1):
                formatted += f"Row {i}: {row}\n"
            formatted += f"\n... and {row_count - 5} more rows"
        
        return formatted


class CustomSQLAgent:
    """Main agent orchestrating the Text-to-SQL-to-Insights pipeline with RAG"""
    
    def __init__(self, db_path: str, db_id: str,
                 evidence_path: str, model: str = "llama3"):
        """
        Initialize all components
        
        Args:
            db_path: Path to the BIRD SQLite database
            db_id: Database identifier in the BIRD dataset
            evidence_path: Path to the evidence store directory
            model: Name of the Ollama model to use
        """
        print("Initializing Custom SQL Agent with RAG...")
        
        self.schema_loader = DatabaseSchemaLoader(db_path)
        self.evidence_retriever = EvidenceRetriever(db_id, evidence_path)
        self.sql_generator = SQLGenerator(model)
        self.query_executor = QueryExecutor(db_path)
        self.insights_generator = InsightsGenerator(model)
        
        print("Loading database schema...")
        self.schema_loader.load_schema()
        
        print("Loading evidence...")
        self.evidence_retriever.load_evidence()
        
        print("Building vector store...")
        self.evidence_retriever.build_vector_store()

        # Evidence Quality Evaluator 
        print("Setting up EvidenceQualityEvaluator...")
        self.evaluator = EvidenceQualityEvaluator(
            db_id=db_id,
            metrics_dir="data/evidence_metrics",
            embedding_model=self.evidence_retriever.embeddings_model
            )

        print("Agent initialization complete!")
    
    def process_query(self, question: str) -> Dict[str, Any]:
        """
        Process a natural language question through the full pipeline

        Returns a dict with:
        - 'question': original question
        - 'evidence': retrieved evidence (includes quality scores)
        - 'sql': generated SQL
        - 'results': query results
        - 'insights': natural language insights
        - 'success': boolean indicating overall success
        """
        print(f"\nProcessing question: {question}")

        # Step 1: Retrieving relevant evidence...
        print("Step 1: Retrieving relevant evidence...")
        evidence = self.evidence_retriever.retrieve_evidence(question, k=3) or []

        # Step 2: Getting database schema...
        print("Step 2: Getting database schema...")
        schema_str = self.schema_loader.get_schema_string()
        schema_tokens = _extract_schema_tokens(schema_str)

        # --- Evidence Quality: Relevance (pre-SQL) --------------------------------
        # We score relevance BEFORE generating SQL to avoid leakage from the SQL.
        rel_scores = []
        for ev in evidence:
            rel = self.evaluator.evaluate_relevance(
                query=question,
                evidence=ev,
                schema_tokens=schema_tokens
            )
            rel_scores.append(rel)

        # Step 3: Generating SQL query...
        print("Step 3: Generating SQL query...")
        sql = self.sql_generator.generate_sql(question, schema_str, evidence)
        print(f"Generated SQL: {sql}")

        # Step 4: Executing query...
        print("Step 4: Executing query...")
        results = self.query_executor.execute_query(sql)
        sql_success = bool(results.get('success'))

        if sql_success:
            print(f"Query executed successfully. Rows returned: {results['row_count']}")
        else:
            print(f"Query execution failed: {results['error']}")

        # --- Evidence Quality: Utility (post-SQL) + Feedback loop -----------------
        util_scores = []
        for ev in evidence:
            util_scores.append(
                self.evaluator.evaluate_utility(
                    evidence=ev,
                    sql_success=sql_success,
                    sql_text=sql,
                    schema_tokens=schema_tokens
                )
            )

        # Persist rolling metrics per-evidence (used, success, averages)
        self.evaluator.record_feedback(
            query=question,
            evidence_list=evidence,
            relevance_scores=rel_scores,
            utility_scores=util_scores,
            sql_success=sql_success
        )

        # Attach quality scores so UI/insights can show them
        for i, ev in enumerate(evidence):
            ev["relevance_score"]  = round(rel_scores[i], 3)
            ev["utility_score"]    = round(util_scores[i], 3)

        # Step 5: Generating insights...
        print("Step 5: Generating insights...")
        insights = self.insights_generator.generate_insights(question, sql, results, evidence)

        # Final return object 
        return {
            'question': question,
            'evidence': evidence,
            'sql': sql,
            'results': results,
            'insights': insights,
            'success': sql_success
        }

# === Stretch Goal 1: Evidence Quality Evaluation helpers ======================

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Falls back to 0 if a vector is zero."""
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def _tokenize(txt: str) -> List[str]:
    """Simple tokenizer for keywords/identifiers; lowercase alnum and underscores."""
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", (txt or "").lower())

def _jaccard(a: set, b: set) -> float:
    """Jaccard overlap between two token sets (0..1)."""
    if not a and not b:
        return 0.0
    inter = len(a & b); union = len(a | b) or 1
    return inter / union

def _extract_schema_tokens(schema_str: str) -> set:
    """
    Extract potential identifiers from the pretty-printed CREATE TABLE dump.
    We use this to measure whether evidence and SQL touch relevant schema terms.
    """
    return set(_tokenize(schema_str))


class EvidenceQualityEvaluator:
    """
    Evaluate evidence quality and maintain a feedback loop on disk.

    Scores we compute:
      - Relevance (0..1): semantic similarity + keyword overlap + schema-token overlap
      - Utility (0..1): whether evidence *appears* to have helped, conditioned on success
                        and alignment of SQL identifiers with the evidence text
    Persistence:
      Per-evidence stats persisted at: data/evidence_metrics/{db_id}_metrics.json
      Evidence identity is a stable md5 hash of (question || evidence_text).
    """

    def __init__(self, db_id: str, metrics_dir: str = "data/evidence_metrics",
                 embedding_model: SentenceTransformer | None = None):
        self.db_id = db_id
        self.metrics_dir = metrics_dir
        os.makedirs(metrics_dir, exist_ok=True)
        self.path = os.path.join(metrics_dir, f"{db_id}_metrics.json")
        self.model = embedding_model  
        self.stats: Dict[str, Dict[str, Any]] = self._load()

    # ---- persistence ----------------------------------------------------------

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                return json.load(f)
        return {}

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.stats, f, indent=2)
        os.replace(tmp, self.path)

    def _eid(self, evidence: Dict) -> str:
        """Stable id for evidence: md5(question || evidence_text)."""
        raw = (evidence.get("question","") + "||" + evidence.get("evidence","")).encode("utf-8")
        return hashlib.md5(raw).hexdigest()

    # ---- scoring --------------------------------------------------------------

    def evaluate_relevance(self, query: str, evidence: Dict, schema_tokens: set,
                           query_emb: np.ndarray | None = None,
                           ev_emb: np.ndarray | None = None) -> float:
        """
        Compute Relevance score in [0,1].
        - semantic: cosine(MiniLM(query), MiniLM(evidence))
        - keyword: Jaccard(query_tokens, evidence_tokens)
        - schema:  Jaccard(schema_tokens, evidence_tokens)
        Weighted blend: 0.6*semantic + 0.25*keyword + 0.15*schema
        """
        q_tokens = set(_tokenize(query))
        e_text = f"{evidence.get('question','')} {evidence.get('evidence','')}"
        e_tokens = set(_tokenize(e_text))

        # semantic similarity (reuse model if available)
        if (query_emb is None or ev_emb is None) and self.model is not None:
            query_emb = self.model.encode([query], convert_to_numpy=True)[0]
            ev_emb   = self.model.encode([e_text], convert_to_numpy=True)[0]
        sem = _cosine(query_emb, ev_emb) if (query_emb is not None and ev_emb is not None) else 0.0
        sem = max(0.0, min(1.0, sem))  # clamp to [0,1]

        kw  = _jaccard(q_tokens, e_tokens)
        sch = _jaccard(schema_tokens, e_tokens)

        score = 0.6*sem + 0.25*kw + 0.15*sch
        return max(0.0, min(1.0, score))

    def evaluate_utility(self, evidence: Dict, sql_success: bool,
                         sql_text: str | None = None,
                         schema_tokens: set | None = None) -> float:
        """
        Compute Utility score in [0,1].
        - Base: 1.0 if the SQL execution succeeded; 0.0 otherwise.
        - Alignment: Jaccard overlap between SQL identifiers (intersect schema_tokens)
                     and evidence tokens (question+evidence text).
        Weighted: 0.8*base + 0.2*alignment
        """
        base = 1.0 if sql_success else 0.0

        align = 0.0
        if sql_text and schema_tokens:
            sql_tokens = set(_tokenize(sql_text))
            ev_tokens  = set(_tokenize(evidence.get("evidence",""))) | set(_tokenize(evidence.get("question","")))
            align = _jaccard(sql_tokens & schema_tokens, ev_tokens)

        util = 0.8*base + 0.2*align
        return max(0.0, min(1.0, util))

    # ---- feedback -------------------------------------------------------------

    def record_feedback(self, query: str, evidence_list: List[Dict],
                        relevance_scores: List[float],
                        utility_scores: List[float],
                        sql_success: bool):
        """
        Update running metrics for each evidence item:
          used += 1, success += sql_success, update running averages of relevance/utility.
        """
        for ev, rel, util in zip(evidence_list, relevance_scores, utility_scores):
            eid = self._eid(ev)
            s = self.stats.get(eid, {"used":0, "success":0, "avg_relevance":0.0, "avg_utility":0.0})
            s["used"] += 1
            s["success"] += int(sql_success)
            s["avg_relevance"] = (s["avg_relevance"]*(s["used"]-1) + rel) / s["used"]
            s["avg_utility"]   = (s["avg_utility"]  *(s["used"]-1) + util) / s["used"]
            self.stats[eid] = s
        self._save()
