import sqlite3
import json
from datetime import datetime
from pydantic import BaseModel

DB_NAME = "evaluations_history.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            model_name TEXT,
            question TEXT,
            response TEXT,
            overall_score INTEGER,
            accuracy INTEGER,
            clarity INTEGER,
            completeness INTEGER,
            reasoning INTEGER,
            hallucination_risk INTEGER,
            instruction_following INTEGER,
            classification TEXT,
            question_type TEXT,
            suspicious_parts TEXT
        )
    ''')
    conn.commit()
    conn.close()

def save_evaluation(model_name: str, question: str, response: str, metrics):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    suspicious = json.dumps(metrics.suspicious_parts) if hasattr(metrics, 'suspicious_parts') else "[]"
    
    cursor.execute('''
        INSERT INTO evaluations (
            timestamp, model_name, question, response, overall_score,
            accuracy, clarity, completeness, reasoning, hallucination_risk, instruction_following,
            classification, question_type, suspicious_parts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        timestamp, model_name, question, response, metrics.overall_score,
        metrics.accuracy, metrics.clarity, metrics.completeness, metrics.reasoning, metrics.hallucination_risk, metrics.instruction_following,
        metrics.classification, metrics.question_type, suspicious
    ))
    
    conn.commit()
    conn.close()

def get_all_evaluations():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM evaluations ORDER BY id DESC")
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for row in rows:
        result.append(dict(zip(columns, row)))
    return result
