import sqlite3

# Read SQL file
with open('Chinook_Sqlite.sql', 'r') as f:
    sql_script = f.read()

# Create database and execute script
conn = sqlite3.connect("Chinook.db")
conn.executescript(sql_script)
conn.close()
print("Database created successfully!")