import sqlite3

# Connect or create portfolio.db
conn = sqlite3.connect('portfolio.db')
c = conn.cursor()

# Drop existing table - only if you want to reset the database (optional)
# c.execute("DROP TABLE IF EXISTS portfolio")

# Create portfolio table (if not exists)
c.execute('''
CREATE TABLE IF NOT EXISTS portfolio (
    symbol TEXT PRIMARY KEY,
    shares INTEGER,
    avg_price REAL
)
''')

conn.commit()
print("Portfolio table created or already exists")

conn.close()
