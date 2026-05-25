import sqlite3

conn = sqlite3.connect('portfolio.db')
c = conn.cursor()

# Drop the old portfolio table to refresh schema
c.execute("DROP TABLE IF EXISTS portfolio")

# Create the table with new schema (symbol, shares, avg_price)
c.execute('''
CREATE TABLE IF NOT EXISTS portfolio (
    symbol TEXT PRIMARY KEY,
    shares INTEGER,
    avg_price REAL
)
''')

conn.commit()
conn.close()
print("Database reset completed")
