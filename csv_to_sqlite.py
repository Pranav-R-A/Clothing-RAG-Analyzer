import sqlite3
import pandas as pd

def csv_to_sqlite(csv_file, db_file, table_name):
    try:
        # Attempt to read the CSV file with UTF-8 encoding
        df = pd.read_csv(csv_file, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            # If UTF-8 fails, attempt to read with ISO-8859-1 encoding
            df = pd.read_csv(csv_file, encoding='ISO-8859-1')
        except Exception as e:
            print(f"Failed to read the CSV file: {e}")
            return

    # Connect to SQLite database (or create it if it doesn't exist)
    conn = sqlite3.connect(db_file)

    # Write the DataFrame to an SQLite table
    df.to_sql(table_name, conn, if_exists='replace', index=False)

    # Close the connection
    conn.close()

    print(f"CSV data from '{csv_file}' successfully written to table '{table_name}' in database '{db_file}'.")

# Example usage
csv_to_sqlite('outfits.csv', 'outfits.db', 'vibrent_clothes')
