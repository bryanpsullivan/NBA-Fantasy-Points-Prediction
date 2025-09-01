import duckdb
import os
import argparse
import pandas as pd

# python main_test.py --dataset playergamelogs_gamelogs --target nba_fantasy_pts
# python main_test.py --dataset playergamelogs_gamelogs --sql "SELECT standard_player_name, AVG(pts) FROM dataset GROUP BY standard_player_name ORDER BY AVG(pts) DESC LIMIT 5"
# python main_test.py --dataset boxscoreadvancedv2_playerstats --target nba_fantasy_pts --filter_column natl_tv_broadcaster_abbreviation --filter_value 0


def inspect_parquet(file_path, target=None, sql_query=None, filter_column=None, filter_value=None):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    # Connect to DuckDB and load the parquet
    con = duckdb.connect()
    con.execute("INSTALL parquet; LOAD parquet;")
    con.execute(f"CREATE VIEW dataset AS SELECT * FROM parquet_scan('{file_path}')")

    # Show basic info
    row_count = con.execute("SELECT COUNT(*) FROM dataset").fetchone()[0]
    print(f"📦 File: {file_path}")
    print(f" - Rows: {row_count:,}")
    print(f" - Columns: {len(con.execute('PRAGMA table_info(dataset)').fetchall())}")

    # Show sample
    print("\n🔍 Sample rows:")
    print(con.execute("SELECT * FROM dataset LIMIT 5").fetchdf())

    # Validate target
    if target:
        print(f"\n🎯 Checking target column '{target}':")
        result = con.execute(f"""
            SELECT COUNT(*) AS non_nulls, COUNT(*) - COUNT({target}) AS nulls,
                   MIN({target}) AS min_val, MAX({target}) AS max_val
            FROM dataset
        """).fetchdf()
        print(result)

    # Filter specific rows for debugging
    if filter_column and filter_value is not None:
        print(f"\n🔎 Filtering rows where {filter_column} = '{filter_value}':")
        result = con.execute(f"""
            SELECT * FROM dataset
            WHERE {filter_column} = '{filter_value}'
            LIMIT 10
        """).fetchdf()
        print(result)

    # After loading dataset and basic info...
    if args.filter_column:
        print(f"\n📊 Unique values in column '{args.filter_column}':")
        uniques = con.execute(f"""
            SELECT {args.filter_column} AS value, COUNT(*) AS count
            FROM dataset
            GROUP BY value
            ORDER BY count DESC
            LIMIT 20
        """).fetchdf()
        print(uniques)

        print(f"\n🔍 Sample rows from '{args.filter_column}':")
        sample_rows = con.execute(f"""
            SELECT {args.filter_column}
            FROM dataset
            WHERE {args.filter_column} IS NOT NULL
            LIMIT 10
        """).fetchdf()
        print(sample_rows)

    # Run user SQL
    if sql_query:
        print(f"\n🧠 Running custom SQL:\n{sql_query}")
        result = con.execute(sql_query).fetchdf()
        print(result)

    con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a Parquet file using DuckDB + SQL")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (filename without .parquet)")
    parser.add_argument("--dir", type=str, default="saved_datasets_parquet", help="Directory where parquet files are stored")
    parser.add_argument("--target", type=str, help="Target column to validate")
    parser.add_argument("--sql", type=str, help="Optional SQL query to run")
    parser.add_argument("--filter_column", type=str, help="Column name to filter")
    parser.add_argument("--filter_value", type=str, help="Value to match for filtering")

    args = parser.parse_args()
    path = os.path.join(args.dir, f"{args.dataset}.parquet")

    inspect_parquet(
        path,
        target=args.target,
        sql_query=args.sql,
        filter_column=args.filter_column,
        filter_value=args.filter_value
    )

