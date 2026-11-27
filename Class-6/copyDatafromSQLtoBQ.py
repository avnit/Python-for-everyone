import pandas as pd
from google.cloud import bigquery

# Replace with your SQL Server connection string and BigQuery credentials
sql_server_conn_str = "your_sql_server_connection_string"
bq_project_id = "your_bigquery_project_id"
bq_dataset_id = "your_bigquery_dataset_id"
bq_table_id = "your_bigquery_table_id"

# Read data from SQL Server table
sql_query = "SELECT * FROM your_sql_server_table"
df = pd.read_sql(sql_query, sql_server_conn_str)

# Create BigQuery client and dataset
client = bigquery.Client(project=bq_project_id)
dataset_ref = client.dataset(bq_dataset_id)
dataset_ref.create(exists_ok=True)

# Create BigQuery table schema
schema = [
    bigquery.SchemaField("column_name1", "STRING", mode="NULLABLE"),
    # Add more schema fields as needed
]

# Create BigQuery table
table_ref = dataset_ref.table(bq_table_id)
table_ref.create(schema=schema, exists_ok=True)

# Load data to BigQuery table
job_config = bigquery.LoadJobConfig(
    schema=schema,
    write_disposition="WRITE_TRUNCATE",
)
job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
job.result()

print("Data loaded to BigQuery table successfully!")