import pandas as pd
import requests
import snscrape.modules.twitter as sntwitter
import datetime
import os
import logging

from airflow import DAG
from airflow.operators.python import PythonOperator

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Airflow DAG Configuration ---
default_args = {
    'owner': 'airflow',
    'start_date': datetime.datetime(2025, 1, 1),
    'retries': 1,
}

# Define the DAG
with DAG(
    'supply_chain_ingestion_pipeline',
    default_args=default_args,
    schedule_interval='@hourly',  # Runs every hour
    catchup=False,
    tags=['ingestion', 'data-science']
) as dag:

    # --- Task 1: Fetch and store sales data ---
    def fetch_sales_data(**kwargs):
        """
        Simulates fetching sales data from a database or API.
        In a real project, this would connect to a live database.
        """
        logging.info("Starting to fetch sales data...")
        
        # Mock data for demonstration
        data = {
            'product_id': [101, 102, 103, 101, 102],
            'sales_volume': [100, 150, 75, 120, 160],
            'timestamp': [
                datetime.datetime.now() - datetime.timedelta(hours=1),
                datetime.datetime.now() - datetime.timedelta(hours=2),
                datetime.datetime.now() - datetime.timedelta(hours=3),
                datetime.datetime.now() - datetime.timedelta(hours=4),
                datetime.datetime.now() - datetime.timedelta(hours=5)
            ]
        }
        df = pd.DataFrame(data)

        # Ensure the data directory exists
        data_dir = '/opt/airflow/data/raw'
        os.makedirs(data_dir, exist_ok=True)
        
        # Save the data to a shared volume
        file_path = os.path.join(data_dir, f'sales_{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv')
        df.to_csv(file_path, index=False)
        
        logging.info(f"Successfully fetched and saved sales data to {file_path}")
        return file_path

    # --- Task 2: Scrape social media mentions for sentiment analysis ---
    def scrape_social_media(**kwargs):
        """
        Scrapes recent social media data using snscrape.
        This provides real-time, unstructured text data.
        """
        logging.info("Starting to scrape social media data...")

        # Example query for our fictional company 'ShopSphere' and some products
        query = "ShopSphere (headphones OR laptop OR tablet)"
        tweets_list = []
        
        # Scrape up to 50 recent tweets
        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
            if i > 50:
                break
            tweets_list.append([tweet.date, tweet.content])

        if not tweets_list:
            logging.warning("No tweets found for the given query.")
            return

        df = pd.DataFrame(tweets_list, columns=['date', 'text'])

        # Ensure the data directory exists
        data_dir = '/opt/airflow/data/raw'
        os.makedirs(data_dir, exist_ok=True)
        
        # Save the scraped data
        file_path = os.path.join(data_dir, f'mentions_{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv')
        df.to_csv(file_path, index=False)
        
        logging.info(f"Successfully scraped and saved social media data to {file_path}")
        return file_path

    # --- Define the tasks and their dependencies ---
    fetch_sales_task = PythonOperator(
        task_id='fetch_sales_data',
        python_callable=fetch_sales_data
    )

    scrape_social_task = PythonOperator(
        task_id='scrape_social_media',
        python_callable=scrape_social_media
    )

    # These tasks run in parallel since there are no dependencies between them
    [fetch_sales_task, scrape_social_task]