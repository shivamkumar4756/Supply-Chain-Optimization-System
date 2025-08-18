import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from sklearn.model_selection import train_test_split
import logging
import os

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Assuming you have a labeled dataset. For this project, you can simulate it by
# adding a 'sentiment' column to your scraped data with simple rules or labels.
# E.g., any tweet with "love" or "great" is positive, "hate" or "bad" is negative.
# In a real project, you would manually label a small dataset.
def create_mock_sentiment_labels(df):
    df['sentiment'] = 'neutral'
    df.loc[df['text'].str.contains('great|love|best|amazing', case=False), 'sentiment'] = 'positive'
    df.loc[df['text'].str.contains('hate|bad|terrible|worst', case=False), 'sentiment'] = 'negative'
    return df

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = int(self.labels[item])
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
            truncation=True
        )
        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_sentiment_model(data_path):
    logging.info("Starting BERT sentiment model training...")
    try:
        # Load data and add mock labels
        df = pd.read_csv(data_path)
        df = create_mock_sentiment_labels(df)
        
        # Map sentiment labels to integers
        label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
        df['label'] = df['sentiment'].map(label_mapping)
        
        # Split data for training and validation
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
        
        # Model setup
        PRE_TRAINED_MODEL_NAME = 'bert-base-uncased'
        tokenizer = BertTokenizer.from_pretrained(PRE_TRAINED_MODEL_NAME)
        model = BertForSequenceClassification.from_pretrained(PRE_TRAINED_MODEL_NAME, num_labels=len(label_mapping))
        
        # Create DataLoaders
        train_dataset = SentimentDataset(train_df['text'].values, train_df['label'].values, tokenizer, max_len=128)
        val_dataset = SentimentDataset(val_df['text'].values, val_df['label'].values, tokenizer, max_len=128)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        
        # Training loop
        optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=False)
        for epoch in range(3): # Train for a few epochs
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                labels = batch['labels']
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                logging.info(f"Epoch {epoch+1}, Batch Loss: {loss.item()}")

        # Save the fine-tuned model
        model_path = os.path.join('../models', 'bert_sentiment_model')
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)
        logging.info(f"BERT model trained and saved to {model_path}")
        
    except FileNotFoundError:
        logging.error(f"File not found: {data_path}. Cannot train NLP model.")
    except Exception as e:
        logging.error(f"An error occurred during NLP model training: {e}")

if __name__ == "__main__":
    data_dir = os.path.join(os.getcwd(), '..', 'data', 'raw')
    mentions_file = [f for f in os.listdir(data_dir) if f.startswith('mentions_')][0]
    mentions_data_path = os.path.join(data_dir, mentions_file)
    
    if os.path.exists(mentions_data_path):
        train_sentiment_model(mentions_data_path)
    else:
        logging.error("No mentions data found. Ensure your data ingestion pipeline has run successfully.")