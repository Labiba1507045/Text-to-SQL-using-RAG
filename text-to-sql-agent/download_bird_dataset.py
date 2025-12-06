"""
Script to download and prepare BIRD dataset
"""
import os
from datasets import load_dataset
import zipfile
import urllib.request

print("Downloading BIRD dataset from Hugging Face...")
# Load the filtered BIRD dataset
dataset = load_dataset("birdsql/bird23-train-filtered")  

# save to an existing folder on disk (Arrow format)
target_dir = "/home/nishat_labiba/text-to-sql-agent/data/bird"
os.makedirs(target_dir, exist_ok=True)
dataset.save_to_disk(target_dir)

print(f"Dataset setup complete! Saved to: {target_dir}")

