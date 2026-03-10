# Solo Leveling GPT-2 Chatbot

## What I did
Fine-tuned a GPT-2 model on a custom Solo Leveling Q&A dataset.

## Files
- solo_leveling.csv - Custom dataset with 44 Q&A pairs
- solo_leveling_gpt.py - modified code that reads from CSV
- solo_leveling_demo.mp4 - demo video

## Changes made to the original code
1. Imported the CSV library
2. Added a load_csv function that reads questions and answers from the csv file
3. Replaced hardcoded data with a call to load_csv

## How to run
pip install transformers accelerate
python3 solo_leveling_gpt.py

## Credits
- Base project code from Meisam Taheri's GitHub
- GPT-2 model created by OpenAI, accessed via Hugging Face through Meisam's base project code
- Dataset created by me, based on Solo Leveling