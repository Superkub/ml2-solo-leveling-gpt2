"""
Base Project: Fine-Tune a Real GPT-2 on Solo Leveling Q&A
==========================================================

This script downloads a pretrained GPT-2 model from Hugging Face,
fine-tunes it on a custom Solo Leveling Q&A dataset loaded from CSV,
and drops you into an interactive chat in the terminal.

Requirements:
    pip install transformers accelerate

Usage:
    python solo_leveling_gpt.py
"""

import csv
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
except ImportError:
    print("\n  transformers is not installed. Run:")
    print("    pip install transformers accelerate\n")
    raise SystemExit(1)


# ======================================================================
# CONFIG
# ======================================================================

MODEL_NAME  = "gpt2"
MAX_LEN     = 256
EPOCHS      = 3
BATCH_SIZE  = 2
LR          = 5e-5
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
CSV_FILE    = "solo_leveling.csv"


# ======================================================================
# LOAD DATA FROM CSV
# ======================================================================

def load_csv(filepath):
    pairs = []
    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            question = row['question'].strip()
            answer   = row['answer'].strip()
            if question and answer:
                pairs.append((question, answer))
    print(f"   Loaded {len(pairs)} Q&A pairs from '{filepath}'")
    return pairs


# ======================================================================
# DATASET WITH LOSS MASKING
# ======================================================================

class FineTuneDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len=MAX_LEN):
        self.items = []
        for question, answer in pairs:
            prompt_text = f"User: {question}\nAssistant:"
            full_text   = f"{prompt_text} {answer}{tokenizer.eos_token}"

            prompt_ids = tokenizer.encode(prompt_text)
            full_ids   = tokenizer.encode(full_text)

            full_ids   = full_ids[:max_len]
            prompt_len = min(len(prompt_ids), len(full_ids))

            labels = [-100] * prompt_len + full_ids[prompt_len:]
            labels = labels[:max_len]

            pad_len        = max_len - len(full_ids)
            input_ids      = full_ids + [tokenizer.eos_token_id] * pad_len
            labels         = labels   + [-100] * pad_len
            attention_mask = [1] * len(full_ids) + [0] * pad_len

            self.items.append({
                'input_ids':      torch.tensor(input_ids),
                'attention_mask': torch.tensor(attention_mask),
                'labels':         torch.tensor(labels),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ======================================================================
# TRAINING
# ======================================================================

def train(model, dataset, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    print(f"\n  Training for {epochs} epochs on {DEVICE} ...\n")

    for epoch in range(1, epochs + 1):
        total_loss = 0
        for step, batch in enumerate(loader):
            input_ids      = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels         = batch['labels'].to(DEVICE)

            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"    Epoch {epoch}/{epochs}  loss={avg:.4f}")

    print(f"\n  Done! Final loss: {avg:.4f}")


# ======================================================================
# GENERATION
# ======================================================================

@torch.no_grad()
def generate_response(model, tokenizer, question, max_new_tokens=150,
                      temperature=0.7):
    model.eval()

    prompt    = f"User: {question}\nAssistant:"
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(DEVICE)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    new_tokens = output_ids[0, input_ids.shape[1]:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True)

    for stop in ["User:", "\nUser", "\n\nUser"]:
        if stop in response:
            response = response[:response.index(stop)]

    return response.strip()


# ======================================================================
# MAIN
# ======================================================================

if __name__ == '__main__':

    print("=" * 60)
    print("  Fine-Tune GPT-2 on Solo Leveling Q&A")
    print("=" * 60)

    print(f"\n1. Loading dataset from '{CSV_FILE}' ...")
    QA_DATA = load_csv(CSV_FILE)

    print(f"\n2. Loading pretrained {MODEL_NAME} from Hugging Face ...")
    print(f"   (first run downloads ~500MB, then it's cached)\n")

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Model: {MODEL_NAME}")
    print(f"   Parameters: {n_params:,}")
    print(f"   Device: {DEVICE}")

    print("\n3. Testing BEFORE fine-tuning:\n")
    for q in ["Who is Sung Jin-Woo?", "What is the Shadow Monarch?"]:
        r = generate_response(model, tokenizer, q)
        print(f"   You:  {q}")
        print(f"   Bot:  {r[:200]}")
        print()

    print("   (Notice: the base model doesn't know Solo Leveling)\n")
    input("   [Press Enter to start fine-tuning...]\n")

    print("4. Preparing fine-tuning dataset ...")
    dataset = FineTuneDataset(QA_DATA, tokenizer, max_len=MAX_LEN)
    print(f"   {len(dataset)} training pairs  |  max_len={MAX_LEN}")

    sample = dataset[0]
    masked = (sample['labels'] == -100).sum().item()
    total  = sample['labels'].shape[0]
    print(f"   Loss masking: {masked}/{total} tokens masked in sample")

    print("\n5. Fine-tuning ...")
    train(model, dataset, epochs=EPOCHS)

    print("\n6. Testing AFTER fine-tuning:\n")
    test_questions = [
        "Who is Sung Jin-Woo?",
        "What is the Shadow Monarch?",
        "Who is Beru?",
        "What is Shadow Extraction?",
        "What happened in the Jeju Island raid?",
    ]
    for q in test_questions:
        r = generate_response(model, tokenizer, q, temperature=0.5)
        print(f"   You:  {q}")
        print(f"   Bot:  {r}")
        print()

    print("   (The model now knows Solo Leveling lore!)\n")
    input("   [Press Enter to start chatting...]\n")

    print("=" * 60)
    print("  SOLO LEVELING CHATBOT  (type 'quit' to exit)")
    print("=" * 60)
    print()
    print("  Tips:")
    print("  - Ask about Solo Leveling characters, abilities, and lore")
    print("  - Type 'temp 0.3' to change temperature (0.1 - 1.5)")
    print()

    temp = 0.7
    while True:
        try:
            user_input = input("  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Bye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print("  Bye!")
            break

        if user_input.lower().startswith('temp '):
            try:
                temp = float(user_input.split()[1])
                temp = max(0.1, min(1.5, temp))
                print(f"  Temperature set to {temp}\n")
            except (ValueError, IndexError):
                print("  Usage: temp 0.7\n")
            continue

        response = generate_response(model, tokenizer, user_input,
                                     temperature=temp)
        print(f"  Bot: {response}\n")