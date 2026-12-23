import os
import pickle
import re
from collections import defaultdict
from contextlib import nullcontext

import tiktoken
import torch
from model import GPT, GPTConfig

SEED = 0
TOKENS_PER_PROMPTS = 1000
TEMPERATURE = 0.8
TOP_K = 200
VERBOSE = False
SAVE = True

FILES = {
    "ce": "out-owt-default-50k",
    "label_smoothing": "out-owt-label-smoothing-50k",
    "z_loss": "out-owt-zloss-50k",
    "focal": "out-owt-flocal-50k",
    "unlikelihood": "out-owt-unlikelihood-50k",
    "brier": "out-owt-brier-50k",
}

PROMPTS = [
    "The",
    "A",
    "From",
    "After",
    "Before",
    "Below",
    "Tomorrow",
    "Today",
    "Yesterday",
    "This",
    "That",
    "Actually",
    "I",
    "He",
    "She",
    "It",
    "Is",
    "You",
    "They",
    "We",
    "Go",
    "Send",
    "Spend",
    "Friend",
    "Away",
    "In",
    "On",
    "Remember",
    "World",
    "Globally",
    "Recently",
    "Most",
    "Few",
    "Surely",
]

device = "cuda" if torch.cuda.is_available() else "cpu"
ctx = nullcontext() if device == "cpu" else torch.amp.autocast(device_type="cuda", dtype=torch.float16)

torch.manual_seed(SEED)
if device == "cuda":
    torch.cuda.manual_seed(SEED)

def init(dir: str):
    checkpoint = torch.load(f"{dir}//ckpt.pt", map_location=device)
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(device)

    path = None
    check = checkpoint.get("config", {})
    if "dataset" in check:
        candidate = os.path.join("data", check["dataset"], "meta.pkl")
        if os.path.exists(candidate):
            path = candidate

    if path:
        with open(path, "rb") as f:
            meta = pickle.load(f)
        stoi, itos = meta["stoi"], meta["itos"]
        encode = lambda x: [stoi[y] for y in x]
        decode = lambda z: "".join([itos[i] for i in z])
    else:
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda x: enc.encode(x, allowed_special={"<|endoftext|>"})
        decode = lambda y: enc.decode(y)

    return model, encode, decode

def generate_responses():
    for loss, dir in FILES.items():
        model, encode, decode = init(dir)
        if VERBOSE: print(f"{loss}\n")

        open(f"{dir}//text.txt", 'w').close()

        prompts = len(PROMPTS)
        for i, prompt in enumerate(PROMPTS):
            print(f'prompt {i+1}/{prompts}')
            x = torch.tensor(encode(prompt), dtype=torch.long, device=device)[None, ...]
            with torch.no_grad(), ctx:
                y = model.generate(x, max_new_tokens=TOKENS_PER_PROMPTS, temperature=TEMPERATURE, top_k=TOP_K)
            output = decode(y[0].tolist())
            if VERBOSE:
                print("\n")
                print(output)
            if SAVE:
                with open(f"{dir}//text.txt", "a", encoding="cp1250", errors="ignore") as f:
                    f.write(output[len(prompt):])

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

def compare_word_frequency():
    results = {}

    for loss, dir in FILES.items():
        if VERBOSE: print(f"analysing {loss}\n")

        with open(f"{dir}//text.txt", "r", encoding="cp1250", errors="ignore") as f:
            content = f.read()

        words = re.findall(r"\b\w+(?:['’]\w+)*\b", content)[:24500]
        words = [w.lower() for w in words]

        total_words = len(words)
        unique_words = len(set(words))
        unique_ratio = unique_words / total_words if total_words > 0 else 0.0

        positions = defaultdict(list)
        for idx, word in enumerate(words):
            positions[word].append(idx)

        distances = []
        mean_dist = {}
        for word, idxs in positions.items():
            if len(idxs) > 1:
                word_dists = [idxs[i] - idxs[i - 1] for i in range(1, len(idxs))]
                distances.extend(word_dists)
                mean_dist[word] = sum(word_dists) / len(word_dists)

        avg_distance = (sum(distances) / len(distances) if distances else float("nan"))

        if VERBOSE:
            print(words)

        print(
            f"{loss}: ratio={unique_ratio:.6f} ({unique_words}/{total_words}), "
            f"avg_repeat_dist={avg_distance:.2f} "
            f"({len(distances)} repeat gaps)"
        )

        results[loss] = {
            "unique_words": unique_words,
            "total_words": total_words,
            "unique_ratio": unique_ratio,
            "repeat_gaps": len(distances),
            "avg_repeat_distance": avg_distance,
            "per_word_mean_dist": mean_dist,
        }

    return results

def main():
    #generate_responses()
    compare_word_frequency()

if __name__ == '__main__':
    main()