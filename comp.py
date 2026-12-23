import math

import numpy as np
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig


@torch.no_grad()
def eval_val_bin(
    model,
    val_bin_path: str,
    block_size: int,
    batch_size: int = 8,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    vocab_size: int | None = None,
    freq_bins: np.ndarray | None = None,
):
    model.eval()
    data = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    n_tokens = len(data)
    stride = block_size

    total_nll = 0.0
    total_brier = 0.0
    total_count = 0

    if freq_bins is not None:
        k_bins = int(freq_bins.max()) + 1
        bin_nll_sum = np.zeros(k_bins, dtype=np.float64)
        bin_counts = np.zeros(k_bins, dtype=np.int64)

    captured = {}

    def _capture_ln_f_output(_module, _inputs, output):
        captured["hidden"] = output

    hook = model.transformer.ln_f.register_forward_hook(_capture_ln_f_output)

    batch_x, batch_y = [], []

    def flush():
        nonlocal total_nll, total_brier, total_count
        x = torch.from_numpy(np.stack(batch_x)).to(device=device, dtype=torch.long)
        y = torch.from_numpy(np.stack(batch_y)).to(device=device, dtype=torch.long)
        batch_x.clear()
        batch_y.clear()

        captured.clear()
        with torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            _ = model(x, targets=None)
            logits = model.lm_head(captured["hidden"])  # (B, T, V)

        logits_2d = logits.reshape(-1, logits.size(-1)).float()
        targets_1d = y.reshape(-1)

        valid = targets_1d >= 0
        logits_v = logits_2d[valid]
        targets_v = targets_1d[valid]
        n = targets_v.numel()
        if n == 0:
            return

        log_probs = F.log_softmax(logits_v, dim=-1)
        nll_per_tok = F.nll_loss(log_probs, targets_v, reduction="none")
        probs = log_probs.exp()

        p_target = probs.gather(-1, targets_v.unsqueeze(-1)).squeeze(-1)
        brier_per_tok = (probs * probs).sum(dim=-1) - 2.0 * p_target + 1.0

        total_nll += float(nll_per_tok.sum().item())
        total_brier += float(brier_per_tok.sum().item())
        total_count += n

        if freq_bins is not None:
            t_cpu = targets_v.cpu().numpy()
            n_cpu = nll_per_tok.cpu().numpy()
            b_ids = freq_bins[t_cpu]
            np.add.at(bin_nll_sum, b_ids, n_cpu)
            np.add.at(bin_counts, b_ids, 1)

    try:
        for i in range(0, n_tokens - block_size - 1, stride):
            chunk = np.array(data[i : i + block_size + 1], dtype=np.int64)
            batch_x.append(chunk[:-1])
            batch_y.append(chunk[1:])
            if len(batch_x) == batch_size:
                flush()
        if batch_x:
            flush()
    finally:
        hook.remove()

    mean_nll = total_nll / max(total_count, 1)
    out = {
        "tokens": total_count,
        "val_nll": mean_nll,
        "val_ppl": math.exp(min(mean_nll, 50.0)),
        "val_brier": total_brier / max(total_count, 1),
    }
    if freq_bins is not None:
        out["bucket_nll"] = {
            int(b): (float(bin_nll_sum[b] / bin_counts[b]) if bin_counts[b] > 0 else float("nan"))
            for b in range(len(bin_counts))
        }
    return out

FILES = {
    "ce": "out-owt-default-50k",
    "label_smoothing": "out-owt-label-smoothing-50k",
    "z_loss": "out-owt-zloss-50k",
    "focal": "out-owt-flocal-50k",
    "unlikelihood": "out-owt-unlikelihood-50k",
    "brier": "out-owt-brier-50k",
}

def load_gpt(ckpt_path: str, device: str = "cuda") -> GPT:
    ckpt = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**ckpt["model_args"])
    model = GPT(gptconf)
    state_dict = ckpt["model"]

    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model

dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

for name, path in FILES.items():
    model = load_gpt(f"{path}//ckpt.pt", device="cuda")
    metrics = eval_val_bin(
        model=model,
        val_bin_path="data/openwebtext/val.bin",
        block_size=model.config.block_size,
        batch_size=8,
        device="cuda",
        dtype=dtype,
    )
    print(name, metrics)

    del model
    torch.cuda.empty_cache()