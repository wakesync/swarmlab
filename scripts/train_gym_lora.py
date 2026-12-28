"""Single Linux GPU, local Qwen weights, transformers + PEFT + torch. No provisioning.
Supply --base-predictions in eval_gym_student format (A only). Dry plans use
builder student_tokenizer counts; live runs retokenize and refuse any mismatch.
Live runs require the model's own tokenizer in the local cache. With --student-tokenizer,
they compare token IDs and labels for every training row. Dry plans cannot compare them.
Budget caps process wall time at supplied all-in hourly rate, not instance lifetime.
Steps per run are the rows per arm in the manifest times the epochs.
Max steps is aggregate across all nine runs; partial experiments are refused.
"""

import argparse
import math
import re
import signal
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr import gym_chat
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr.distill import read_rows

EPOCHS = 3
LORA = dict(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
LR = 2e-4
TrainingData = dict[str, list[tuple[list[int], list[int]]]]


def plan(gym: g.Gym, steps: int) -> g.Row:
    for a in "BCD":
        for row in gym.arms[a]:
            _, final = gym_chat.turns(row)
            if a == "D" and not final["reasoning_content"].strip():
                raise ValueError("missing D reasoning")
            if row.get("token_count_method", "student_tokenizer") != "student_tokenizer":
                raise ValueError("invalid count method")
    # Each step trains on one row. preflight has bound both counts to the manifest.
    tokens = {a: sum(row["token_count"] for row in gym.arms[a]) for a in "BCD"}
    runs: list[g.Row] = [
        dict(arm=a, seed=s, steps=len(gym.arms[a]) * EPOCHS, tokens=tokens[a] * EPOCHS)
        for a in "BCD"
        for s in g.SEEDS
    ]
    if sum(r["steps"] for r in runs) > steps:
        raise ValueError("max-steps below full protocol")
    return dict(
        manifest_sha256=gym.sha,
        student=g.STUDENT,
        lora=LORA,
        epochs=EPOCHS,
        optimizer="AdamW",
        lr=LR,
        batch_size=1,
        dtype="bfloat16",
        runs=runs,
    )


def encode(tok: Any, row: g.Row) -> tuple[list[int], list[int]]:
    try:
        chat = gym_chat.encode_chat(tok, row)
    except gym_chat.ChatError:
        raise
    except ImportError:
        raise ValueError("chat template package missing or too old (usually jinja2)") from None
    except Exception as exc:
        raise ValueError(f"cannot render chat template ({type(exc).__name__})") from None
    if type(row.get("token_count")) is not int:
        raise ValueError("expected an integer token count")
    if chat.token_count != row["token_count"]:
        raise ValueError(
            f"token count mismatch: row has {row['token_count']}, template gives {chat.token_count}"
        )
    return chat.ids, [-100] * chat.prefix_length + chat.ids[chat.prefix_length :]


def _training_data(gym: g.Gym, given: Any = None) -> TrainingData:
    try:
        own = import_module("transformers").AutoTokenizer.from_pretrained(
            g.STUDENT, local_files_only=True, trust_remote_code=False
        )
    except ImportError:
        raise ValueError("student model's own tokenizer: package missing or too old") from None

    def checked(tok: Any, row: g.Row, source: str) -> tuple[list[int], list[int]]:
        try:
            return encode(tok, row)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from None

    data: TrainingData = {a: [] for a in "BCD"}
    for arm in data:
        for row in gym.arms[arm]:
            candidate = checked(given, row, "given directory") if given is not None else None
            expected = checked(own, row, "student model's own tokenizer")
            if candidate is not None and candidate != expected:
                raise ValueError("--student-tokenizer encodes rows unlike the student model")
            data[arm].append(candidate if candidate is not None else expected)
    return data


def train(gym: g.Gym, config: g.Row, out: Path, data: TrainingData | None = None) -> None:
    torch = import_module("torch")
    hf = import_module("transformers")
    peft = import_module("peft")
    if data is None:
        data = _training_data(gym)
    for run in config["runs"]:
        seed = run["seed"]
        arm = run["arm"]
        hf.set_seed(seed)
        base = hf.AutoModelForCausalLM.from_pretrained(
            g.STUDENT, local_files_only=True, dtype=torch.bfloat16
        )
        model = peft.get_peft_model(base, peft.LoraConfig(**LORA)).to("cuda").train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            for index in torch.randperm(len(data[arm]), generator=generator).tolist():
                ids, labels = data[arm][int(index)]
                optimizer.zero_grad(set_to_none=True)
                model(
                    input_ids=torch.tensor([ids], device="cuda"),
                    labels=torch.tensor([labels], device="cuda"),
                    use_cache=False,
                ).loss.backward()
                optimizer.step()
        model.save_pretrained(out / f"{arm}-{seed}")
        del model, base, optimizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--base-predictions", type=Path, required=True)
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--max-budget-usd", type=float, required=True)
    p.add_argument("--usd-per-hour", type=float, required=True)
    p.add_argument(
        "--student-tokenizer",
        type=Path,
        metavar="DIR",
        help="Local tokenizer directory. Omitting it loads by model name and does not bind the tokenizer.",
    )
    p.add_argument(
        "--student-tokenizer-sha256",
        metavar="HEX",
        help="Require config.student_tokenizer_sha256 from the sweep manifest. Without this pin, the directory digest is recorded but not compared to the sweep.",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--dry-run-plan", action="store_true")
    args = p.parse_args()
    expected = args.student_tokenizer_sha256
    if expected is not None:
        if args.student_tokenizer is None:
            p.error("--student-tokenizer-sha256 requires --student-tokenizer")
        if not re.fullmatch("[0-9a-f]{64}", expected):
            p.error("--student-tokenizer-sha256 must be 64 lowercase hex characters")
    try:
        if not all(math.isfinite(x) and x > 0 for x in (args.max_budget_usd, args.usd_per_hour)):
            raise ValueError("invalid budget or rate")
        seconds = math.floor(3600 * args.max_budget_usd / args.usd_per_hour)
        if seconds < 1:
            raise ValueError("budget too small")
        if not args.dry_run_plan:
            if not args.out:
                p.error("--out required for live runs")
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, seconds)
        gym = g.preflight(args.manifest)
        rows = read_rows(args.base_predictions)
        g.grades(gym, rows, base_only=True)
        config = plan(gym, args.max_steps)
        config.update(
            max_seconds=seconds,
            max_budget_usd=args.max_budget_usd,
            usd_per_hour=args.usd_per_hour,
            base_sha256=g.digest(g.canonical(rows)),
        )
        data = None
        if args.student_tokenizer is not None:
            if args.dry_run_plan:
                sha = gym_chat.tokenizer_digest(args.student_tokenizer, expected)
            else:
                tok, sha = gym_chat.load_tokenizer(args.student_tokenizer, expected)
                data = _training_data(gym, tok)
            config["student_tokenizer_sha256"] = sha
        text = g.canonical(config)
        print(text, flush=True)
        if not args.dry_run_plan:
            args.out.mkdir(parents=True)
            (args.out / "plan.json").write_text(text + "\n")
            train(gym, config, args.out, data)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
