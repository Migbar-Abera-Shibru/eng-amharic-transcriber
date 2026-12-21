"""LoRA fine-tune of Whisper-small on Amharic FLEURS.

Meant for a single Kaggle T4 (16 GB). Only the LoRA adapter weights are
trained and saved, so the output folder is a few tens of MB.

    python Backend/finetune.py --output_dir runs/whisper-small-am-lora
"""
import argparse

from common import (
    BASE_MODEL,
    MAX_LABEL_TOKENS,
    SpeechSeq2SeqCollator,
    load_fleurs,
    load_model,
    load_processor,
    prepare_example,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=BASE_MODEL)
    p.add_argument("--output_dir", default="runs/whisper-small-am-lora")
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=200)
    p.add_argument("--num_proc", type=int, default=1, help="processes for feature extraction")
    p.add_argument("--dataloader_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def add_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def build_trainer(model, processor, train_ds, eval_ds, args):
    import math

    import torch
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    warmup_steps = max(1, int(0.05 * steps_per_epoch * args.epochs))

    collator = SpeechSeq2SeqCollator(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,  # 5% of training
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        remove_unused_columns=False,  # PEFT wrapper hides the forward signature
        label_names=["labels"],
        dataloader_num_workers=args.dataloader_workers,
        seed=args.seed,
    )
    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )


def main():
    args = parse_args()
    processor = load_processor(args.model_name)
    model = load_model(args.model_name)
    model = add_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)

    def prep(split, max_samples):
        ds = load_fleurs(split, max_samples)
        ds = ds.map(
            prepare_example,
            fn_kwargs={"processor": processor},
            remove_columns=ds.column_names,
            num_proc=args.num_proc if args.num_proc > 1 else None,
        )
        return ds.filter(lambda labels: len(labels) <= MAX_LABEL_TOKENS, input_columns=["labels"])

    train_ds = prep("train", args.max_train_samples)
    eval_ds = prep("validation", args.max_eval_samples)
    print(f"train={len(train_ds)} validation={len(eval_ds)}")

    trainer = build_trainer(model, processor, train_ds, eval_ds, args)
    trainer.train()

    adapter_dir = f"{args.output_dir}/adapter"
    trainer.model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
