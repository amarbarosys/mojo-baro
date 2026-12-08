from std.python import Python, PythonObject


def main() raises:
    var os = Python.import_module("os")
    var sys = Python.import_module("sys")
    var builtins = Python.import_module("builtins")

    var code = """
import argparse
from pathlib import Path
import torch
torch.backends.cudnn.enabled = False
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

def run(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--base-model', required=True)
    p.add_argument('--train-file', default='bench/qwen-harness-loop/mined/sft_train.jsonl')
    p.add_argument('--out-dir', default='.work/qlora-claude-adapter')
    p.add_argument('--max-steps', type=int, default=200)
    p.add_argument('--batch-steps', type=int, default=50)
    p.add_argument('--max-seq-len', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_dataset('json', data_files=args.train_file, split='train')
    def fmt(ex):
        if 'messages' in ex:
            return {'text': tokenizer.apply_chat_template(ex['messages'], tokenize=False, add_generation_prompt=False)}
        return {'text': ex['text']}
    ds = ds.map(fmt)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb, device_map='auto', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    model = get_peft_model(model, lora)
    ckpts = sorted(out.glob('checkpoint-*'))
    resume = str(ckpts[-1]) if ckpts else None
    max_steps = 2 if args.smoke else args.max_steps
    cfg = SFTConfig(output_dir=str(out), max_steps=max_steps, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, logging_steps=1, save_steps=args.batch_steps,
        save_total_limit=3, bf16=True, fp16=False, optim='paged_adamw_8bit', lr_scheduler_type='cosine',
        warmup_steps=5, report_to='none', max_length=args.max_seq_len, packing=True, dataset_text_field='text')
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tokenizer)
    if resume:
        print('RESUME_FROM', resume)
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()
    adapter_dir = out / 'adapter'
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print('ADAPTER_SAVED', adapter_dir)
"""
    var mod = Python.evaluate(code, file=True, name="train_qlora")
    var argv = sys.argv[1:]
    _ = mod.run(argv)
