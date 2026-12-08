from std.python import Python, PythonObject


def main() raises:
    var sys = Python.import_module("sys")
    var code = """
import argparse, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def run(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--adapter', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map='cpu', trust_remote_code=True)
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print('MERGED', a.out)

run(list(sys.argv[1:]))
"""
    # run with sys.argv passed through
    var builtins = Python.import_module("builtins")
    var g = Python.dict()
    g["sys"] = sys
    var b = Python.import_module("builtins")
    _ = b.exec(code, g, g)
