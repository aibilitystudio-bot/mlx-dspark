import argparse
import json
import math
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_dspark.gguf_convert import read_gguf_header, _map_name, _NP_OF
from mlx_dspark.load import load_dflash
from mlx.utils import tree_flatten
parser = argparse.ArgumentParser(description="Convert Nemotron DFlash BF16 GGUF to MLX")
parser.add_argument("source", type=Path)
parser.add_argument("config", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
src, config_path, out = args.source, args.config, args.output
meta,tensors,offset=read_gguf_header(src)
assert meta['general.architecture']=='dflash'
cfg=json.loads(config_path.read_text()); cfg.pop('quantization_config',None); cfg['has_own_lm_head']=False
cfg['dflash_config']['draft_block_causal']=meta['dflash.attention.causal']
assert [i+1 for i in cfg['dflash_config']['target_layer_ids']]==meta['dflash.target_layers']
headmap={'fc.weight':'fc.weight','enc.output_norm.weight':'hidden_norm.weight','output_norm.weight':'norm.weight'}
weights={}
with src.open('rb') as f:
    for name,shape,typ,off in tensors:
        key=headmap[name] if name in headmap else _map_name(name)
        dtype,size=_NP_OF[typ]; f.seek(offset+off)
        raw=np.frombuffer(f.read(math.prod(shape)*size),dtype=dtype).reshape(shape[::-1])
        arr=mx.array(raw)
        if typ==30: arr=arr.view(mx.bfloat16)
        # GGUF DFlash uses Qwen-style non-interleaved RoPE; preserve original rows pending parity validation.
        weights[key]=arr
out.mkdir(exist_ok=True)
mx.save_safetensors(str(out/'model.safetensors'),weights)
(out/'config.json').write_text(json.dumps(cfg,indent=2))
del weights
model,config=load_dflash(str(out),quantize=False)
print('PASS load',len(tree_flatten(model.parameters())), 'tensors', 'block causal', model.block_causal, 'target layers',config.target_layer_ids)
print('Saved',out)
