# the whole thing is basically a dictionary 
#
# file format : |header 8B | Json data (metadata on the layout)| actual tensors|
# safe_open() is similar to fopen of c 
# all we need to know are 
# safe_open() , .keys(), .get_tensor(), 
# f.get_slice("embedding") to get a particular tensor
# to save:
# tensors = {"embed" : torch.zeors, "attn" : torch.torch.zeros}
# save_file(tensors,"model.safetensors")
#
from safetensors import safe_open 
#if we want to get it directly from the web
from huggingface_hub import get_safetensors_metadata
#if wew have the file locally 
from huggingface_hub import get_local_safetensors_metadata

tensors = {}

#framework means convert this to np pt jx (numpy pytorchtensor hax tensor types)
with safe_open("../models/LFM3-1.7B/model.safetensors", framework="pt",device=0) as f:
    print(list(f.keys()))
    print(f.metadata())
    for name in f.keys():
        view = f.get_slice(name)
        print(name,view.get_shape(),view.get_dtype())
