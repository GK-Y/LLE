# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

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

import sys 

# print("Script name:", sys.argv[0])
# print("Number of args:", len(sys.argv))
# print("Args:", sys.argv[1:])

meta = {}
#framework means convert this to np pt jx (numpy pytorchtensor hax tensor types)
with safe_open("../models/LFM3-1.7B/model.safetensors", framework="pt",device=0) as f:
    # print(list(f.keys()))
    # print(f.metadata())
    for name in f.keys():
        view = f.get_slice(name)
        meta[name] = [view.get_shape(),view.get_dtype()]

args = sys.argv[1:]
if(len(args) == 0):
    print("No arg given")

elif(args[0] == "--all"):
    print(f"{'Layer':<45} │{'Shape':<15} │Dtype")
    for i in meta.keys():
        print(f"{i:<45} │{str(meta[i][0]):<15} │{meta[i][1]}")
# elif(args[0] == "--slice"):
#     if(args[1] in view):
#

elif(args[0] == "--help"):
    print("metadata <command>")
    print("Commands available:")
    print("all : Will print the metadata of every tensor layer")

else:
    print("Not a valid arg")

