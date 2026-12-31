"""Test promotion, odd pitch and replay under torch.compile fullgraph."""
import os
import torch
import vllm._C

torch.ops.load_library(os.environ['WOA_LIB'])

def project(a,sa,b,sb):
    m=a.shape[0]
    q=a.new_empty((m,8192))
    s=sa.new_empty((64,(m+3)//4*4)).T[:m]
    torch.ops._C.sm90_wo_a_fp8_out(a,sa,b,sb,q,s)
    return q,s

torch.manual_seed(0)
compiled=torch.compile(project, fullgraph=True, dynamic=True)
with torch.device("cuda"),torch.inference_mode():
    for m in (35,128,129,1025):
        pitch=(m+3)&~3
        a=(torch.randn(8,m,4096)*32).to(torch.float8_e4m3fn).transpose(0,1)
        b=(torch.randn(8,1024,4096)*32).to(a.dtype)
        sa=torch.exp2(torch.randint(-10,-2,(8,32,pitch)).float()).permute(2,0,1)[:m]
        sb=torch.exp2(torch.randint(-10,-2,(8,8,32)).float())
        args=(a,sa,b,sb)
        out,s=project(*args)
        q,sc=compiled(*args)
        assert torch.equal(q.view(torch.uint8),out.view(torch.uint8))
        assert sc.stride()==s.stride() and torch.equal(sc,s)
        print('COMPILE_PASS',m,s.stride(),flush=True)
