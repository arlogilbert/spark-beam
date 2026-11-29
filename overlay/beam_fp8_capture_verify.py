"""Observe real target C1 FULL FP8 projection capture/replay, then self-remove.

Derived from the project's tested O observer. Metadata only; no output changes.
"""
import json
import re


def before_capture(runner):
    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
    assert runner.vllm_config.num_speculative_tokens == 3 and runner.decode_query_len == 4
    assert type(runner.speculator).__name__ == 'DFlash2Speculator'
    assert not runner.speculator.use_local_argmax_reduction
    assert not torch.cuda.is_current_stream_capturing()
    assert not hasattr(runner,'_beam_fp8_capture_state')
    rank=get_tp_group().rank_in_group
    layers=[]
    for name,layer in runner.model.named_modules():
        match=re.fullmatch(r'model\.layers\.(\d+)\.self_attn\.(qkv_gate_proj|o_proj)',name)
        if match is None:
            continue
        role=match[2];width=5120 if role=='qkv_gate_proj' else 1536
        output=3584 if role=='qkv_gate_proj' else 5120
        assert isinstance(layer.scheme,CompressedTensorsW8A8Fp8)
        assert type(layer.scheme.fp8_linear).__name__=='CutlassFP8ScaledMMLinearKernel'
        assert tuple(layer.weight.shape)==(width,output) and layer.weight.dtype==torch.float8_e4m3fn
        assert layer.bias is None and 'apply' not in layer.quant_method.__dict__
        layers.append((name,layer,width,output))
    assert len(layers)==104 and len({id(m.quant_method) for _,m,_,_ in layers})==104
    manager=runner.cudagraph_manager;original_capture=CudaGraphManager.capture
    assert getattr(original_capture,'__name__',None)=='capture'
    active_desc=None;seen=set();hooks={}
    state=dict(rank=rank,real_worker_capture=False,capture_hook_removed=False)
    runner._beam_fp8_capture_state=state
    def eligible(desc):
        return desc is not None and desc.num_tokens==4 and desc.num_reqs==1 and desc.uniform_token_count==4 and desc.cg_mode==CUDAGraphMode.FULL
    for name,layer,width,output in layers:
        method=layer.quant_method;original=method.apply
        def make_observer(name,layer,width,output,method,original):
            def observed(actual_layer,x,bias=None):
                result=original(actual_layer,x,bias)
                if torch.cuda.is_current_stream_capturing() and eligible(active_desc):
                    assert actual_layer is layer and bias is None
                    assert tuple(x.shape)==(4,width) and x.dtype==torch.bfloat16
                    assert x.is_cuda and x.device==layer.weight.device and x.is_contiguous()
                    assert tuple(result.shape)==(4,output) and result.dtype==torch.bfloat16
                    assert method.__dict__.get('apply') is observed
                    seen.add(name);delattr(method,'apply')
                    if len(seen)==104:
                        state.update(real_worker_capture=True,projections=104,rows=4,backend='CutlassFP8ScaledMMLinearKernel')
                        print('BEAM_FP8_ATTENTION_REAL_CAPTURE '+json.dumps(state),flush=True)
                return result
            return observed
        observed=make_observer(name,layer,width,output,method,original)
        method.apply=observed;hooks[method]=observed
    def observed_capture(self,create_forward_fn,*args,**kwargs):
        if self is not manager:
            return original_capture(self,create_forward_fn,*args,**kwargs)
        def factory(desc,*factory_args,**factory_kwargs):
            forward=create_forward_fn(desc,*factory_args,**factory_kwargs)
            def observed_forward(*forward_args,**forward_kwargs):
                nonlocal active_desc
                previous=active_desc;active_desc=desc
                try:return forward(*forward_args,**forward_kwargs)
                finally:active_desc=previous
            return observed_forward
        try:return original_capture(self,factory,*args,**kwargs)
        finally:
            assert CudaGraphManager.capture is observed_capture
            CudaGraphManager.capture=original_capture
            for method,observer in hooks.items():
                if method.__dict__.get('apply') is observer:delattr(method,'apply')
            state['capture_hook_removed']=all('apply' not in method.__dict__ for method in hooks) and CudaGraphManager.capture is original_capture
    CudaGraphManager.capture=observed_capture


def arm(runner):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    rank=get_tp_group().rank_in_group;state=runner._beam_fp8_capture_state
    assert state==dict(rank=rank,real_worker_capture=True,capture_hook_removed=True,projections=104,rows=4,backend='CutlassFP8ScaledMMLinearKernel'),state
    manager=runner.cudagraph_manager
    assert any(d.num_tokens==4 and d.num_reqs==1 and d.uniform_token_count==4 and d.cg_mode==CUDAGraphMode.FULL for d in manager.graphs)
    original=CudaGraphManager.run_fullgraph
    assert getattr(original,'__name__',None)=='run_fullgraph'
    def verified(self,desc):
        result=original(self,desc)
        if self is manager and desc.num_tokens==4 and desc.num_reqs==1 and desc.uniform_token_count==4 and desc.cg_mode==CUDAGraphMode.FULL:
            assert CudaGraphManager.run_fullgraph is verified
            CudaGraphManager.run_fullgraph=original;del runner._beam_fp8_capture_state
            print('BEAM_FP8_ATTENTION_REPLAY_VERIFIED '+json.dumps(dict(rank=rank,projections=104,target_rows=4,backend='CutlassFP8ScaledMMLinearKernel',real_capture_proved=True,capture_hook_removed=True,replay_hook_removed=CudaGraphManager.run_fullgraph is original)),flush=True)
        return result
    CudaGraphManager.run_fullgraph=verified
