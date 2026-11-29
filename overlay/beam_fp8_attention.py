"""Candidate-only official FP8 attention overlay; original ModelOpt MoE intact."""
import hashlib
import json
import os
from pathlib import Path
import re

REVISION = 'acc3abd45767664dd1891b794eeec8c439367fb7'
WEIGHT_SHA256 = 'f99f05ef418c77e8ef54e871fc9b287670ec275fd830abab3a0873d1e8c6ccec'
_PREFIX = re.compile(r'model\.layers\.(\d+)\.self_attn')
_WEIGHT = re.compile(r'(?:model\.)?layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)\.weight')
_SIZES = {'q_proj': (6144, 5120), 'k_proj': (1024, 5120),
          'v_proj': (1024, 5120), 'gate_proj': (6144, 5120),
          'o_proj': (5120, 6144)}


def _path():
    value = os.environ.get('BEAM_FP8_ATTENTION_PATH')
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('FP8 attention requires an absolute read-only overlay path')
    return path


def projection_quant_config(original, prefix):
    """Only target attention projections; KV and all MoE use original config."""
    if _path() is None:
        return original
    if original is None or original.get_name() != 'modelopt_fp4':
        return original  # In particular the original BF16 DFlash2 config.
    match = _PREFIX.fullmatch(prefix)
    if match is None:
        return original  # Drafter and unrelated model prefixes are untouched.
    if not 0 <= int(match[1]) < 52:
        raise ValueError('Unexpected target attention layer')
    if original is None or original.get_name() != 'modelopt_fp4':
        raise ValueError('Overlay requires original ModelOpt NVFP4 target')
    from vllm.distributed import get_tensor_model_parallel_world_size
    if get_tensor_model_parallel_world_size() != 4:
        raise ValueError('Official hybrid attention candidate requires TP4')
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    config = json.loads(Path('/opt/beam-fp8-attention/quantization.json').read_text())
    # This config object goes ONLY to the projection constructors, never KV/MoE.
    return CompressedTensorsConfig.from_config(config)


def _verify_config(config, original):
    if (config.num_hidden_layers != 52 or config.hidden_size != 5120
            or config.num_attention_heads != 48 or config.num_key_value_heads != 8
            or original is None or original.get_name() != 'modelopt_fp4'):
        raise ValueError('Unsupported target for official attention overlay')


def _validate_file(path):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError('Official attention extraction SHA256 mismatch')


def overlay_attention_weights(weights, config, original):
    """Replace exact canonical attention weights and inject their official scales.

    Wrap the OUTER BeamForCausalLM checkpoint iterator exactly once.
    AutoWeightsLoader delegates partial prefix groups to BeamModel; complete
    coverage must never be required per such group. Preserve the incoming
    namespace for the native child stacked mapper.
    Any duplicate/missing target projection or unexpected scale is fatal.
    """
    path = _path()
    if path is None:
        yield from weights
        return
    if original is None or original.get_name() != 'modelopt_fp4':
        yield from weights
        return
    _verify_config(config, original)
    _validate_file(path)
    import torch
    from safetensors import safe_open
    expected = {f'model.layers.{layer}.self_attn.{proj}.{suffix}'
                for layer in range(52) for proj in _SIZES
                for suffix in ('weight', 'weight_scale')}
    seen = set()
    with safe_open(str(path), framework='pt', device='cpu') as source:
        metadata = source.metadata()
        if (metadata.get('revision') != REVISION
                or metadata.get('source') != 'reflection/Beam-1.0-501B-A23B-FP8'
                or set(source.keys()) != expected):
            raise ValueError('Wrong official FP8 overlay metadata/tensor set')
        for name, tensor in weights:
            match = _WEIGHT.fullmatch(name)
            if match is None:
                # The base NVFP4 checkpoint must not contribute competing
                # attention scales (or quantized attention weights).
                if '.self_attn.' in name and name.endswith('.weight_scale'):
                    raise ValueError('Unexpected base attention scale: ' + name)
                yield name, tensor
                continue
            layer, projection = int(match[1]), match[2]
            if not 0 <= layer < 52 or (layer, projection) in seen:
                raise ValueError('Duplicate/unexpected attention projection')
            if tuple(tensor.shape) != _SIZES[projection] or tensor.dtype != torch.bfloat16:
                raise ValueError('Original BF16 attention shape/dtype mismatch')
            canonical = 'model.' + name.removeprefix('model.')
            replacement = source.get_tensor(canonical)
            scale = source.get_tensor(canonical + '_scale')
            if (tuple(replacement.shape) != _SIZES[projection]
                    or replacement.dtype != torch.float8_e4m3fn
                    or tuple(scale.shape) != (_SIZES[projection][0], 1)
                    or scale.dtype != torch.bfloat16
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError('Official FP8 tensor/scale contract mismatch')
            seen.add((layer, projection))
            yield name, replacement
            yield name + '_scale', scale
        if len(seen) != 260:
            raise ValueError(f'Incomplete official FP8 attention load: {len(seen)}/260')


def audit_loaded_attention(model):
    if _path() is None:
        return
    if model.quant_config is None or model.quant_config.get_name() != 'modelopt_fp4':
        return
    import torch
    from safetensors import safe_open
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
    rank = get_tensor_model_parallel_rank()
    records = []
    def digest(t):
        return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    def shard(value):
        n = value.shape[0] // 4
        return value[rank*n:(rank+1)*n].contiguous()
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]), safe_open(str(_path()), framework='pt', device='cpu') as source:
        for name, module in model.named_modules():
            match = re.fullmatch(r'model\.layers\.(\d+)\.self_attn\.(qkv_gate_proj|o_proj)', name)
            if match is None:
                continue
            layer, projection = int(match[1]), match[2]
            scheme = getattr(module, 'scheme', None)
            if not isinstance(scheme, CompressedTensorsW8A8Fp8):
                raise ValueError('Target attention fell back from FP8: ' + name)
            kernel = scheme.fp8_linear
            backend = type(kernel).__name__
            if backend not in ('CutlassFP8ScaledMMLinearKernel', 'FlashInferFP8ScaledMMLinearKernel', 'ChannelWiseTorchFP8ScaledMMLinearKernel'):
                raise ValueError('Unreviewed W8A8 backend/layout: ' + backend)
            prefix = f'model.layers.{layer}.self_attn.'
            if projection == 'qkv_gate_proj':
                parts = ('q_proj', 'k_proj', 'v_proj', 'gate_proj')
                expected_weight = torch.cat([shard(source.get_tensor(prefix+p+'.weight')) for p in parts], dim=0)
                expected_scale = torch.cat([shard(source.get_tensor(prefix+p+'.weight_scale')) for p in parts], dim=0).float()
            else:
                expected_weight = source.get_tensor(prefix+'o_proj.weight')[:,rank*1536:(rank+1)*1536].contiguous()
                expected_scale = source.get_tensor(prefix+'o_proj.weight_scale').float()
            weight, scale = module.weight, module.weight_scale
            if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
                raise ValueError('Wrong native FP8 weight/scale dtype: ' + name)
            actual_weight = weight.detach().T.contiguous().cpu()
            actual_scale = scale.detach().cpu().reshape(-1,1)
            if (actual_weight.shape != expected_weight.shape
                    or not torch.equal(actual_weight.view(torch.uint8), expected_weight.view(torch.uint8))
                    or not torch.equal(actual_scale, expected_scale)
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError('Loaded weight/scale bytes differ from official TP shard: ' + name)
            checks = []
            reference_weight = expected_weight.cuda().double() * expected_scale.cuda().double()
            k = expected_weight.shape[1]
            for rows in (3,4,6):
                torch.manual_seed(2026111500 + 1000*layer + rows)
                x = (torch.randn((rows,k),device=weight.device)*.1).to(torch.bfloat16)
                qx, sx = kernel.quant_fp8(x,None,None)
                reference = (qx[:rows].double()*sx[:rows].double()) @ reference_weight.T
                actual = scheme.apply_weights(module,x,None)
                repeated = scheme.apply_weights(module,x,None)
                error = actual.double()-reference
                rel = torch.linalg.vector_norm(error).item()/max(torch.linalg.vector_norm(reference).item(),1e-30)
                passed = actual.dtype == torch.bfloat16 and actual.shape == (rows,expected_weight.shape[0]) and bool(torch.isfinite(actual).all()) and rel <= .005 and torch.equal(actual,repeated)
                checks.append(dict(rows=rows,rel_l2=rel,max_abs=error.abs().max().item(),passed=passed))
                if not passed:
                    raise ValueError('Loaded FP8 quantized-operand kernel check failed: '+name+':'+str(checks[-1]))
            records.append(dict(name=name,weight_shape=list(weight.shape),weight_dtype=str(weight.dtype),weight_bytes=weight.numel(),scale_shape=list(scale.shape),scale_dtype=str(scale.dtype),backend=backend,official_tp_weight_bytes_equal=True,official_tp_scale_values_equal=True,weight_sha256=digest(actual_weight),scale_sha256=digest(actual_scale),checks=checks))
            del reference_weight,expected_weight,expected_scale,actual_weight,actual_scale
    if len(records) != 104:
        raise ValueError(f'FP8 target projection coverage {len(records)}/104')
    root = Path('/root/.cache/beam_fp8_attention_validation')
    root.mkdir(parents=True,exist_ok=True)
    result = dict(revision=REVISION,overlay_sha256=WEIGHT_SHA256,rank=rank,projections=records,quality_passed=False,promoted=False,scope='All104 official TP weight/scale identities and312 native-kernel/quantized-operand FP64 numerical checks; not independent quantizer or full-model quality/performance proof')
    (root/f'rank-{rank}.json').write_text(json.dumps(result,indent=2))
