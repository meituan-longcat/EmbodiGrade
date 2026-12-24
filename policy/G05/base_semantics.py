"""Check and remap G05 base weights for the Dual-YAM action layout."""
from __future__ import annotations
import json
import os
from pathlib import Path

VOCAB_KEYS = ("model.vlm.input_proj.weight", "model.vlm.output_proj.weight")
PROJECTION_AXES = {
    "model.action_expert.input_proj.weight": -1,
    "model.action_expert.output_proj.weight": 0,
    "model.action_expert.output_proj.bias": 0,
    "model.proprio_embedder.mlp.0.weight": -1,
}

def token_maps(model, base_config):
    """Reconstruct base registration with native helpers, no policy/codec reload."""
    from g05.tokenizer.interface.vq_base import _compute_marker_strs
    from g05.tokenizer.token_registry import TokenRegistry
    from omegaconf import OmegaConf
    processor = model.processor
    action_tokenizer = model.action_tokenizer
    base_arch = base_config.model.model_arch
    base_parts = OmegaConf.to_container(base_arch.AT_CONFIG.parts_meta)
    target_parts = dict(action_tokenizer.action_tokenizer.key_dims)
    expected_target = {"left_control":9,"left_gripper":1,"right_control":9,"right_gripper":1}
    if list(target_parts.items()) != list(expected_target.items()) or list(base_parts.items()) != list(expected_target.items())+[("lower_body",7)]:
        raise ValueError(f"Remap is only approved for base27 -> Dual-YAM grouped20: {base_parts}, {target_parts}")
    if action_tokenizer.block_wise_autoregressive or base_arch.AT_CONFIG.block_wise_autoregressive:
        raise ValueError("This opt-in mapping is not a BAR adaptation")
    patterns = list(base_arch.AT_CONFIG.rule_based_key_patterns)
    nn_keys = [key for key in base_parts if not any(pattern in key for pattern in patterns)]
    rule_keys = [key for key in base_parts if any(pattern in key for pattern in patterns)]
    residuals = action_tokenizer._decode_meta.total_residuals
    codebook_size = action_tokenizer._codebook_size
    if codebook_size != base_arch.AT_CONFIG.model_arch.codebook_size:
        raise ValueError("ActionCodec codebook identity differs from the official base config")
    base_registry = TokenRegistry(processor.hf_processor_path, base_arch.hf_processor_class,
                                  add_loc_tokens=bool(base_arch.get("add_loc_tokens",False)))
    base_prefix = base_registry.tokenizer._tokenizer.get_vocab()
    base_registry.register([f"<action{i:04d}>" for i in range(codebook_size)]+
                           _compute_marker_strs(nn_keys,rule_keys,residuals))
    base_registry.register(["<EOV>","<state>"])
    old_map = base_registry.tokenizer._tokenizer.get_vocab()
    new_map = processor.tokenizer._tokenizer.get_vocab()
    if any(token not in old_map for token in new_map):
        raise ValueError("Target contains tokens with no official-base identity")
    if any(new_map.get(token) != token_id for token,token_id in base_prefix.items()):
        raise ValueError("HF base vocabulary IDs shifted before action-token registration")
    if (len(old_map),len(new_map),residuals) != (252189,252185,4):
        raise ValueError("Token/codec identity differs from the CPU-audited Dual-YAM contract")
    return old_map,new_map,base_parts,target_parts

def load_with_semantic_guard(native_load, model, state_dict, base_config, *, extra_prefixes=None, load_config=None):
    """CPU-testable boundary around the unchanged native checkpoint loader."""
    import torch
    old_map,new_map,base_parts,target_parts = token_maps(model,base_config)
    discovered_vocab_keys = sorted(key for key,tensor in state_dict.items()
                                  if tensor.ndim >= 2 and tensor.shape[0] == len(old_map))
    if discovered_vocab_keys != sorted(VOCAB_KEYS):
        raise ValueError(f"Uncovered vocabulary-related weights: {discovered_vocab_keys}")
    config = dict(load_config or {})
    if "token_row_remap" in config:
        raise ValueError("Refusing to overwrite another token-remapping contract")
    first_added_id = min(model.processor.get_added_token_id_map().values())
    # The full HF prefix was verified by token identity above. Only the added
    # tail needs row moves; avoid 248k redundant per-row copies in native helper.
    config["token_row_remap"] = {"keys":list(VOCAB_KEYS),
                               "old_token_to_id":{k:v for k,v in old_map.items() if v>=first_added_id},
                               "new_token_to_id":{k:v for k,v in new_map.items() if v>=first_added_id}}
    # Both native tied embeddings must agree before restoring their native tie.
    first,second = [state_dict[key] for key in VOCAB_KEYS]
    if first.shape != second.shape:
        raise ValueError("Official tied vocab weights have different shapes")
    for start in range(0,first.shape[0],4096):
        if not torch.equal(first[start:start+4096],second[start:start+4096]):
            raise ValueError("Official input/output vocabulary weights disagree")
    native_load(model,state_dict,extra_prefixes=extra_prefixes,load_config=config)
    vlm = model.model.vlm
    if not getattr(vlm.config,"tie_word_embeddings",True):
        raise ValueError("This base recipe requires its original tied vocabulary weights")
    # Native assign=True loading can replace aliases with separate Parameters;
    # preserve the exact tie specified by G05ModelQwen35.resize_embedding.
    if not torch.equal(vlm.input_proj.weight,vlm.output_proj.weight):
        raise ValueError("Remapped input/output vocab tensors disagree")
    vlm.output_proj.weight = vlm.input_proj.weight
    current_state = model.state_dict()
    old_rows = torch.empty(len(new_map),dtype=torch.long)
    for token,new_id in new_map.items():
        old_rows[new_id] = old_map[token]
    for key in VOCAB_KEYS:
        target = current_state[key]
        for start in range(0,len(new_map),4096):
            expected = state_dict[key].index_select(0,old_rows[start:start+4096]).to(target.dtype)
            actual = target[start:start+4096].detach().cpu()
            if not torch.equal(actual,expected.cpu()):
                raise ValueError(f"Vocab-row semantic verification failed: {key}, row {start}")
    for key,axis in PROJECTION_AXES.items():
        target = current_state[key]
        expected = state_dict[key].narrow(axis,0,target.shape[axis]).to(target.dtype)
        if not torch.equal(target.detach().cpu(),expected.cpu()):
            raise ValueError(f"Native prefix projection copy failed: {key}")
    shifted = sorted([{"token":token,"base_id":old_map[token],"current_id":new_id}
                      for token,new_id in new_map.items() if old_map[token]!=new_id],key=lambda row:row["current_id"])
    return {"status":"已通过","scope":"official-base semantic initialization before optimizer updates",
            "native_helper":"remap_vocab_rows_by_token via load_state_dict_safely",
            "all_current_tokens_verified":len(new_map),"base_tokens":len(old_map),
            "unknown_new_tokens":[],"vocab_weight_keys":list(VOCAB_KEYS),"shifted_tokens":shifted,
            "base_parts":base_parts,"target_parts":target_parts,
            "projection_prefix_copy_verified":list(PROJECTION_AXES),
            "tied_weight_object_identical":vlm.output_proj.weight is vlm.input_proj.weight,
            "native_source_modified":False}

def install_dual_yam_remap(base_path: Path, receipt_dir: Path):
    """Enable only for the exact base path; checkpoint reloads are not remapped."""
    from omegaconf import OmegaConf
    from g05.utils.checkpoint import checkpoint_utils
    base_path = base_path.resolve(strict=True)
    base_config = OmegaConf.load(base_path.parents[1]/".hydra/config.yaml")
    original = checkpoint_utils.load_model_from_checkpoint
    native_load = checkpoint_utils.load_state_dict_safely
    def load(model_arch_cfg, ckpt_path, *args, **kwargs):
        if Path(ckpt_path).resolve() != base_path:
            return original(model_arch_cfg,ckpt_path,*args,**kwargs)
        if (model_arch_cfg.action_dim,model_arch_cfg.proprio_dim)!=(20,20):
            raise ValueError("Semantic remap only supports the approved Dual-YAM grouped20 model")
        captured = {}
        def guarded(model,state_dict,extra_prefixes=None,load_config=None):
            receipt = load_with_semantic_guard(native_load,model,state_dict,base_config,
                                               extra_prefixes=extra_prefixes,load_config=load_config)
            receipt["base_checkpoint"] = str(base_path)
            receipt["rank"] = int(os.environ.get("RANK","0"))
            captured.update(receipt)
        checkpoint_utils.load_state_dict_safely = guarded
        try:
            result = original(model_arch_cfg,ckpt_path,*args,**kwargs)
        finally:
            checkpoint_utils.load_state_dict_safely = native_load
        import torch
        loaded = result[0] if isinstance(result,tuple) else result
        vlm = loaded.model.vlm
        if not torch.equal(vlm.input_proj.weight,vlm.output_proj.weight):
            raise ValueError("Input/output vocabulary weights diverged on device transfer")
        vlm.output_proj.weight = vlm.input_proj.weight
        captured["post_device_tied_weight_object_identical"] = vlm.output_proj.weight is vlm.input_proj.weight
        captured["model_device"] = str(vlm.input_proj.weight.device)
        print("G05_BASE_SEMANTIC_MAPPING " + json.dumps({**captured, "status": "passed"}), flush=True)
        if captured["rank"] == 0:
            target = receipt_dir/"base_semantic_initialization_receipt.json"
            if target.exists():
                raise FileExistsError(target)
            target.write_text(json.dumps(captured,ensure_ascii=False,indent=2)+"\n")
        return result
    checkpoint_utils.load_model_from_checkpoint = load
