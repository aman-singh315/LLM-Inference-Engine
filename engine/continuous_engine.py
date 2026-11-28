import torch
import time
import flashinfer

class ContinuousEngine:

  def __init__(self, model, tokenizer, scheduler, device, max_batch_size):
    self.model = model
    self.tokenizer = tokenizer
    self.scheduler = scheduler
    self.device = device
    self.max_batch_size = max_batch_size
    self.ignore_eos = False

    # Block-based memory
    self.block_size = 16
    config = model.config

    self.num_layers = config.num_hidden_layers
    self.num_kv_heads = config.num_key_value_heads
    self.num_q_heads = config.num_attention_heads
    self.head_dim = config.hidden_size // config.num_attention_heads
    self.hidden_size = config.hidden_size

    self.block_pool = BlockPool(
      total_blocks=1024,
      block_size=self.block_size,
      num_layers=self.num_layers,
      num_heads=self.num_kv_heads,
      head_dim=self.head_dim,
      device=device
    )
    #right padding so prompt tokens occupy [0 : prompt_len]
    self.tokenizer.padding_side = "right"


    # NEW: grab direct references to the model's internal layers.
    # We are NOT copying weights — these are references to the
    # same nn.Module objects HF already loaded. We're just going
    # to call their sub-pieces (norm, proj, mlp) ourselves instead
    # of letting HF's LlamaModel.forward() orchestrate them.

    llama_model = model.model
    self.embed_tokens = llama_model.embed_tokens
    self.layers = llama_model.layers
    self.final_norm = llama_model.norm
    self.lm_head = model.lm_head

    if hasattr(llama_model, "rotary_emb"):
      self.rotary_emb = llama_model.rotary_emb
      self._rope_is_model_level = True
    else:
      self.rotary_emb = self.layers[0].self_attn.rotary_emb
      self._rope_is_model_level = False

# --------------------------------------------------
# FUSED CUDA ROPE V1: PRECOMPUTE TINYLLAMA CACHE
# --------------------------------------------------

    self.rope_kernel = rope_v1_ext
    self.rope_cache_len = int(config.max_position_embeddings)

    param = next(model.parameters())

    rope_dummy = torch.empty(
      1,
      self.rope_cache_len,
      self.hidden_size,
      device=device,
      dtype=param.dtype
    )

    rope_cache_positions = torch.arange(
      self.rope_cache_len,
      device=device,
      dtype=torch.long
    ).unsqueeze(0)

    with torch.inference_mode():
      cos_full, sin_full = self.rotary_emb(
        rope_dummy,
        rope_cache_positions
      )

    # V1 expects [MAX_SEQ, 32], not [1, MAX_SEQ, 64].
    half_dim = self.head_dim // 2

    self.rope_cos_cache = (
      cos_full[0, :, :half_dim].contiguous()
    )

    self.rope_sin_cache = (
      sin_full[0, :, :half_dim].contiguous()
    )

    assert self.rope_cos_cache.shape == (
      self.rope_cache_len, half_dim
    )

    assert self.rope_sin_cache.shape == (
      self.rope_cache_len, half_dim
    )

    assert self.rope_cos_cache.dtype == torch.float16
    assert self.rope_sin_cache.dtype == torch.float16

    print(
      "Fused RoPE cache ready:",
      self.rope_cos_cache.shape,
      self.rope_cos_cache.dtype
    )
# ---------------------------------------------------------------------

    self.attn_scale = self.head_dim ** -0.5


    self.q_dim = self.num_q_heads * self.head_dim
    self.kv_dim = self.num_kv_heads * self.head_dim

    self.flashinfer_workspace = torch.empty(
        32 * 1024 * 1024, dtype=torch.uint8, device=device
    )

    self.flashinfer_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        self.flashinfer_workspace,
        kv_layout="HND"
    )

    # Pre-compute the combined weights

    self.fused_gate_up_weights = []
    self.fused_gate_up_biases = []

    for layer in self.layers:
      gate_weight = layer.mlp.gate_proj.weight.detach()
      up_weight = layer.mlp.up_proj.weight.detach()

      combined_weight = torch.cat(
        [gate_weight, up_weight],
        dim=0
      ).contiguous()

      self.fused_gate_up_weights.append(combined_weight)

      gate_bias = layer.mlp.gate_proj.bias
      up_bias = layer.mlp.up_proj.bias

      if gate_bias is None and up_bias is None:
        fused_bias = None

      elif gate_bias is not None and up_bias is not None:
        fused_bias = torch.cat(
          [gate_bias.detach(), up_bias.detach()],
          dim=0
        ).contiguous()

      else:
        raise ValueError("Gate and up projection bias configurations differ.")

      self.fused_gate_up_biases.append(fused_bias)

    # ---------------- PREFILL ----------------
  @torch.no_grad()
  def run_prefill(self):

    new_reqs = [
      r for r in self.scheduler.active
      if r.state is None
    ]

    if not new_reqs:
      return

    prompts = [r.prompt for r in new_reqs]

    batch = self.tokenizer(
      prompts,
      return_tensors="pt",
      padding=True
    ).to(self.device)

    torch.cuda.synchronize()
    t0 = time.time()

    # Actual prefill
    outputs = self.model(
      input_ids=batch["input_ids"],
      attention_mask=batch["attention_mask"],
      use_cache=True
    )

    torch.cuda.synchronize()
    #Measuring the prefill latency
    print(f"Prefill batch size {len(new_reqs)} | {time.time() - t0:.4f}s")

    prompt_lengths = batch["attention_mask"].sum(dim=1)  # here we are excluding the masks and getting real prompt length

    for i, req in enumerate(new_reqs):
      req.state = RequestState()  # this means This request now has an inference state.
      prompt_len = prompt_lengths[i].item()

      # Allocate blocks for prompt
      num_blocks = (prompt_len + self.block_size - 1) // self.block_size

      for _ in range(num_blocks):
        block_id = self.block_pool.allocate()
        req.state.block_ids.append(block_id)

      req.state.total_tokens = prompt_len


      # Write KV into blocks
      self._write_full_prompt_kv(
        req,
        outputs.past_key_values,
        batch_index=i,
        prompt_len=prompt_len
      )
      # First generated token
      last_idx = prompt_len - 1;
      next_token = outputs.logits[i, last_idx].argmax()

      req.last_token = next_token.view(1, 1)
      req.output_tokens.append(next_token.item())
      req.num_generated += 1



    # ---------------- DECODE ----------------
  @torch.no_grad()
  def decode_step(self):

    active_reqs = [
        r for r in self.scheduler.active
        if not r.finished and r.state is not None
    ]

    if not active_reqs:
      return

    batch_size = len(active_reqs)
    device = self.device

    # --------------------------------------------------------
    # STEP 2a: Allocate locations for new KV tokens
    # --------------------------------------------------------

    new_token_block_ids = []
    new_token_offsets = []
    position_ids_list = []

    for req in active_reqs:

        token_idx = req.state.total_tokens

        if token_idx % self.block_size == 0:
            block_id = self.block_pool.allocate()
            req.state.block_ids.append(block_id)

        block_id = req.state.block_ids[
            token_idx // self.block_size
        ]

        offset = token_idx % self.block_size

        new_token_block_ids.append(block_id)
        new_token_offsets.append(offset)
        position_ids_list.append(token_idx)

    # --------------------------------------------------------
    # STEP 2b: Prepare input tokens and positions
    # --------------------------------------------------------

    last_tokens = torch.cat(
        [req.last_token for req in active_reqs],
        dim=0
    )

 # change for custom rope kernel ------------------------------------------------------------------------------------------------------
    # position_ids = torch.tensor(
    #     [[p] for p in position_ids_list],  # we are changing the position ids to id because we are integrating custom rope kernel
    #     dtype=torch.long,
    #     device=device
    # )

    # V1 expects one position per request: [B]
    position_ids = torch.tensor(
      position_ids_list,
      dtype=torch.long,
      device=device
    )

    # prevent out of range cache access
    if position_ids_list:
      max_position = max(position_ids_list)

      if max_position >= self.rope_cache_len:
        raise RuntimeError(
            f"Rope position {max_position} exceeds max len"
            f"{self.rope_cache_len}"
        )

    # --------------------------------------------------------
    # STEP 2c: Embedding + RoPE
    # --------------------------------------------------------

    hidden_states = self.embed_tokens(last_tokens)

    # cos, sin = self.rotary_emb(   # we no longer need to call cos and sin on every decode step
    #     hidden_states,
    #     position_ids
    # )
# end -------------------------------------------------------------------------------------------------------------------------------------

    # --------------------------------------------------------
    # STEP 2d: Build FlashInfer metadata
    # --------------------------------------------------------

    block_counts = [
        len(req.state.block_ids)
        for req in active_reqs
    ]

    indptr = torch.tensor(
        [0] + list(
            torch.cumsum(
                torch.tensor(block_counts),
                dim=0
            )
        ),
        dtype=torch.int32,
        device=device
    )

    indices = torch.tensor(
        [
            bid
            for req in active_reqs
            for bid in req.state.block_ids
        ],
        dtype=torch.int32,
        device=device
    )

    last_page_len = torch.tensor(
        [
            ((req.state.total_tokens + 1 - 1) % self.block_size) + 1
            for req in active_reqs
        ],
        dtype=torch.int32,
        device=device
    )

    seq_lens = torch.tensor(
        [
            req.state.total_tokens + 1
            for req in active_reqs
        ],
        dtype=torch.int32,
        device=device
    )

    self.flashinfer_wrapper.plan(
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        num_qo_heads=self.num_q_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        page_size=self.block_size,
        pos_encoding_mode="NONE",
        data_type=torch.float16,
    )

    # KV-write indecies - one for each layer
    kv_meta = torch.tensor(
      [new_token_block_ids , new_token_offsets],
      dtype=torch.long,
    ).pin_memory().to(device, non_blocking=True)

    b_ids = kv_meta[0]
    offs = kv_meta[1]

    # --------------------------------------------------------
    # STEP 2e: Decoder layers
    # --------------------------------------------------------

    for layer_idx, layer in enumerate(self.layers):

      residual = hidden_states

      hidden_states = layer.input_layernorm(
        hidden_states
      )

      # ---- QKV projections ----

      q = layer.self_attn.q_proj(hidden_states)
      k = layer.self_attn.k_proj(hidden_states)
      v = layer.self_attn.v_proj(hidden_states)

      q = q.view(
        batch_size,
        self.num_q_heads,
        self.head_dim
      )

      k = k.view(
        batch_size,
        self.num_kv_heads,
        self.head_dim
      )

      v = v.view(
        batch_size,
        self.num_kv_heads,
        self.head_dim
      )
      # making changes for our custom rope cuda kernel ------------------------------------------------------------------------------------
      # ---- RoPE ----
      # q, k = apply_rotary_pos_emb(
      #   q.unsqueeze(2),
      #   k.unsqueeze(2),
      #   cos,
      #   sin
      # )

      # q = q.squeeze(2)
      # k = k.squeeze(2)

      # ---- FUSED CUDA ROPE V1 ----

      self.rope_kernel.fused_rope_(
        q,
        k,
        self.rope_cos_cache,
        self.rope_sin_cache,
        position_ids
      )
      # END -----------------------------------------------------------------------------------------------------
        # ---- KV cache write ----

        # b_ids = torch.tensor(
        #     new_token_block_ids,         #These are identical for all 22 layers, so we do 44 host-to-device copies from Python lists per step instead of one.
        #     device=device
        # )

        # offs = torch.tensor(
        #     new_token_offsets,
        #     device=device
        # )

      self.block_pool.keys[layer_idx][
        b_ids, :, offs, :
      ] = k

      self.block_pool.values[layer_idx][
        b_ids, :, offs, :
      ] = v

      # ---- FlashInfer attention ----

      attn_out = self.flashinfer_wrapper.run(
        q,
        (
          self.block_pool.keys[layer_idx],
          self.block_pool.values[layer_idx]
        )
      )

      attn_out = attn_out.reshape(
        batch_size,
        1,
        self.hidden_size
      )

      attn_out = layer.self_attn.o_proj(
         attn_out
      )

      hidden_states = residual + attn_out

      # ====================================================
      # FUSED MLP: GATE + UP PROJECTION
      # ====================================================

      residual = hidden_states

      hidden_states = layer.post_attention_layernorm(
         hidden_states
      )

      # One larger GEMM instead of two separate GEMMs.
      fused_weight = self.fused_gate_up_weights[layer_idx]
      fused_bias = self.fused_gate_up_biases[layer_idx]

      gate_up = torch.nn.functional.linear(
        hidden_states,
        fused_weight,
        fused_bias
      )

      # Split combined output into gate and up.
      gate, up = gate_up.chunk(
        2,
        dim=-1
      )

      # Preserve the model's original activation function.
      activated = layer.mlp.act_fn(gate)

      # Original elementwise multiplication.
      mlp_output = activated * up

      # Down projection remains unchanged.
      mlp_output = layer.mlp.down_proj(
          mlp_output
      )

      hidden_states = residual + mlp_output

    # --------------------------------------------------------
    # STEP 2f: Final norm + LM head
    # --------------------------------------------------------

    hidden_states = self.final_norm(hidden_states)

    logits = self.lm_head(hidden_states)

    next_tokens = logits[:, -1, :].argmax(dim=-1)

    # Prepare bookkeeping tensors ONCE.
    next_tokens_2d = next_tokens.unsqueeze(1)

    # One GPU-to-CPU transfer for the complete batch,
    # instead of one .item() synchronization per request.
    token_list = next_tokens.detach().cpu().tolist()

    # --------------------------------------------------------
    # STEP 2g: Request bookkeeping
    # --------------------------------------------------------

    eos = self.tokenizer.eos_token_id

    for i, req in enumerate(active_reqs):

        token = token_list[i]

        req.last_token = next_tokens_2d[i:i+1]

        req.output_tokens.append(token)

        req.num_generated += 1

        req.state.total_tokens += 1

        if(
            (not self.ignore_eos and token == eos)
            or req.num_generated >= req.max_new_tokens
        ):
            req.finished = True

    # ---------------- CLEANUP ----------------
  def cleanup(self):

    finished = [
      r for r in self.scheduler.active
      if r.finished
    ]

    if not finished:
      return

    for req in finished:
      for block_id in req.state.block_ids:
        self.block_pool.free(block_id)

    self.scheduler.completed.extend(finished)

    self.scheduler.active = [
      r for r in self.scheduler.active
      if not r.finished
    ]



   # ================= INTERNAL KV WRITERS =================
  def _write_full_prompt_kv(self, req, kv, batch_index, prompt_len):

    for layer_idx, layer_kv in enumerate(kv):

      k = layer_kv[0]
      v = layer_kv[1]
      # k: [batch, heads, seq, dim]
      k_slice = k[batch_index, :, :prompt_len, :]
      v_slice = v[batch_index, :, :prompt_len, :]

      for block_idx , block_id in enumerate(req.state.block_ids):
        start = block_idx * self.block_size
        end = min(start + self.block_size, prompt_len)
        length = end - start

        if length <= 0:
          break

        self.block_pool.keys[
            layer_idx, block_id, : , :length, :
        ] = k_slice[:, start:end, :]

        self.block_pool.values[
            layer_idx, block_id, : , :length, :
        ] = v_slice[:, start:end, :]

  def _write_single_token_kv(self, req, kv, batch_index):
    token_idx = req.state.total_tokens
    block_id = req.state.block_ids[token_idx // self.block_size]
    offset = token_idx % self.block_size
    for layer_idx, layer_kv in enumerate(kv):
      k = layer_kv[0]
      v = layer_kv[1]

      self.block_pool.keys[
          layer_idx, block_id, :, offset, :
      ] = k[batch_index, :, -1, :]
      self.block_pool.values[
          layer_idx, block_id, :, offset, :
      ] = v[batch_index, :, -1, :]
      # k: [batch, heads, 1, dim]



  def _gather_kv(self, req):
    past = []

    for layer_idx in range(self.num_layers):
      k_blocks = []
      v_blocks = []

      for block_id in req.state.block_ids:
        k_blocks.append(
          self.block_pool.keys[layer_idx, block_id]
        )
        v_blocks.append(
          self.block_pool.values[layer_idx, block_id]
        )

      k_cat = torch.cat(k_blocks, dim=1)
      v_cat = torch.cat(v_blocks, dim=1)

      k_cat = k_cat[:, :req.state.total_tokens, :]
      v_cat = v_cat[:, :req.state.total_tokens, :]

      past.append((
        k_cat.unsqueeze(0),
        v_cat.unsqueeze(0)
      ))

    return tuple(past)
