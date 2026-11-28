
import time
import torch

# ============================================================
# PROFILER STATE
# ============================================================

profile_events = {}
profile_cpu_stats = {}
profile_steps = 0


def reset_profiler():
    global profile_events, profile_cpu_stats, profile_steps

    profile_events = {}
    profile_cpu_stats = {}
    profile_steps = 0


def start_event(stream):
    event = torch.cuda.Event(enable_timing=True)
    event.record(stream)
    return event


def end_event(name, start, stream):
    end = torch.cuda.Event(enable_timing=True)
    end.record(stream)

    profile_events.setdefault(name, []).append((start, end))


def add_cpu_time(name, elapsed):
    profile_cpu_stats[name] = (
        profile_cpu_stats.get(name, 0.0) + elapsed
    )


# ============================================================
# INSTRUMENTED DECODE STEP
# ============================================================

@torch.no_grad()
def instrumented_decode_step_v2(self):

    global profile_steps

    active_reqs = [
        r for r in self.scheduler.active
        if not r.finished and r.state is not None
    ]

    if not active_reqs:
        return

    batch_size = len(active_reqs)
    device = self.device
    profile_stream = torch.cuda.current_stream(device)

    # --------------------------------------------------------
    # GPU timeline start
    # --------------------------------------------------------

    total_gpu_start = start_event(profile_stream)

    # --------------------------------------------------------
    # 1. METADATA CONSTRUCTION
    # --------------------------------------------------------

    cpu_start = time.perf_counter()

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

    # Avoid per-request .item() synchronization.
    last_tokens = torch.cat(
        [req.last_token for req in active_reqs],
        dim=0
    )

    # Changes made to implement the and profile the custom rope cuda kernel =====================================================
    # position_ids = torch.tensor(
    #     [[p] for p in position_ids_list],
    #     dtype=torch.long,
    #     device=device
    # )
    if position_ids_list:
      max_position = max(position_ids_list)

      if max_position >= self.rope_cos_cache.shape[0]:
        raise RuntimeError(
          f"RoPE position {max_position} exceeds cache length "
          f"{self.rope_cos_cache.shape[0]}"
        )

    position_ids = torch.tensor(
      position_ids_list,
      dtype=torch.long,
      device=device
    )

    #End ======================================================================================================

    block_counts = [
        len(req.state.block_ids)
        for req in active_reqs
    ]

    # Build indptr using ordinary Python integers.
    indptr_list = [0]

    for count in block_counts:
        indptr_list.append(indptr_list[-1] + count)

    indices_list = [
        bid
        for req in active_reqs
        for bid in req.state.block_ids
    ]

    last_page_len_list = [
        (req.state.total_tokens % self.block_size) + 1
        for req in active_reqs
    ]

    indptr = torch.tensor(
        indptr_list,
        dtype=torch.int32,
        device=device
    )

    indices = torch.tensor(
        indices_list,
        dtype=torch.int32,
        device=device
    )

    last_page_len = torch.tensor(
        last_page_len_list,
        dtype=torch.int32,
        device=device
    )

    add_cpu_time(
        "metadata_build_host",
        time.perf_counter() - cpu_start
    )

    # --------------------------------------------------------
    # 2. FLASHINFER PLAN
    # --------------------------------------------------------

    plan_cpu_start = time.perf_counter()

    plan_gpu_start = start_event(profile_stream)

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

    end_event("flashinfer_plan", plan_gpu_start, profile_stream)

    add_cpu_time(
        "flashinfer_plan_host",
        time.perf_counter() - plan_cpu_start
    )

    # --------------------------------------------------------
    # 3. EMBEDDING + ROPE COS/SIN
    # --------------------------------------------------------
# changes made for custom rope cuda kernel we are commenting out cos/sin ================================================================
    event = start_event(profile_stream)

    hidden_states = self.embed_tokens(last_tokens)

    # cos, sin = self.rotary_emb(
    #     hidden_states,
    #     position_ids
    # )

    end_event("embed_rope", event, profile_stream)
# END ======================================================================================================================================
    # Prepare KV write indices.
    new_token_block_ids_t = torch.tensor(
        new_token_block_ids,
        dtype=torch.long,
        device=device
    )

    new_token_offsets_t = torch.tensor(
        new_token_offsets,
        dtype=torch.long,
        device=device
    )

    # ========================================================
    # TRANSFORMER LAYERS
    # ========================================================

    for layer_idx, layer in enumerate(self.layers):

        # ----------------------------------------------------
        # INPUT LAYER NORM
        # ----------------------------------------------------

        residual = hidden_states

        hidden_states = layer.input_layernorm(hidden_states)

        # ----------------------------------------------------
        # Q PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        q = layer.self_attn.q_proj(hidden_states)

        end_event("q_proj", event, profile_stream)

        # ----------------------------------------------------
        # K PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        k = layer.self_attn.k_proj(hidden_states)

        end_event("k_proj", event, profile_stream)

        # ----------------------------------------------------
        # V PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        v = layer.self_attn.v_proj(hidden_states)

        end_event("v_proj", event, profile_stream)

        # ----------------------------------------------------
        # RESHAPE + ROTARY APPLICATION
        # ----------------------------------------------------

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
# Changes made for custom rope cuda kernel =================================================================
        # event = start_event(profile_stream)

        # q, k = apply_rotary_pos_emb(
        #     q.unsqueeze(2),
        #     k.unsqueeze(2),
        #     cos,
        #     sin
        # )

        # q = q.squeeze(2)
        # k = k.squeeze(2)

        # end_event("rope_apply", event, profile_stream)

        # custom fused cuda RoPE v1
        event = start_event(profile_stream)

        self.rope_kernel.fused_rope_(
          q,
          k,
          self.rope_cos_cache,
          self.rope_sin_cache,
          position_ids
        )
        end_event("custom_rope_v1", event, profile_stream)
# END  =======================================================================================================

        # ----------------------------------------------------
        # KV CACHE WRITE
        # ----------------------------------------------------

        event = start_event(profile_stream)

        self.block_pool.keys[
            layer_idx,
            new_token_block_ids_t,
            :,
            new_token_offsets_t,
            :
        ] = k

        self.block_pool.values[
            layer_idx,
            new_token_block_ids_t,
            :,
            new_token_offsets_t,
            :
        ] = v

        end_event("kv_write", event, profile_stream)

        # ----------------------------------------------------
        # FLASHINFER ATTENTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        attn_out = self.flashinfer_wrapper.run(
            q,
            (
                self.block_pool.keys[layer_idx],
                self.block_pool.values[layer_idx]
            )
        )

        end_event("attention", event, profile_stream)

        # ----------------------------------------------------
        # OUTPUT PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        attn_out = attn_out.reshape(
            batch_size,
            1,
            self.hidden_size
        )

        attn_out = layer.self_attn.o_proj(attn_out)

        end_event("o_proj", event, profile_stream)

        hidden_states = residual + attn_out

        # ----------------------------------------------------
        # POST ATTENTION LAYER NORM
        # ----------------------------------------------------

        residual = hidden_states

        event = start_event(profile_stream)

        hidden_states = layer.post_attention_layernorm(
            hidden_states
        )

        end_event("mlp_layernorm", event, profile_stream)

        # ----------------------------------------------------
        # MLP GATE PROJECTION
        # ----------------------------------------------------

        # event = start_event(profile_stream)

        # gate = layer.mlp.gate_proj(hidden_states)

        # end_event("mlp_gate_proj", event, profile_stream)

        # # ----------------------------------------------------
        # # MLP UP PROJECTION
        # # ----------------------------------------------------

        # event = start_event(profile_stream)

        # up = layer.mlp.up_proj(hidden_states)

        # end_event("mlp_up_proj", event, profile_stream)


        # ----------------------------------------------------
        # FUSED GATE + UP PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        gate_up = torch.nn.functional.linear(
          hidden_states,
          self.fused_gate_up_weights[layer_idx]
        )

        end_event("mlp_gate_up_proj", event, profile_stream)

        gate, up = gate_up.chunk(2, dim=-1)

        # ----------------------------------------------------
        # SILU ACTIVATION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        gate = layer.mlp.act_fn(gate)

        end_event("mlp_activation", event, profile_stream)

        # ----------------------------------------------------
        # ELEMENTWISE MULTIPLICATION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        hidden_states = gate * up

        end_event("mlp_mul", event, profile_stream)

        # ----------------------------------------------------
        # MLP DOWN PROJECTION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        hidden_states = layer.mlp.down_proj(hidden_states)

        end_event("mlp_down_proj", event, profile_stream)

        # ----------------------------------------------------
        # RESIDUAL ADDITION
        # ----------------------------------------------------

        event = start_event(profile_stream)

        hidden_states = residual + hidden_states

        end_event("mlp_residual", event, profile_stream)

    # ========================================================
    # FINAL HEAD
    # ========================================================

    event = start_event(profile_stream)

    hidden_states = self.final_norm(hidden_states)

    logits = self.lm_head(hidden_states)

    next_tokens = logits[:, -1, :].argmax(dim=-1)

    end_event("final_head", event, profile_stream)

    # End GPU timeline before CPU bookkeeping.
    end_event("decode_gpu_timeline", total_gpu_start, profile_stream)

    # ========================================================
    # BOOKKEEPING
    # ========================================================

    bookkeeping_start = time.perf_counter()

    # One batch-level device-to-host transfer instead of
    # one .item() synchronization for every request.
    token_list = next_tokens.detach().cpu().tolist()

    next_tokens_2d = next_tokens.view(batch_size, 1)

    for i, req in enumerate(active_reqs):

        token = token_list[i]

        req.last_token = next_tokens_2d[i:i+1].view(1, 1)

        req.output_tokens.append(token)

        req.num_generated += 1

        req.state.total_tokens += 1

        if (
            token == self.tokenizer.eos_token_id
            or req.num_generated >= req.max_new_tokens
        ):
            req.finished = True

    add_cpu_time(
        "bookkeeping_host",
        time.perf_counter() - bookkeeping_start
    )

    profile_steps += 1


# ============================================================
# PRINT PROFILER RESULTS
# ============================================================

def print_profile_summary_v2():

    if profile_steps == 0:
        print("No profiling data recorded.")
        return

    # Synchronize ONCE, after all profiling events have been
    # recorded. This is not done inside decode_step.
    torch.cuda.synchronize()

    print(
        f"\n===== DECODE GPU PROFILE "
        f"({profile_steps} steps) ====="
    )

    gpu_total = 0.0

    for name, events in profile_events.items():

        total_ms = sum(
            start.elapsed_time(end)
            for start, end in events
        )

        ms_per_step = total_ms / profile_steps

        if name != "decode_gpu_timeline":
          gpu_total += total_ms

        print(
            f"{name:24s}: "
            f"{ms_per_step:9.3f} ms/step"
        )

    print("-" * 55)

    print(
        f"{'SUM OF GPU PHASES':24s}: "
        f"{(gpu_total / profile_steps):9.3f} ms/step"
    )

    print(
        f"\n===== CPU HOST TIMINGS "
        f"({profile_steps} steps) ====="
    )

    for name, total_seconds in profile_cpu_stats.items():

        ms_per_step = (
            total_seconds / profile_steps
        ) * 1000

        print(
            f"{name:24s}: "
            f"{ms_per_step:9.3f} ms/step"
        )

