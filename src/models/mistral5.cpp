#include "models.h"

#include <algorithm>
#include <cmath>
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

//
// Mistral 5 (NemoChonk) text model:
//   - Wide residual streams (num_residuals = 3, max_forget = 0.1)
//   - Hybrid decoder blocks:
//       * Mixer: Gated DeltaProduct (GDP, Householder P=3) OR NoPE Sparse MQA + DSA Lightning Indexer
//       * FFN:   Dense Clamped ReLU^2, Latent Shortcut MoE (routed reads pre-mixer stream, shared reads post-mixer),
//                or none (mixer-only block)
//

void llama_model_mistral5::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // Indexer LayerNorm uses dsa.norm_eps (default 1e-6)
    hparams.f_norm_eps = 1e-6f;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps, false);

    // GDP linear attention parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    hparams.gdp_n_householder     = 3;
    hparams.gdp_decay_lower_bound = -INFINITY;
    ml.get_key(LLM_KV_GDP_HOUSEHOLDER_COUNT, hparams.gdp_n_householder, false);
    ml.get_key(LLM_KV_GDP_DECAY_LOWER_BOUND, hparams.gdp_decay_lower_bound, false);

    // Wide residual stream parameters
    hparams.wide_res_n_streams  = 3;
    hparams.wide_res_max_forget = 0.1f;
    ml.get_key(LLM_KV_WIDE_RESIDUAL_STREAM_COUNT, hparams.wide_res_n_streams,  false);
    ml.get_key(LLM_KV_WIDE_RESIDUAL_MAX_FORGET,   hparams.wide_res_max_forget, false);

    // Clamped ReLU^2 activation clamp scale
    hparams.relu_sqr_clamp = 16.0f;
    ml.get_key(LLM_KV_ACTIVATION_RELU_SQR_CLAMP, hparams.relu_sqr_clamp, false);

    // n_head_kv == 0 marks a GDP (recurrent) block; n_head_kv > 0 marks a Sparse MQA block
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
    }

    // MoE parameters (n_ff_exp_arr[i] > 0 marks a shortcut MoE block)
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,              hparams.n_expert_latent, false);
    ml.get_key(LLM_KV_EXPERT_BIAS_IN_LOGITS,             hparams.expert_bias_in_logits, false);

    // DSA lightning indexer parameters
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k, false);
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false)) {
        for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
            hparams.is_indexer_full_impl[i] = !hparams.is_recr(i) ? 1 : 0;
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_95B_A7B;   break;
        case 52: type = LLM_TYPE_422B_A24B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_mistral5::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_streams     = hparams.wide_res_n_streams;
    const int64_t n_embd_latent = hparams.n_expert_latent > 0 ? hparams.n_expert_latent : n_embd;

    const int64_t gdp_h     = hparams.ssm_dt_rank;
    const int64_t gdp_d_k   = hparams.ssm_d_state;
    const int64_t gdp_d_v   = gdp_h > 0 ? hparams.ssm_d_inner / gdp_h : 0;
    const int64_t gdp_p     = hparams.gdp_n_householder;
    const int64_t gdp_q_dim = gdp_h * gdp_d_k;
    const int64_t gdp_k_dim = gdp_h * gdp_p * gdp_d_k;
    const int64_t gdp_v_dim = gdp_h * gdp_p * gdp_d_v;
    const int64_t gdp_conv_dim = gdp_q_dim + gdp_k_dim + gdp_v_dim;
    const int64_t gdp_d_conv   = hparams.ssm_d_conv;

    tok_embd         = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,       "weight"), {n_embd, n_vocab}, 0);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd},          0);
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab}, 0);
    wide_res_readout = create_tensor(tn(LLM_TENSOR_WIDE_RES_READOUT, "weight"), {n_streams},       0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm               = create_tensor(tn(LLM_TENSOR_ATTN_NORM,               "weight", i), {n_embd},    0);
        layer.attn_wide_res_read      = create_tensor(tn(LLM_TENSOR_ATTN_WIDE_RES_READ,      "weight", i), {n_streams}, 0);
        layer.attn_wide_res_write     = create_tensor(tn(LLM_TENSOR_ATTN_WIDE_RES_WRITE,     "weight", i), {n_streams}, 0);
        layer.attn_wide_res_retention = create_tensor(tn(LLM_TENSOR_ATTN_WIDE_RES_RETENTION, "weight", i), {n_streams}, 0);

        if (hparams.is_recr(i)) {
            // Gated DeltaProduct (GDP) linear attention mixer
            layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), {n_embd, gdp_q_dim}, 0);
            layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), {n_embd, gdp_k_dim}, 0);
            layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), {n_embd, gdp_v_dim}, 0);
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", i), {n_embd, gdp_h * gdp_d_v}, 0);
            layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,   "weight", i), {n_embd, gdp_h}, 0);
            layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,    "weight", i), {n_embd, gdp_h * gdp_p}, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", i), {gdp_d_conv, gdp_conv_dim}, 0);
            layer.ssm_a     = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,          i), {gdp_h}, 0);
            layer.ssm_dt    = create_tensor(tn(LLM_TENSOR_SSM_DT,      "bias",   i), {gdp_h}, 0);
            layer.ssm_norm  = create_tensor(tn(LLM_TENSOR_SSM_NORM,    "weight", i), {gdp_h * gdp_d_v}, 0);
            layer.ssm_out   = create_tensor(tn(LLM_TENSOR_SSM_OUT,     "weight", i), {gdp_h * gdp_d_v, n_embd}, 0);
        } else {
            // Sparse MQA + DSA Lightning Indexer mixer
            const int64_t n_head_i    = hparams.n_head(i);
            const int64_t n_head_kv_i = hparams.n_head_kv(i);
            const int64_t d_k         = hparams.n_embd_head_k(i);
            const int64_t d_v         = hparams.n_embd_head_v(i);

            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_head_i * d_k},    0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_head_kv_i * d_k}, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_head_kv_i * d_v}, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head_i * d_v, n_embd},    0);

            if (hparams.indexer_top_k > 0 && hparams.is_indexer_full(i)) {
                const int64_t n_idx_head = hparams.indexer_n_head;
                const int64_t n_idx_dim  = hparams.indexer_head_size;

                layer.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
                layer.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, n_idx_head * n_idx_dim}, 0);
                layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, n_idx_dim}, 0);
                layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {n_idx_dim}, 0);
                layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {n_idx_dim}, 0);
                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
            }
        }

        const int64_t n_ff_i     = hparams.n_ff(i);
        const int64_t n_ff_exp_i = hparams.n_ff_exp(i);

        if (n_ff_i > 0) {
            // Dense Clamped ReLU^2 FFN block ('-')
            layer.ffn_norm               = create_tensor(tn(LLM_TENSOR_FFN_NORM,               "weight", i), {n_embd},    0);
            layer.ffn_wide_res_read      = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_READ,      "weight", i), {n_streams}, 0);
            layer.ffn_wide_res_write     = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_WRITE,     "weight", i), {n_streams}, 0);
            layer.ffn_wide_res_retention = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_RETENTION, "weight", i), {n_streams}, 0);

            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_i}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_i, n_embd}, 0);
        } else if (n_ff_exp_i > 0) {
            // Latent Shortcut MoE block ('E')
            const int64_t n_ff_shexp = hparams.n_ff_shexp > 0
                ? hparams.n_ff_shexp
                : n_ff_exp_i * std::max<uint32_t>(1, hparams.n_expert_shared);

            layer.ffn_norm               = create_tensor(tn(LLM_TENSOR_FFN_NORM,               "weight", i), {n_embd},    0);
            layer.ffn_wide_res_read      = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_READ,      "weight", i), {n_streams}, 0);
            layer.ffn_wide_res_write     = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_WRITE,     "weight", i), {n_streams}, 0);
            layer.ffn_wide_res_retention = create_tensor(tn(LLM_TENSOR_FFN_WIDE_RES_RETENTION, "weight", i), {n_streams}, 0);

            layer.ffn_shortcut_norm          = create_tensor(tn(LLM_TENSOR_FFN_SHORTCUT_NORM,          "weight", i), {n_embd},    0);
            layer.ffn_shortcut_wide_res_read = create_tensor(tn(LLM_TENSOR_FFN_SHORTCUT_WIDE_RES_READ, "weight", i), {n_streams}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);

            layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, n_embd_latent}, 0);
            layer.ffn_routed_norm = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM, "weight", i), {n_embd_latent}, TENSOR_NOT_REQUIRED);
            layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_embd_latent, n_embd}, 0);

            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd_latent, n_ff_exp_i, n_expert}, 0);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp_i, n_embd_latent, n_expert}, 0);

            layer.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,    "weight", i), {n_embd, n_ff_shexp}, 0);
            layer.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,  "weight", i), {n_ff_shexp, n_embd}, 0);
        }
        // else: mixer-only block (no FFN)
    }
}

std::unique_ptr<llm_graph_context> llama_model_mistral5::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

//
// Wide residual stream helpers
// Layout of `streams`: [n_embd, n_tokens, n_streams]
//

ggml_tensor * llama_model_mistral5::graph::wide_read(
        ggml_tensor * streams, ggml_tensor * read_logit, ggml_tensor * norm_w, int il) {
    const int64_t n_streams = hparams.wide_res_n_streams;

    // alpha = sigmoid(read_logit)  (independent sigmoids, no softmax, no 2x factor)
    ggml_tensor * alpha = ggml_sigmoid(ctx0, read_logit);
    ggml_tensor * weighted = ggml_mul(ctx0, streams, ggml_reshape_3d(ctx0, alpha, 1, 1, n_streams));

    // Sum contiguous [n_embd, n_tokens] slices across streams
    ggml_tensor * h = ggml_view_2d(ctx0, weighted, n_embd, n_tokens, weighted->nb[1], 0);
    for (int64_t s = 1; s < n_streams; ++s) {
        ggml_tensor * slice = ggml_view_2d(ctx0, weighted, n_embd, n_tokens, weighted->nb[1], s * weighted->nb[2]);
        h = ggml_add(ctx0, h, slice);
    }

    if (norm_w != nullptr) {
        h = build_norm(h, norm_w, nullptr, LLM_NORM_RMS, il);
    }
    return h;
}

ggml_tensor * llama_model_mistral5::graph::wide_write(
        ggml_tensor * streams, ggml_tensor * update,
        ggml_tensor * write_logit, ggml_tensor * retention_logit, int il) {
    const int64_t n_streams  = hparams.wide_res_n_streams;
    const float   max_forget = hparams.wide_res_max_forget;

    // w[s]     = 2.0 * sigmoid(write_logit[s])
    // gamma[s] = 1.0 - max_forget * sigmoid(-retention_logit[s])
    ggml_tensor * w     = ggml_scale(ctx0, ggml_sigmoid(ctx0, write_logit), 2.0f);
    ggml_tensor * gamma = ggml_scale_bias(ctx0,
            ggml_sigmoid(ctx0, ggml_scale(ctx0, retention_logit, -1.0f)),
            -max_forget, 1.0f);

    ggml_tensor * x_scaled = ggml_mul(ctx0, streams, ggml_reshape_3d(ctx0, gamma, 1, 1, n_streams));
    ggml_tensor * u_rep    = ggml_repeat_4d(ctx0, update, n_embd, n_tokens, n_streams, 1);
    ggml_tensor * u_scaled = ggml_mul(ctx0, u_rep, ggml_reshape_3d(ctx0, w, 1, 1, n_streams));

    ggml_tensor * out = ggml_add(ctx0, x_scaled, u_scaled);
    cb(out, "wide_res_write", il);
    return out;
}

//
// Dense / shared Clamped ReLU^2 FFN: down(relu(c * tanh(up(x) / c))^2)
//

ggml_tensor * llama_model_mistral5::graph::build_clamped_relu2_ffn(
        ggml_tensor * cur, ggml_tensor * up_w, ggml_tensor * down_w, int il) {
    ggml_tensor * u = build_lora_mm(up_w, cur);
    if (hparams.relu_sqr_clamp > 0.0f) {
        const float c = hparams.relu_sqr_clamp;
        u = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, u, 1.0f / c)), c);
    }
    u = ggml_sqr(ctx0, ggml_relu(ctx0, u));
    ggml_tensor * out = build_lora_mm(down_w, u);
    cb(out, "clamped_relu2_ffn_out", il);
    return out;
}

//
// Gated DeltaProduct (GDP) linear attention mixer
//

ggml_tensor * llama_model_mistral5::graph::build_gdp_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_rs * inp_rs,
        int64_t n_seq_tokens, int64_t n_seqs, int il) {
    const auto * mctx_cur = inp_rs->mctx;

    const int64_t H   = hparams.ssm_dt_rank;
    const int64_t D_k = hparams.ssm_d_state;       // 128
    const int64_t D_v = hparams.ssm_d_inner / H;   // 64
    const int64_t P   = hparams.gdp_n_householder; // 3

    const int64_t q_dim = H * D_k;
    const int64_t k_dim = H * P * D_k;
    const int64_t v_dim = H * P * D_v;
    const int64_t conv_channels = q_dim + k_dim + v_dim;

    GGML_ASSERT(H == hparams.ssm_n_group);
    GGML_ASSERT(D_k >= D_v);

    // Input projections
    ggml_tensor * q_proj = build_lora_mm(layer.wq, cur); // [q_dim, n_tokens]
    ggml_tensor * k_proj = build_lora_mm(layer.wk, cur); // [k_dim, n_tokens]
    ggml_tensor * v_proj = build_lora_mm(layer.wv, cur); // [v_dim, n_tokens]

    ggml_tensor * qkv_mixed = ggml_concat(ctx0, ggml_concat(ctx0, q_proj, k_proj, 0), v_proj, 0);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, conv_channels, n_seq_tokens, n_seqs);

    // Causal depthwise conv1d + SiLU over concatenated [Q, K, V]
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    const int64_t conv_kernel_size = layer.ssm_conv1d->ne[0];
    ggml_tensor * conv_input = build_conv_state(inp_rs, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);
    ggml_tensor * conv_out   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, layer.ssm_conv1d));
    cb(conv_out, "gdp_conv_silu", il);

    const size_t nb1_qkv = ggml_row_size(conv_out->type, conv_channels);

    // Split Q [D_k, 1, H, T*B], K [D_k, P, H, T*B], V [D_v, P, H, T*B]
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_out, D_k, 1, H, n_tokens,
            ggml_row_size(conv_out->type, D_k),
            ggml_row_size(conv_out->type, D_k),
            nb1_qkv,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_out, D_k, P, H, n_tokens,
            ggml_row_size(conv_out->type, D_k),
            ggml_row_size(conv_out->type, D_k * P),
            nb1_qkv,
            ggml_row_size(conv_out->type, q_dim));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_out, D_v, P, H, n_tokens,
            ggml_row_size(conv_out->type, D_v),
            ggml_row_size(conv_out->type, D_v * P),
            nb1_qkv,
            ggml_row_size(conv_out->type, q_dim + k_dim));

    // L2 normalization on Q and K (eps = 1e-6); ggml_gated_delta_net_ext already applies 1/sqrt(D_k)
    q_conv = build_gdn_l2_norm(ctx0, ggml_cont(ctx0, q_conv), 1e-6f);
    k_conv = build_gdn_l2_norm(ctx0, ggml_cont(ctx0, k_conv), 1e-6f);

    // Zero-pad V from D_v (64) to D_k (128) along dim 0
    v_conv = ggml_cont(ctx0, v_conv);
    if (D_k > D_v) {
        v_conv = ggml_pad(ctx0, v_conv, (int) (D_k - D_v), 0, 0, 0);
    }

    // Log-decay: g = -exp(A_log) * softplus(a + dt_bias), optionally clamped from below
    // layer.ssm_a holds -exp(A_log) folded at conversion time
    ggml_tensor * alpha = build_lora_mm(layer.ssm_alpha, cur); // [H, n_tokens]
    ggml_tensor * g = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, layer.ssm_dt)), layer.ssm_a);
    if (hparams.gdp_decay_lower_bound > -INFINITY) {
        g = ggml_clamp(ctx0, g, hparams.gdp_decay_lower_bound, INFINITY);
    }
    cb(g, "gdp_g", il);

    // Beta: sigmoid(w_beta(x)) -> [P, H, n_tokens]
    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, cur));
    cb(beta, "gdp_beta", il);

    // Interleave P Householder steps into the token dimension: [dim, P, H, T*B] -> [dim, H, P*T, B]
    // Permuting (0, 2, 1, 3) gives [dim, H, P, T*B] where P is inner to T*B = T + B*T,
    // so reshaping to [dim, H, P*T, B] places steps (p=0..P-1) for token t consecutively.
    ggml_tensor * q_rep = ggml_repeat_4d(ctx0, q_conv, D_k, P, H, n_tokens);
    ggml_tensor * q_3   = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, q_rep,  0, 2, 1, 3)), D_k, H, P * n_seq_tokens, n_seqs);
    ggml_tensor * k_3   = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, k_conv, 0, 2, 1, 3)), D_k, H, P * n_seq_tokens, n_seqs);
    ggml_tensor * v_3   = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, v_conv, 0, 2, 1, 3)), D_k, H, P * n_seq_tokens, n_seqs);

    // Decay applies only on Householder step p=0; steps p=1..P-1 have log-decay = 0
    ggml_tensor * g_pad = ggml_pad(ctx0, ggml_reshape_4d(ctx0, g, 1, 1, H, n_tokens), 0, (int) (P - 1), 0, 0);
    ggml_tensor * g_3   = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, g_pad,  0, 2, 1, 3)), 1,   H, P * n_seq_tokens, n_seqs);

    ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, beta, 1, P, H, n_tokens);
    ggml_tensor * b_3   = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, b_4d,   0, 2, 1, 3)), 1,   H, P * n_seq_tokens, n_seqs);

    // Load recurrent state [D_k, D_k, H, n_seqs] and run gated delta net
    ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, D_k, D_k, H, n_seqs);

    ggml_tensor * output = build_recurrent_attn(inp_rs, ssm_states_all, q_3, k_3, v_3, g_3, b_3, state, il);
    // output is [D_k, H, P*T, B] -> [D_k, H, P, T*B], keep dim0 = 0..D_v-1 and step p = P - 1
    ggml_tensor * output_4d = ggml_reshape_4d(ctx0, output, D_k, H, P, n_tokens);
    ggml_tensor * out_v = ggml_cont(ctx0, ggml_view_3d(ctx0, output_4d,
            D_v, H, n_tokens,
            output_4d->nb[1],
            output_4d->nb[3],
            (P - 1) * output_4d->nb[2]));
    cb(out_v, "gdp_attn_out", il);

    // Mamba2 Gated Group-RMSNorm (norm_before_gate = False): RMSNorm_per_head(out_v * silu(z)) * o_norm.weight
    ggml_tensor * z = ggml_reshape_3d(ctx0, build_lora_mm(layer.wqkv_gate, cur), D_v, H, n_tokens);
    ggml_tensor * u = ggml_mul(ctx0, out_v, ggml_silu(ctx0, z));
    u = ggml_rms_norm(ctx0, u, hparams.f_norm_rms_eps);
    u = ggml_mul(ctx0, ggml_reshape_2d(ctx0, u, H * D_v, n_tokens), layer.ssm_norm);

    ggml_tensor * out = build_lora_mm(layer.ssm_out, u);
    cb(out, "gdp_out", il);
    return out;
}

//
// NoPE Sparse MQA + DSA Lightning Indexer mixer
//

ggml_tensor * llama_model_mistral5::graph::build_dsa_mqa_layer(
        ggml_tensor * cur, const llama_layer & layer,
        const llama_kv_cache_context * mctx_idx, llm_graph_input_attn_kv * inp_attn, int il) {
    const auto * mctx_attn = inp_attn->mctx;

    const int64_t n_head_i    = hparams.n_head(il);
    const int64_t n_head_kv_i = hparams.n_head_kv(il);
    const int64_t d_k         = hparams.n_embd_head_k(il);
    const int64_t d_v         = hparams.n_embd_head_v(il);
    const float   kq_scale    = 1.0f / sqrtf(float(d_k));

    ggml_tensor * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), d_k, n_head_i,    n_tokens);
    ggml_tensor * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), d_k, n_head_kv_i, n_tokens);
    ggml_tensor * V = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), d_v, n_head_kv_i, n_tokens);

    ggml_tensor * sel = inp_attn->self_attn_mask.raw;
    int64_t n_sel = 0;

    if (hparams.indexer_top_k > 0 && hparams.is_indexer_full(il) && layer.indexer_attn_q_b) {
        GGML_ASSERT(mctx_idx != nullptr);

        const int64_t n_idx_head = hparams.indexer_n_head;
        const int64_t n_idx_dim  = hparams.indexer_head_size;

        // Indexer Q input LayerNorm (eps = dsa.norm_eps = 1e-6 via hparams.f_norm_eps)
        ggml_tensor * q_in = build_norm(cur, layer.indexer_q_norm, layer.indexer_q_norm_b, LLM_NORM, il);
        cb(q_in, "indexer_q_norm", il);

        ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, q_in);
        iq = ggml_reshape_3d(ctx0, iq, n_idx_dim, n_idx_head, n_tokens);

        ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
        ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
        ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1, n_tokens);
        cb(ik, "indexer_k", il);

        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs(), il));

        ggml_tensor * iw = build_lora_mm(layer.indexer_proj, cur);
        iw = ggml_scale(ctx0, iw, 1.0f / sqrtf(float(n_idx_dim * n_idx_head)));

        ik = mctx_idx->get_k(ctx0, il);

        const int64_t n_stream = ik->ne[3];
        iq = ggml_view_4d(ctx0, iq, n_idx_dim, n_idx_head, n_tokens / n_stream, n_stream,
                iq->nb[1], iq->nb[2], iq->nb[3] / n_stream, 0);
        iw = ggml_view_4d(ctx0, iw, n_idx_head, n_tokens / n_stream, 1, n_stream,
                iw->nb[1], iw->nb[2] / n_stream, iw->nb[2] / n_stream, 0);

        ggml_tensor * kq_mask_lid = inp_attn->self_attn_mask.raw;
        if (kq_mask_lid->type != GGML_TYPE_F16) {
            kq_mask_lid = ggml_cast(ctx0, kq_mask_lid, GGML_TYPE_F16);
        }

        ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, kq_mask_lid);
        cb(score, "indexer_score", il);

        const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
        ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
        cb(top_k, "indexer_top_k", il);

        sel = build_top_k_mask(inp_attn->self_attn_mask.raw, top_k, il);
        cb(sel, "kq_mask_dsa", il);
        n_sel = std::min<int64_t>(mctx_attn->get_n_kv(), hparams.indexer_top_k);
    }

    ggml_build_forward_expand(gf, Q);
    ggml_build_forward_expand(gf, V);
    ggml_build_forward_expand(gf, K);
    ggml_build_forward_expand(gf, mctx_attn->cpy_k(ctx0, K, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_attn->cpy_v(ctx0, V, inp_attn->get_v_idxs(), il));

    ggml_tensor * k = mctx_attn->get_k(ctx0, il);
    ggml_tensor * v = mctx_attn->get_v(ctx0, il);

    ggml_tensor * out = build_attn_mha(Q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       n_sel, kq_scale, il,
                                       mctx_attn->get_k_scale(il), mctx_attn->get_v_scale(il));
    cb(out, "kqv_out", il);

    out = build_lora_mm(layer.wo, out);
    cb(out, "attn_out", il);
    return out;
}

//
// Latent Shortcut MoE:
//   - Routed experts read `x_sc` (from pre-mixer wide residual stream)
//   - Shared expert reads `x_ffn` (from post-mixer wide residual stream)
//

ggml_tensor * llama_model_mistral5::graph::build_shortcut_moe(
        ggml_tensor * x_sc, ggml_tensor * x_ffn, const llama_layer & layer, int il) {
    // Router logits from pre-mixer shortcut representation
    ggml_tensor * router_logits = build_lora_mm(layer.ffn_gate_inp, x_sc);
    cb(router_logits, "ffn_moe_logits", il);

    // Down-project to latent dimension
    ggml_tensor * z_in = build_lora_mm(layer.ffn_routed_down, x_sc);
    cb(z_in, "ffn_routed_down", il);

    ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
    ggml_tensor * selected_experts = nullptr;

    if (hparams.expert_bias_in_logits && exp_probs_b != nullptr) {
        // Flash 422B ("logit" bias space): top-k on (logits + bias), weights from unbiased sigmoid(logits)
        ggml_tensor * biased_logits = ggml_add(ctx0, router_logits, exp_probs_b);
        selected_experts = ggml_argsort_top_k(ctx0, biased_logits, n_expert_used);
        exp_probs_b = nullptr;
    }

    ggml_tensor * z_out = build_moe_ffn(
            z_in,
            /* gate_inp */        nullptr,
            /* up_exps */         layer.ffn_up_exps,
            /* gate_exps */       nullptr,
            /* down_exps */       layer.ffn_down_exps,
            /* exp_probs_b */     exp_probs_b,
            /* n_expert */        n_expert,
            /* n_expert_used */   n_expert_used,
            /* type_op */         LLM_FFN_RELU_SQR,
            /* norm_w */           hparams.expert_weights_norm,
            /* w_scale */          hparams.expert_weights_scale,
            /* gating_op */        (llama_expert_gating_func_type) hparams.expert_gating_func,
            /* il */              il,
            /* probs_in */        router_logits,
            /* gate_up_exps */    nullptr,
            /* selected_experts */ selected_experts);

    if (layer.ffn_routed_norm != nullptr) {
        z_out = build_norm(z_out, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    }

    ggml_tensor * u_routed = build_lora_mm(layer.ffn_routed_up, z_out);
    cb(u_routed, "ffn_routed_out", il);

    // Shared expert on post-mixer representation
    ggml_tensor * u_shared = build_clamped_relu2_ffn(x_ffn, layer.ffn_up_shexp, layer.ffn_down_shexp, il);
    cb(u_shared, "ffn_shared_out", il);

    ggml_tensor * out = ggml_add(ctx0, u_routed, u_shared);
    cb(out, "ffn_moe_out", il);
    return out;
}

//
// Main decoder graph
//

llama_model_mistral5::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    auto * inp_hyb  = build_inp_mem_hybrid();
    auto * inp_rs   = inp_hyb->get_recr();
    auto * inp_attn = inp_hyb->get_attn();

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);
    const auto * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp_attn->mctx->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_streams    = hparams.wide_res_n_streams;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Initialize wide residual streams [n_embd, n_tokens, n_streams] by repeating embeddings
    ggml_tensor * streams = ggml_repeat_4d(ctx0, inpL, n_embd, n_tokens, n_streams, 1);
    cb(streams, "wide_res_init", -1);
    ggml_build_forward_expand(gf, streams);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // Save pre-mixer wide residual state for shortcut MoE
        ggml_tensor * streams_pre = streams;

        // Read and RMS-norm for mixer
        ggml_tensor * x_mix = wide_read(streams_pre, layer.attn_wide_res_read, layer.attn_norm, il);
        cb(x_mix, "attn_norm", il);
        ggml_build_forward_expand(gf, x_mix);

        // Mixer: GDP or Sparse MQA + DSA
        ggml_tensor * u_mix = hparams.is_recr(il)
            ? build_gdp_layer(x_mix, layer, inp_rs, n_seq_tokens, n_seqs, il)
            : build_dsa_mqa_layer(x_mix, layer, mctx_idx, inp_attn, il);

        // Write mixer update to wide residual streams -> streams_mid
        ggml_tensor * streams_mid = wide_write(
                streams_pre, u_mix, layer.attn_wide_res_write, layer.attn_wide_res_retention, il);

        if (hparams.n_ff(il) > 0) {
            // Dense Clamped ReLU^2 FFN ('-')
            ggml_tensor * x_ffn = wide_read(streams_mid, layer.ffn_wide_res_read, layer.ffn_norm, il);
            cb(x_ffn, "ffn_norm", il);

            ggml_tensor * u_ffn = build_clamped_relu2_ffn(x_ffn, layer.ffn_up, layer.ffn_down, il);
            streams = wide_write(streams_mid, u_ffn, layer.ffn_wide_res_write, layer.ffn_wide_res_retention, il);
        } else if (hparams.n_ff_exp(il) > 0) {
            // Latent Shortcut MoE ('E'):
            //   routed experts read pre-mixer stream; shared expert reads post-mixer stream
            ggml_tensor * x_sc  = wide_read(streams_pre, layer.ffn_shortcut_wide_res_read, layer.ffn_shortcut_norm, il);
            cb(x_sc, "ffn_shortcut_norm", il);

            ggml_tensor * x_ffn = wide_read(streams_mid, layer.ffn_wide_res_read, layer.ffn_norm, il);
            cb(x_ffn, "ffn_norm", il);

            ggml_tensor * u_ffn = build_shortcut_moe(x_sc, x_ffn, layer, il);
            streams = wide_write(streams_mid, u_ffn, layer.ffn_wide_res_write, layer.ffn_wide_res_retention, il);
        } else {
            // Mixer-only block
            streams = streams_mid;
        }

        cb(streams, "l_out", il);
    }

    // Final wide-residual readout -> select output tokens -> output RMSNorm -> LM head
    ggml_tensor * cur = wide_read(streams, model.wide_res_readout, nullptr, -1);
    cb(cur, "wide_res_readout", -1);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
