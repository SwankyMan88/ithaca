#include "model.h"
#include "gx.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

CudaTier& Model::cuda() {
    static CudaTier c;
    static std::string info;
    static bool inited = (c.init(info) || (fprintf(stderr, "[gpu] %s\n", info.c_str()), true), true);
    (void)inited;
    return c;
}

static std::string gpu_init_info() {
    Model::cuda();
    return Model::cuda().ok() ? "GPU: " + Model::cuda().name : "CPU only (no usable NVIDIA GPU)";
}

std::vector<float> Model::vec(const std::string& name) {
    const GTensor* t = g_.get(name);
    if (!t) return {};
    int64_t n = t->ne[0] * t->ne[1];
    std::vector<float> v(n);
    dequant_row(t->type, t->data, v.data(), n);
    return v;
}

bool Model::bind(Lin& l, const std::string& name, std::string& err, bool required) {
    const GTensor* t = g_.get(name);
    if (!t) { if (required) err = "missing tensor " + name; return !required; }
    if (!gtype_supported(t->type)) { err = std::string("unsupported quant type ") + gtype_name(t->type) + " in " + name; return false; }
    l.t = t; l.cols = (int)t->ne[0]; l.rows = (int)(t->ne[1] * t->ne[2]);   // 3-D expert stacks: rows of all experts
    return true;
}

static size_t gpu_cost(const Lin& l) {
    if (!l.t) return 0;
    if (CudaTier::can_load(l.t->type)) return CudaTier::gpu_bytes(l.t->type, l.rows, l.cols);
    return (size_t)l.rows * (l.cols / 32) * 36 + 256;  // CPU-repacked Q8 layout
}

int iq_index(int gtype);
// Q3_K, MXFP4 and IQ4_NL stay in their GGUF blocks on the GPU; prompts read them as they are (int8 matmul kinds
// 5, 6, 7) instead of converting them to Q8_0 for every chunk. ITHACA_NO_RAWMMQ=1 goes back to the conversion.
static int raw_kind_of(int gtype, int cols) {
    static const bool off = getenv("ITHACA_NO_RAWMMQ") != nullptr;
    if (off) return -1;
    return gtype == GT_Q3_K && cols % 256 == 0 ? 5 : gtype == GT_MXFP4 && cols % 32 == 0 ? 6 : gtype == GT_IQ4_NL && cols % 32 == 0 ? 7 : -1;
}
static int raw_kind(int gkind, int cols) {
    static const int k3 = CudaTier::K_IQ + iq_index(GT_Q3_K), kx = CudaTier::K_IQ + iq_index(GT_MXFP4), kn = CudaTier::K_IQ + iq_index(GT_IQ4_NL);
    return raw_kind_of(gkind == k3 ? GT_Q3_K : gkind == kx ? GT_MXFP4 : gkind == kn ? GT_IQ4_NL : -1, cols);
}
static const int kExpChunk = 8;   // IQ experts converted to Q8_0 this many at a time for prompts
static std::atomic<int> s_loaded{0};   // models loaded right now (the chat model, a draft): they share CudaTier's scratch

bool Model::load(const std::wstring& path, const LoadOpts& o, std::string& err) {
    unload();
    double t0 = now_sec();
    if (!g_.open(path, err)) return false;
    path_utf8 = w_to_utf8(path);
    hp = HParams();
    moe_ = false; kvq8_ = false;
    hp.arch = g_.gets("general.architecture");
    hp.name = g_.gets("general.name", "model");
    const std::string& a = hp.arch;
    static const char* ok_arch[] = {"llama", "qwen2", "qwen2vl", "qwen3", "phi3", "granite", "mistral", "gemma3", "granitemoe", "qwen3moe", "gpt-oss", "granitehybrid", "ernie4_5", "smollm3", "olmo2", "olmoe", "gemma2", "lfm2", "qwen35", "qwen2moe", "deepseek2"};
    if (std::find_if(std::begin(ok_arch), std::end(ok_arch), [&](const char* s) { return a == s; }) == std::end(ok_arch)) {
        err = "architecture '" + a + "' is not supported yet (supported: llama, mistral, mixtral, qwen2, qwen2.5-vl text, qwen3, qwen3-moe, phi3/phi4, granite, granite-moe, gemma3, gpt-oss)";
        g_.close(); return false;
    }
    std::string P = a + ".";
    hp.n_embd = (int)g_.geti(P + "embedding_length", 0);
    hp.n_layer = (int)g_.geti(P + "block_count", 0) - (int)g_.geti(P + "nextn_predict_layers", 0);   // multi-token-prediction layers are not run
    hp.n_head = (int)g_.geti(P + "attention.head_count", 0);
    {
        const GValue* kvv = g_.find(P + "attention.head_count_kv");
        hp.n_kv = kvv ? (kvv->arr_n.empty() ? (int)kvv->i : (int)*std::max_element(kvv->arr_n.begin(), kvv->arr_n.end())) : hp.n_head;   // per-layer list: the attention layers' count
    }
    hp.n_ff = (int)g_.geti(P + "feed_forward_length", 0);
    hp.eps = (float)g_.getf(P + "attention.layer_norm_rms_epsilon", 1e-5);
    hp.rope_base = (float)g_.getf(P + "rope.freq_base", 10000.0);
    hp.hd = (int)g_.geti(P + "attention.key_length", hp.n_head ? hp.n_embd / hp.n_head : 0);
    hp.n_rot = (int)g_.geti(P + "rope.dimension_count", hp.hd);
    hp.ctx_train = (int)g_.geti(P + "context_length", 4096);
    hp.neox = a == "qwen2" || a == "qwen2vl" || a == "qwen3" || a == "phi3" || a == "qwen3moe" || a == "gemma3" || a == "gpt-oss" || a == "gemma2" || a == "olmo2" || a == "olmoe" || a == "lfm2" || a == "qwen35" || a == "qwen2moe";
    hp.n_expert = (int)g_.geti(P + "expert_count", 0);
    hp.n_expert_used = (int)g_.geti(P + "expert_used_count", 0);
    { const GValue* en = g_.find(P + "expert_weights_norm"); hp.expert_norm = en ? en->i != 0 : true; }
    if (a == "gemma3") {
        // Gemma 3: scaled embeddings, GELU, sandwich norms, 5 sliding-window layers per global one
        hp.gelu = true; hp.emb_scale = std::sqrt((float)hp.n_embd);
        hp.swa_window = (int)g_.geti(P + "attention.sliding_window", 0); if (getenv("ITHACA_NO_SWA")) hp.swa_window = 0;
        hp.rope_base_swa = (float)g_.getf(P + "rope.local.freq_base", 10000.0);
        if (hp.n_layer == 62) hp.attn_scale = 1.f / std::sqrt((float)hp.n_embd / hp.n_head);   // 27B uses query_pre_attn_scalar
    }
    if (a == "gemma2") {   // Gemma 3's layout (minus q/k norms) with soft-capping; every other layer has a 4096 window
        hp.gelu = true; hp.emb_scale = std::sqrt((float)hp.n_embd);
        hp.swa_window = (int)g_.geti(P + "attention.sliding_window", 0); if (getenv("ITHACA_NO_SWA")) hp.swa_window = 0;
        hp.rope_base_swa = hp.rope_base;
        hp.attn_softcap = (float)g_.getf(P + "attn_logit_softcapping", 0.0); hp.final_softcap = (float)g_.getf(P + "final_logit_softcapping", 0.0);
    }
    if (a == "smollm3") hp.nope_step = 4;
    if (a == "deepseek2") {
        // MLA: q / k heads are [nope | rope] (key_length), values value_length. Ithaca stores both padded to one
        // 256-wide head laid out [rope | nope | 0], so the usual attention kernels and KV cache run it unchanged.
        hp.mla_rank = (int)g_.geti(P + "attention.kv_lora_rank", 0); hp.mla_qlora = (int)g_.geti(P + "attention.q_lora_rank", 0);
        hp.mla_v = (int)g_.geti(P + "attention.value_length", 0); hp.mla_nope = hp.hd - hp.n_rot;
        if (hp.mla_rank <= 0 || hp.mla_v <= 0 || hp.hd > 256 || hp.mla_v > 256) { err = "unexpected DeepSeek attention shapes"; g_.close(); return false; }
        hp.hd = 256; hp.n_kv = hp.n_head;
        hp.exp_scale = (float)g_.getf(P + "expert_weights_scale", 1.0);
        if (!g_.find(P + "expert_weights_norm")) hp.expert_norm = false;   // V2: top-k weights are not renormalized
        if (g_.geti(P + "expert_gating_func", 1) == 2) { err = "DeepSeek V3-style sigmoid routing isn't supported yet"; g_.close(); return false; }
    }
    if (a == "qwen35") {   // Gated DeltaNet + gated attention (3:1)
        hp.ssm_inner = (int)g_.geti(P + "ssm.inner_size", 0); hp.ssm_state = (int)g_.geti(P + "ssm.state_size", 0);
        hp.ssm_groups = (int)g_.geti(P + "ssm.group_count", 1); hp.ssm_heads = (int)g_.geti(P + "ssm.time_step_rank", 0); hp.ssm_conv = (int)g_.geti(P + "ssm.conv_kernel", 4);
    }
    if (a == "olmo2") hp.no_prenorm = true;
    if ((a == "olmoe" || a == "qwen2moe") && !g_.find(P + "expert_weights_norm")) hp.expert_norm = false;   // top-k weights are not renormalized   // top-k weights are not renormalized
    if (a == "gpt-oss") {   // every other layer (from the first) has a 128-token window; same RoPE on both kinds
        hp.oai = true;
        hp.swa_window = (int)g_.geti(P + "attention.sliding_window", 0); if (getenv("ITHACA_NO_SWA")) hp.swa_window = 0;
        hp.rope_base_swa = hp.rope_base;
    }
    if (a == "granitehybrid") {
        hp.nope = !(g_.find(P + "rope.scaling.finetuned") && g_.find(P + "rope.scaling.finetuned")->i);   // the converter stores "uses RoPE" here
        hp.ssm_inner = (int)g_.geti(P + "ssm.inner_size", 0); hp.ssm_state = (int)g_.geti(P + "ssm.state_size", 0);
        hp.ssm_groups = (int)g_.geti(P + "ssm.group_count", 1); hp.ssm_heads = (int)g_.geti(P + "ssm.time_step_rank", 0); hp.ssm_conv = (int)g_.geti(P + "ssm.conv_kernel", 4);
    }
    if (a == "granite" || a == "granitemoe" || a == "granitehybrid") {
        hp.emb_scale = (float)g_.getf(P + "embedding_scale", 1.0);
        hp.res_scale = (float)g_.getf(P + "residual_scale", 1.0);
        hp.attn_scale = (float)g_.getf(P + "attention.scale", 0.0);
        hp.logit_scale = (float)g_.getf(P + "logit_scale", 1.0);
    }
    if (!hp.n_embd || !hp.n_layer || !hp.n_head || !hp.hd) { err = "incomplete model metadata"; g_.close(); return false; }
    chat_template = g_.gets("tokenizer.chat_template");
    if (!tok.load(g_, err)) { g_.close(); return false; }

    embd_ = g_.get("token_embd.weight");
    if (!embd_ || !gtype_supported(embd_->type)) { err = "missing/unsupported token_embd.weight"; g_.close(); return false; }
    hp.n_vocab = (int)embd_->ne[1];
    if (!bind(out_, "output.weight", err, false) || (!out_.t && !bind(out_, "token_embd.weight", err))) { g_.close(); return false; }
    out_norm_ = vec("output_norm.weight");
    if (out_norm_.empty()) out_norm_ = vec("token_embd_norm.weight");   // LFM2 keeps its final norm under this name

    layers_ = std::vector<Layer>(hp.n_layer);
    int ff_max = 0;   // widest dense FFN (layers may differ: DeepSeek's dense first layer, shared experts)
    for (int i = 0; i < hp.n_layer; i++) {
        Layer& L = layers_[i];
        std::string b = "blk." + std::to_string(i) + ".";
        L.attn_norm = vec(b + "attn_norm.weight");
        L.ffn_norm = vec(b + "ffn_norm.weight");
        L.q_norm = vec(b + "attn_q_norm.weight");
        L.k_norm = vec(b + "attn_k_norm.weight");
        L.bq = vec(b + "attn_q.bias"); L.bk = vec(b + "attn_k.bias"); L.bv = vec(b + "attn_v.bias");
        L.post_attn_norm = vec(b + "post_attention_norm.weight"); L.post_ffn_norm = vec(b + "post_ffw_norm.weight");
        L.swa = hp.swa_window > 0 && (hp.oai || hp.arch == "gemma2" ? i % 2 == 0 : (i + 1) % 6 != 0);
        L.nope = hp.nope || (hp.nope_step > 0 && (i + 1) % hp.nope_step == 0);
        if (hp.oai) {   // gpt-oss names the FFN input norm post_attention_norm
            L.ffn_norm.swap(L.post_attn_norm);
            L.bo = vec(b + "attn_output.bias"); L.sinks = vec(b + "attn_sinks.weight"); L.b_inp = vec(b + "ffn_gate_inp.bias");
            L.b_gate = vec(b + "ffn_gate_exps.bias"); L.b_up = vec(b + "ffn_up_exps.bias"); L.b_down = vec(b + "ffn_down_exps.bias");
        }
        bool ok = true;
        if (hp.arch == "qwen35") L.ffn_norm.swap(L.post_attn_norm);   // post_attention_norm is the FFN input norm
        if (hp.arch == "qwen35" && g_.get(b + "ssm_a")) {   // Gated DeltaNet layer
            ok = bind(L.ssm_in, b + "attn_qkv.weight", err) && bind(L.ssm_out, b + "ssm_out.weight", err) && bind(L.dn_z, b + "attn_gate.weight", err) &&
                 bind(L.dn_a, b + "ssm_alpha.weight", err) && bind(L.dn_b, b + "ssm_beta.weight", err);
            L.conv_w = vec(b + "ssm_conv1d.weight"); L.ssm_a = vec(b + "ssm_a"); L.ssm_dtb = vec(b + "ssm_dt.bias"); L.ssm_norm = vec(b + "ssm_norm.weight");
            const size_t C = (size_t)2 * hp.ssm_groups * hp.ssm_state + hp.ssm_inner;
            if (L.conv_w.size() != C * hp.ssm_conv || L.ssm_a.size() != (size_t)hp.ssm_heads || hp.ssm_inner != hp.ssm_heads * hp.ssm_state) { err = "unexpected Gated DeltaNet shapes"; ok = false; }
            L.conv_b.assign(C, 0.f); L.conv_st.assign((size_t)(hp.ssm_conv - 1) * C, 0.f); L.ssm_st.assign((size_t)hp.ssm_heads * hp.ssm_state * hp.ssm_state, 0.f);
            L.dnet = true; recurrent_ = true;
        }
        else if (g_.get(b + "shortconv.in_proj.weight")) {   // LFM2 short-convolution layer instead of attention
            ok = bind(L.ssm_in, b + "shortconv.in_proj.weight", err) && bind(L.ssm_out, b + "shortconv.out_proj.weight", err);
            L.conv_w = vec(b + "shortconv.conv.weight"); L.sconv = true;
            if (L.conv_w.size() != (size_t)hp.n_embd * 3) { err = "unexpected short-conv shapes (kernel 3 expected)"; ok = false; }
            L.conv_st.assign((size_t)2 * hp.n_embd, 0.f);
            recurrent_ = true;
        }
        else if (g_.get(b + "ssm_in.weight")) {   // Mamba-2 layer instead of attention
            ok = bind(L.ssm_in, b + "ssm_in.weight", err) && bind(L.ssm_out, b + "ssm_out.weight", err);
            L.conv_w = vec(b + "ssm_conv1d.weight"); L.conv_b = vec(b + "ssm_conv1d.bias"); L.ssm_a = vec(b + "ssm_a"); L.ssm_d = vec(b + "ssm_d");
            L.ssm_dtb = vec(b + "ssm_dt.bias"); L.ssm_norm = vec(b + "ssm_norm.weight");
            const size_t xbc = hp.ssm_inner + 2 * hp.ssm_groups * hp.ssm_state;
            if (!hp.ssm_heads || L.conv_w.size() != xbc * hp.ssm_conv || L.ssm_a.size() != (size_t)hp.ssm_heads) { err = "unexpected Mamba-2 layer shapes"; ok = false; }
            L.conv_st.assign((hp.ssm_conv - 1) * xbc, 0.f); L.ssm_st.assign((size_t)hp.ssm_inner * hp.ssm_state, 0.f);
            recurrent_ = true;
        }
        else if (g_.get(b + "attn_kv_a_mqa.weight")) {   // DeepSeek V2 multi-head latent attention
            if (!g_.get(b + "attn_kv_b.weight")) { err = "this DeepSeek file splits attn_kv_b (newer converter); not supported yet"; ok = false; }
            ok = ok && bind(L.kva, b + "attn_kv_a_mqa.weight", err) && bind(L.kvb, b + "attn_kv_b.weight", err) &&
                 (g_.get(b + "attn_q_a.weight") ? bind(L.qa, b + "attn_q_a.weight", err) && bind(L.qb, b + "attn_q_b.weight", err) : bind(L.q, b + "attn_q.weight", err));
            L.kva_norm = vec(b + "attn_kv_a_norm.weight"); L.qa_norm = vec(b + "attn_q_a_norm.weight");
            const int nh = hp.n_head, qk = hp.mla_nope + hp.n_rot;
            if (ok && (L.kva.rows != hp.mla_rank + hp.n_rot || L.kvb.cols != hp.mla_rank || L.kvb.rows != nh * (hp.mla_nope + hp.mla_v) ||
                       (L.q.t ? L.q.rows : L.qb.rows) != nh * qk || (int)L.kva_norm.size() != hp.mla_rank || (L.qa.t && (int)L.qa_norm.size() != L.qa.rows))) {
                err = "unexpected DeepSeek attention shapes"; ok = false;
            }
        }
        else if (g_.get(b + "attn_qkv.weight")) ok &= bind(L.qkv, b + "attn_qkv.weight", err);
        else ok &= bind(L.q, b + "attn_q.weight", err) && bind(L.k, b + "attn_k.weight", err) && bind(L.v, b + "attn_v.weight", err);
        if (!L.ssm_in.t) ok = ok && bind(L.o, b + "attn_output.weight", err);
        L.qgate = L.q.t && L.q.rows == 2 * hp.n_head * hp.hd;
        if (ok && g_.get(b + "ffn_gate_exps.weight")) {
            if (hp.n_expert < 1 || hp.n_expert_used < 1) { err = "MoE model without expert counts"; ok = false; }
            ok = ok && bind(L.gate_inp, b + "ffn_gate_inp.weight", err) && bind(L.gate_exps, b + "ffn_gate_exps.weight", err) &&
                 bind(L.up_exps, b + "ffn_up_exps.weight", err) && bind(L.down_exps, b + "ffn_down_exps.weight", err);
            if (ok && g_.get(b + "ffn_gate_shexp.weight")) {   // shared experts: a dense FFN beside the routed ones (Qwen2-MoE gates it)
                ok = bind(L.gate, b + "ffn_gate_shexp.weight", err) && bind(L.up, b + "ffn_up_shexp.weight", err) && bind(L.down, b + "ffn_down_shexp.weight", err);
                L.shg = vec(b + "ffn_gate_inp_shexp.weight"); L.shexp = true;
                if (ok && !L.shg.empty() && (int)L.shg.size() != hp.n_embd) { err = "unexpected shared-expert gate"; ok = false; }
            }
        } else {
            ok = ok && bind(L.down, b + "ffn_down.weight", err);
            if (ok && g_.get(b + "ffn_gate.weight")) ok = bind(L.gate, b + "ffn_gate.weight", err) && bind(L.up, b + "ffn_up.weight", err);
            else if (ok) ok = bind(L.gateup, b + "ffn_up.weight", err);
        }
        if (hp.no_prenorm) { L.attn_norm.assign(hp.n_embd, 1.f); L.ffn_norm.assign(hp.n_embd, 1.f); }   // placeholders: skipped below
        if (!ok || L.attn_norm.empty() || L.ffn_norm.empty()) {
            if (err.empty()) err = "layer " + std::to_string(i) + " is incomplete (MoE / hybrid models aren't supported yet)";
            layers_.clear(); g_.close(); return false;
        }
        int lshard = -1;   // split GGUF: the range covers the file holding the layer's first matrix (a range can't span two mappings)
        for (Lin* l : L.lins()) {
            if (!l->t) continue;
            if (lshard < 0) lshard = l->t->shard;
            if (l->t->shard != lshard) continue;
            if (!L.lo || l->t->data < L.lo) L.lo = l->t->data;
            if (l->t->data + l->t->nbytes > L.hi) L.hi = l->t->data + l->t->nbytes;
        }
        if (L.gate_exps.t) { hp.n_ff_exp = L.gate_exps.rows / hp.n_expert; moe_ = true; if (L.gate.t) ff_max = std::max(ff_max, L.gate.rows); }
        else if (L.gateup.t) ff_max = std::max(ff_max, L.gateup.rows / 2);
        else ff_max = std::max(ff_max, L.gate.rows);
    }

    hp.n_ff = std::max(ff_max > 0 ? ff_max : hp.n_ff, hp.n_ff_exp);
    inv_freq_.resize(hp.n_rot / 2); inv_freq_swa_.resize(hp.n_rot / 2);
    std::vector<float> factors = vec("rope_freqs.weight");
    float rscale = g_.gets(P + "rope.scaling.type") == "linear" ? (float)g_.getf(P + "rope.scaling.factor", 1.0) : 1.f;
    if (rscale <= 0) rscale = 1.f;
    for (int i = 0; i < hp.n_rot / 2; i++) {
        inv_freq_[i] = std::pow(hp.rope_base, -2.0f * i / hp.n_rot) / rscale;   // global layers carry the context scaling
        if (i < (int)factors.size() && factors[i] > 0) inv_freq_[i] /= factors[i];
        inv_freq_swa_[i] = std::pow(hp.rope_base_swa, -2.0f * i / hp.n_rot);
    }
    if (g_.gets(P + "rope.scaling.type") == "yarn") {
        // YaRN: low frequencies are interpolated by the factor, high ones kept, a linear ramp between; cos and sin are
        // scaled by 1 + 0.1 ln(factor), which here goes into the attention scale (it multiplies both q and k).
        const double f = g_.getf(P + "rope.scaling.factor", 1.0), orig = g_.getf(P + "rope.scaling.original_context_length", 4096.0);
        const double bf = g_.getf(P + "rope.scaling.yarn_beta_fast", 32.0), bs = g_.getf(P + "rope.scaling.yarn_beta_slow", 1.0), dim = hp.n_rot;
        auto corr = [&](double b) { return dim * std::log(orig / (b * 2 * 3.14159265358979)) / (2 * std::log((double)hp.rope_base)); };
        double lo = std::max(0.0, std::floor(corr(bf))), hi = std::min(dim - 1, std::ceil(corr(bs))); if (hi <= lo) hi = lo + 0.001;
        for (int i = 0; i < hp.n_rot / 2; i++) {
            const double fr = std::pow((double)hp.rope_base, -2.0 * i / dim), ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
            inv_freq_[i] = inv_freq_swa_[i] = (float)(fr / f * ramp + fr * (1 - ramp));
        }
        const double ms = f > 1 ? 1 + 0.1 * std::log(f) : 1;
        hp.attn_scale = (float)(ms * ms / std::sqrt((double)hp.hd));
    }
    if (hp.mla_rank) {   // llama.cpp: the score scale is mscale^2 / sqrt(qk head size), mscale = 1 + log_mul ln(factor)
        const double f = g_.gets(P + "rope.scaling.type") == "yarn" ? g_.getf(P + "rope.scaling.factor", 1.0) : 1.0;
        const double lm = g_.getf(P + "rope.scaling.yarn_log_multiplier", 0.0);
        const double ms = f > 1 ? 1 + lm * std::log(f) : 1;
        hp.attn_scale = (float)(ms * ms / std::sqrt((double)(hp.mla_nope + hp.n_rot)));
    }

    ctx = std::max(256, std::min(o.ctx, hp.ctx_train > 0 ? hp.ctx_train : o.ctx));
    size_t kvd = (size_t)hp.n_kv * hp.hd;
    kc_.assign((size_t)hp.n_layer * ctx * kvd, 0);
    vc_.assign((size_t)hp.n_layer * ctx * kvd, 0);
    if (kc_.size() == 0 || vc_.size() == 0) { err = "not enough memory for a " + std::to_string(ctx) + "-token context: choose a smaller context"; return false; }
    n_past = 0;

    int nt = o.threads > 0 ? o.threads : std::max(1, (int)std::thread::hardware_concurrency() / 2);
    pool_.start(nt);
    int maxc = std::max({hp.n_embd, hp.n_ff, hp.n_head * hp.hd, ctx}) + 64;
    scratch_.assign(nt, std::vector<float>(maxc));
    bufn_ = 0;

    // ---- Tier plan: VRAM first (output head, then layers from the bottom), then pinned RAM, then disk streaming.
    gpu_info = gpu_init_info();
    int64_t vram_budget = 0;
    size_t vfree = 0, vtotal = 0;
    // the last model's scratch, before measuring (only with no other model loaded: its CUDA graphs point at it)
    if (cuda().ok() && s_loaded.load() == 0) { cuda().release_act(); if (gx().ok()) gx().release_scratch(); }
    if (o.vram_mb != 0 && cuda().ok() && cuda().mem_info(vfree, vtotal)) {
        if (getenv("ITHACA_KINFO")) fprintf(stderr, "[tier] %lld MB VRAM free when planning\n", (long long)(vfree >> 20));
        int64_t reserve = 768ll << 20;  // leave headroom for other apps (Blender, the desktop)
        vram_budget = o.vram_mb < 0 ? (int64_t)vfree - reserve : std::min<int64_t>(o.vram_mb << 20, (int64_t)vfree - (256ll << 20));
        // With tensor-core flash attention, prompt batches never materialize a score matrix, so the
        // score buffer only needs one token's worth (decode) and batches can stay large.
        std::string ge;
        const bool flash = !getenv("ITHACA_NO_FLASH") && !getenv("ITHACA_NO_TC_PREFILL") && (gx().ok() || gx().init(ge)) && gx().tensor_cores() &&
                           (hp.hd == 64 || hp.hd == 80 || hp.hd == 96 || hp.hd == 128 || hp.hd == 256);
        if ((hp.oai || hp.attn_softcap > 0) && !flash) vram_budget = 0;   // sinks and soft-capping are only in the tensor-core kernels
        if (recurrent_ && (getenv("ITHACA_SSM_CPU") || (hp.ssm_heads && (hp.arch == "qwen35" ? hp.ssm_state != 128 || hp.ssm_inner / hp.ssm_heads != 128 : !ssm_gpu_ok())))) vram_budget = 0;   // state kernels need conv 4 and a state size dividing 256   // attention sinks are only in the tensor-core kernels: CPU elsewhere
        gpu_batch_ = flash ? 512 : (int)std::max<int64_t>(1, std::min<int64_t>(256, (128ll << 20) / ((int64_t)hp.n_head * ctx * 4)));
        sc_rows_ = flash ? 1 : gpu_batch_;
        {   // int8 KV needs the flash prompt kernels and the generated decode kernel (they read int8)
            const int G = hp.n_head / std::max(1, hp.n_kv), NT = (hp.hd + 31) / 32;
            kvq8_ = flash && G >= 1 && G <= 8 && NT <= 8 && G * NT * 32 <= 1024 && !getenv("ITHACA_KV16") && !getenv("ITHACA_NO_GQA");
        }
        int64_t act = (int64_t)gpu_batch_ * 4 * ((int64_t)hp.n_embd * 2 + hp.n_head * hp.hd * 2 + kvd * 2 + hp.n_ff * 3 +
                      std::max<int64_t>({hp.n_embd, hp.n_head * hp.hd + 2 * (int64_t)kvd, 2ll * hp.n_ff}) + hp.n_rot) +
                      (int64_t)sc_rows_ * hp.n_head * ctx * 4 + hp.n_vocab * 4ll;
        w16_plan_ = 0;
        for (auto& L : layers_)   // IQ / MXFP4 experts: prompts convert one stacked matrix at a time to Q8_0 (scratch)
            for (Lin* l : {&L.gate_exps, &L.up_exps, &L.down_exps})
                if (l->t && iq_index(l->t->type) >= 0 && raw_kind_of(l->t->type, l->cols) < 0) w16_plan_ = std::max<int64_t>(w16_plan_, (int64_t)l->rows / hp.n_expert * kExpChunk * (l->cols / 32) * 34 + 256);
        vram_budget -= act + w16_plan_ + (64ll << 20);
        if (o.vram_mb < 0) {   // a model that only misses by the headroom runs all on the GPU with a smaller one (a layer on the CPU halves the speed)
            int64_t need = gpu_cost(out_);
            for (auto& L : layers_) { for (Lin* l : L.lins()) need += gpu_cost(*l); need += (int64_t)ctx * kv_pos_bytes(); }
            if (getenv("ITHACA_KINFO")) fprintf(stderr, "[tier] all-GPU needs %lld MB; budget %lld MB after %lld MB activations, %lld MB expert scratch\n",
                                                (long long)(need >> 20), (long long)(vram_budget >> 20), (long long)(act >> 20), (long long)(w16_plan_ >> 20));
            if (need > vram_budget && need <= vram_budget + (512ll << 20)) vram_budget = need;
        }
    }
    MEMORYSTATUSEX ms{sizeof(ms)}; GlobalMemoryStatusEx(&ms);
    int64_t kv_bytes = (int64_t)(kc_.size() + vc_.size()) * 2;
    // The host KV cache above is already allocated and zeroed, so the available-memory figure already excludes it.
    // Subtracting it again counted it twice: at a long context (32K on a 32B model, ~8.6 GB) the RAM budget hit zero
    // and the layers that didn't fit in VRAM streamed from disk on every token (0.25 tok/s).
    int64_t ram_budget = o.ram_mb < 0 ? (int64_t)ms.ullAvailPhys - (2560ll << 20) : (o.ram_mb << 20);
    if (ram_budget < 0) ram_budget = 0;

    int64_t vused = 0, rused = 0;
    out_plan_ = TIER_DISK;
    if (vram_budget > 0 && (int64_t)gpu_cost(out_) <= vram_budget) { out_plan_ = TIER_GPU; vused += gpu_cost(out_); }
    bool gpu_open = vram_budget > 0;
    for (auto& L : layers_) {
        size_t c = 0;
        for (Lin* l : L.lins()) c += gpu_cost(*l);
        c += (size_t)ctx * kv_pos_bytes();  // K+V cache in VRAM
        if (gpu_open && vused + (int64_t)c <= vram_budget) { L.plan = TIER_GPU; vused += c; continue; }
        gpu_open = false;
        // a layer the CPU runs also fills its share of the host K/V cache as the context grows
        const int64_t kvl = (int64_t)ctx * (int64_t)kvd * 4;
        if (rused + (int64_t)L.bytes() + kvl <= ram_budget) { L.plan = TIER_RAM; rused += L.bytes() + kvl; }
        else { L.plan = TIER_DISK; rused += kvl; }
    }
    if (rused > 0) {
        SIZE_T mn = (SIZE_T)(rused + (512ll << 20)), mx = (SIZE_T)(rused + kv_bytes + (2048ll << 20));
        SetProcessWorkingSetSizeEx(GetCurrentProcess(), mn, mx, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    }
    stop_ = false;
    migrating_ = true;
    tier_th_ = std::thread([this] { tier_thread(); });
    pre_th_ = std::thread([this] { prefetch_thread(); });
    loaded_ = true;
    s_loaded++;
    load_sec_ = now_sec() - t0;
    return true;
}

struct MemRange { PVOID va; SIZE_T bytes; };
typedef BOOL(WINAPI* PrefetchFn)(HANDLE, ULONG_PTR, MemRange*, ULONG);
// Ask the OS to read a mapped range with large async I/O instead of 4 KB page faults.
static void prefetch_range(const void* p, size_t n) {
    static PrefetchFn pf = (PrefetchFn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    if (!pf || !p || !n) return;
    MemRange e{(PVOID)p, n};
    pf(GetCurrentProcess(), 1, &e, 0);
}

void Model::tier_thread() {
    cuda().bind_thread();
    // Separate read handle: big positioned reads into pinned memory beat page-faulting the mapping.
    // One per file of a split GGUF.
    std::vector<HANDLE> fhs;
    for (auto& p : g_.paths) fhs.push_back(CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0));   // no SEQUENTIAL_SCAN: it evicts the file from the cache right behind the reader
    struct FH { std::vector<HANDLE>& v; ~FH() { for (HANDLE h : v) if (h != INVALID_HANDLE_VALUE) CloseHandle(h); } } fh_guard{fhs};
    auto upload = [&](Lin& l) -> bool {
        if (!l.t) return true;
        HANDLE fh = l.t->shard < (int)fhs.size() ? fhs[l.t->shard] : INVALID_HANDLE_VALUE;
        if (fh != INVALID_HANDLE_VALUE && CudaTier::can_load(l.t->type) && !getenv("ITHACA_SLOW_LOAD")) {
            int kind = 0; uint64_t qoff = 0;
            uint64_t p = cuda().load_weight(fh, l.t->foff, l.t->nbytes, l.t->type, l.rows, l.cols, kind, qoff);
            if (p) {
                l.gkind = kind; l.gqoff = qoff;
                l.dptr.store(p, std::memory_order_release);
                gpu_bytes_ += CudaTier::gpu_bytes(l.t->type, l.rows, l.cols);
                return true;
            }
        }
        // Repack into the GPU layout: [f16 scales][pad to 256][quants]. Q4_0 stays 4-bit,
        // everything else becomes 8-bit. Done on a few side threads, not the inference pool.
        const bool q4 = l.t->type == GT_Q4_0;
        const size_t nb = (size_t)l.cols / 32, nblk = nb * l.rows, qb = q4 ? 16 : 32;
        const size_t qoff = (nblk * 2 + 255) / 256 * 256;
        std::vector<uint8_t> buf(qoff + nblk * qb);
        uint16_t* S = (uint16_t*)buf.data(); uint8_t* Q = buf.data() + qoff;
        const size_t rb_in = gtype_row_bytes(l.t->type, l.cols);
        int nth = std::max(2, (int)std::thread::hardware_concurrency() / 2);
        std::vector<std::thread> th;
        for (int w = 0; w < nth; w++) th.emplace_back([&, w] {
            std::vector<float> row(l.cols);
            for (int r = w; r < l.rows && !stop_; r += nth) {
                const uint8_t* src = l.t->data + r * rb_in;
                for (size_t b = 0; b < nb; b++) {
                    size_t i = r * nb + b;
                    if (q4) { memcpy(&S[i], src + b * 18, 2); memcpy(Q + i * 16, src + b * 18 + 2, 16); }
                    else if (l.t->type == GT_Q8_0) { memcpy(&S[i], src + b * 34, 2); memcpy(Q + i * 32, src + b * 34 + 2, 32); }
                }
                if (q4 || l.t->type == GT_Q8_0) continue;
                dequant_row(l.t->type, src, row.data(), l.cols);
                for (size_t b = 0; b < nb; b++) {
                    const float* x = row.data() + b * 32; float amax = 0;
                    for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(x[j]));
                    float d = amax / 127.f, id = d ? 1.f / d : 0.f;
                    size_t i = r * nb + b; S[i] = f2h(d);
                    for (int j = 0; j < 32; j++) Q[i * 32 + j] = (uint8_t)(int8_t)std::lrintf(x[j] * id);
                }
            }
        });
        for (auto& t : th) t.join();
        if (stop_) return false;
        size_t bytes = buf.size();
        uint64_t p = cuda().alloc_upload(buf.data(), bytes);
        if (!p) return false;
        l.gkind = q4 ? CudaTier::K_Q4_0 : CudaTier::K_Q8_0;
        l.gqoff = qoff;
        l.dptr.store(p, std::memory_order_release);
        gpu_bytes_ += bytes;
        return true;
    };
    double tt0 = now_sec();
    struct Done { std::atomic<bool>& f; double t0; Model* m; ~Done() { f = false; fprintf(stderr, "[tier] placed in %.2f s (%lld MB VRAM, %lld MB RAM)\n", now_sec() - t0, (long long)(m->gpu_bytes_ >> 20), (long long)(m->ram_bytes_ >> 20)); } } done{migrating_, tt0, this};
    bool any_gpu = out_plan_ == TIER_GPU;
    for (auto& L : layers_) any_gpu |= L.plan == TIER_GPU;
    if (any_gpu) dev_ok_ = alloc_dev_buffers();
    f_gqa_ = nullptr;
    {   // decode attention sized for this model's head layout (query heads per kv head, head dim)
        const int G = hp.n_head / std::max(1, hp.n_kv), NT = (hp.hd + 31) / 32;
        if (dev_ok_ && G >= 1 && G <= 8 && NT <= 8 && G * NT * 32 <= 1024 && !getenv("ITHACA_NO_GQA")) {
            extern std::string gqa_attn_ptx(int, int, bool);
            std::string log;
            if (void* mod = cuda().load_module(gqa_attn_ptx(G, NT, kvq8_), log)) f_gqa_ = cuda().function(mod, "k_attn_gqa");
            else fprintf(stderr, "[gpu] decode attention JIT failed: %s\n", log.c_str());
        }
        if (!f_gqa_) kvq8_ = false;
    }
    if (dev_ok_ && !getenv("ITHACA_NO_TC_PREFILL")) { std::string e; tc_prefill_ = (gx().ok() || gx().init(e)) && gx().tensor_cores(); }
    const size_t kvd = (size_t)hp.n_kv * hp.hd;
    for (size_t li = 0; li < layers_.size(); li++) {
        Layer& L = layers_[li];
        if (stop_) return;
        if (L.plan != TIER_GPU) continue;
        bool ok = true;
        for (Lin* l : L.lins()) ok = ok && upload(*l);
        if (ok && dev_ok_) {
            upload_small(L);
            {   // the KV cache starts small and grows with the conversation (ensure_kv); the tier plan
                // already budgets the full context, so growing never pushes this model out of VRAM
                std::lock_guard<std::mutex> kl(kv_m_);
                int cap = std::min(ctx, (std::max({1024, kv_want_, n_past + gpu_batch_}) + 511) / 512 * 512);   // the request in flight, or one more batch
                const size_t eb = kvq8_ ? 1 : 2;
                L.d_kc = cuda().alloc((size_t)cap * kvd * eb); L.d_vc = cuda().alloc((size_t)cap * kvd * eb);
                if (kvq8_) { L.d_ks = cuda().alloc((size_t)cap * hp.n_kv * 4); L.d_vs = cuda().alloc((size_t)cap * hp.n_kv * 4); }
                L.kv_cap = cap;
            }
            ok = L.d_an && L.d_fn && L.d_kc && L.d_vc && (!kvq8_ || (L.d_ks && L.d_vs));
            L.kv_dev = 0;
        }
        if (ok) L.state = TIER_GPU; else L.plan = TIER_RAM;  // VRAM ran out: fall back
    }
    if (out_plan_ == TIER_GPU && !stop_ && upload(out_)) { d_onorm_ = dev_vec(out_norm_); out_state_ = TIER_GPU; }
    int pinned = 0;
    for (auto& L : layers_) {
        if (stop_) return;
        if (L.plan != TIER_RAM) continue;
        prefetch_range(L.lo, L.bytes());
        // With a GPU, the layer moves into page-locked memory of its own: prompts copy it to the GPU from there at full
        // PCIe speed (stream_stage), with no CPU copy on the way. The CPU reads it from there like from the file mapping.
        void* pin = dev_ok_ && !getenv("ITHACA_NO_PIN") ? cuda().host_alloc(L.bytes()) : nullptr;
        if (pin) {
            const size_t nb = L.bytes(), part = (nb / 4 + 4095) & ~(size_t)4095;
            std::vector<std::thread> th;
            for (size_t o = 0; o < nb; o += part) th.emplace_back([&, o] { memcpy((uint8_t*)pin + o, L.lo + o, std::min(part, nb - o)); });
            for (auto& t : th) t.join();
            for (Lin* l : L.lins())   // the tensors now read from the copy (the old pointers stay valid meanwhile)
                if (l->t && l->t->data >= L.lo && l->t->data + l->t->nbytes <= L.hi)
                    const_cast<GTensor*>(l->t)->data = (const uint8_t*)pin + (l->t->data - L.lo);
            pins_.push_back(pin);
            L.lo = (const uint8_t*)pin; L.hi = L.lo + nb; L.pinned = true;
            pinned++;
        } else if (!VirtualLock((void*)L.lo, L.bytes())) {
            volatile uint8_t sink = 0;  // could not lock: at least fault it into the page cache
            for (const uint8_t* p = L.lo; p < L.hi && !stop_; p += 4096) sink ^= *p;
        }
        ram_bytes_ += L.bytes();
        L.state = TIER_RAM;
    }
    if (getenv("ITHACA_KINFO") && pinned) fprintf(stderr, "[tier] %d layers in page-locked RAM\n", pinned);
}

void Model::upload_small(Layer& L) {
    if (L.dsmall) return;
    L.d_an = dev_vec(L.attn_norm); L.d_fn = dev_vec(L.ffn_norm);
    L.d_qn = dev_vec(L.q_norm); L.d_kn = dev_vec(L.k_norm);
    L.d_qan = dev_vec(L.qa_norm); L.d_kvan = dev_vec(L.kva_norm); L.d_shg = dev_vec(L.shg);
    L.d_bq = dev_vec(L.bq); L.d_bk = dev_vec(L.bk); L.d_bv = dev_vec(L.bv);
    L.d_pan = dev_vec(L.post_attn_norm); L.d_pfn = dev_vec(L.post_ffn_norm);
    L.d_convw = dev_vec(L.conv_w); L.d_convb = dev_vec(L.conv_b); L.d_ssma = dev_vec(L.ssm_a); L.d_ssmd = dev_vec(L.ssm_d);
    L.d_dtb = dev_vec(L.ssm_dtb); L.d_ssmnorm = dev_vec(L.ssm_norm); L.d_convst = dev_vec(L.conv_st); L.d_ssmst = dev_vec(L.ssm_st);
    L.d_bo = dev_vec(L.bo); L.d_sinks = dev_vec(L.sinks); L.d_binp = dev_vec(L.b_inp); L.d_bgate = dev_vec(L.b_gate); L.d_bup = dev_vec(L.b_up); L.d_bdown = dev_vec(L.b_down);
    L.dsmall = true;
}

// ---- Prompts through layers kept in RAM ----
// A prompt chunk reads every weight once whatever its length, so for a layer that lives in RAM it is far quicker to
// copy the layer to the GPU (the conversion kernels of the loader, one layer at a time into one slot) and run it
// there than to do 512 tokens of matmuls on the CPU. Its K/V go to a temporary fp16 cache: the earlier positions
// from the host cache, the chunk's new rows back into it afterwards, so decoding on the CPU later sees them.
// Latent attention (DeepSeek) streams too: its heads are expanded into the ordinary K/V layout.
bool Model::streamable(Layer& L) {
    // state layers (Mamba, DeltaNet, short conv) take their state along: it goes up before and comes back after.
    // (With the GPU in use at all, their kernels run there: the tier plan keeps such models off the GPU otherwise.)
    if (L.state == TIER_GPU) return false;
    for (Lin* l : L.lins()) if (l->t && (!CudaTier::can_load(l->t->type) || l->cols % 32)) return false;
    return true;
}

size_t Model::stream_bytes(Layer& L) {
    size_t b = 0;
    for (Lin* l : L.lins()) if (l->t) b += (CudaTier::gpu_bytes(l->t->type, l->rows, l->cols) + 255) / 256 * 256;
    return b;
}

// At the start of a chunk: the layers that will stream, the VRAM for them (as many slots as spare VRAM allows, up
// to 3, so uploads run ahead while earlier layers compute), and the first uploads queued right away: they overlap
// with the layers already in VRAM.
bool Model::stream_plan(int n, const std::vector<char>& on_gpu) {
    CudaTier& cu = cuda();
    sq_.clear(); sj_ = 0; sq_ok_.clear();
    for (int li = 0; li < hp.n_layer; li++) if (!on_gpu[li] && streamable(layers_[li])) sq_.push_back(li);
    if (sq_.empty()) return false;
    const size_t kvd = (size_t)hp.n_kv * hp.hd;
    if (!sw_n_) {
        size_t need = 0;
        for (int li : sq_) need = std::max(need, stream_bytes(layers_[li]));
        const size_t kvb = (size_t)std::min(ctx, ((n_past + gpu_batch_) + 1023) / 1024 * 1024) * kvd * 2 * 2;
        size_t fr = 0, tot = 0;
        if (!cu.mem_info(fr, tot) || fr < need + kvb + (192ull << 20)) return false;
        const int ns = (int)std::max<int64_t>(1, std::min<int64_t>({kStreamSlots, (int64_t)sq_.size(), (int64_t)((fr - kvb - (192ull << 20)) / need)}));
        for (int k = 0; k < ns; k++) { sw_[k] = cu.alloc(need); if (!sw_[k]) break; sw_n_ = k + 1; }
        if (!sw_n_) return false;
        sw_cap_ = need;
        if (getenv("ITHACA_KINFO")) fprintf(stderr, "[stream] %d slots of %lld MB, %d layers stream, %lld MB VRAM was free\n", sw_n_, (long long)(need >> 20), (int)sq_.size(), (long long)(fr >> 20));
    }
    if ((size_t)(n_past + n) > skv_cap_) {   // the fp16 K/V of one layer for every position so far
        const size_t cap = std::min((size_t)ctx, ((size_t)(n_past + n) + 1023) / 1024 * 1024);
        if (skc_) { cu.sync(); cu.free(skc_); cu.free(svc_); skc_ = svc_ = 0; skv_cap_ = 0; }
        skc_ = cu.alloc(cap * kvd * 2); svc_ = cu.alloc(cap * kvd * 2);
        if (!skc_ || !svc_) { if (skc_) cu.free(skc_); if (svc_) cu.free(svc_); skc_ = svc_ = 0; return false; }
        skv_cap_ = cap;
    }
    size_t st = 0;   // page-locked room for the state layers' states coming back
    for (int li : sq_) st += layers_[li].conv_st.size() + layers_[li].ssm_st.size();
    if (st > sst_cap_) {
        if (sst_host_) cu.host_free(sst_host_);
        sst_host_ = (float*)cu.host_alloc(st * 4); sst_cap_ = sst_host_ ? st : 0;
        if (!sst_host_) return false;
    }
    sq_ok_.assign(sq_.size(), 0);
    for (int j = 0; j < (int)sq_.size() && j < sw_n_; j++) stream_stage(j);
    return true;
}

// Queue the upload of streamed layer j into its slot (after the compute that last read that slot).
bool Model::stream_stage(int j) {
    CudaTier& cu = cuda();
    Layer& L = layers_[sq_[j]];
    const int k = j % sw_n_;
    if (stream_bytes(L) > sw_cap_) return false;
    upload_small(L);
    if (j >= sw_n_) cu.stage_event(k, false, false);   // wait until the layer that used this slot was computed
    size_t off = 0;
    for (Lin* l : L.lins()) {
        if (!l->t) continue;
        int kind = 0; uint64_t qoff = 0;
        const bool direct = L.pinned && l->t->data >= L.lo && l->t->data + l->t->nbytes <= L.hi;   // page-locked: the GPU copies it directly
        if (!cu.stage_weight(l->t->data, l->t->nbytes, l->t->type, l->rows, l->cols, sw_[k] + off, kind, qoff, direct)) {
            for (Lin* m : L.lins()) m->dptr.store(0);
            return false;
        }
        l->gkind = kind; l->gqoff = qoff; l->dptr.store(sw_[k] + off);
        off += (CudaTier::gpu_bytes(l->t->type, l->rows, l->cols) + 255) / 256 * 256;
    }
    cu.stage_event(k, true, true);
    sq_ok_[j] = 1;
    return true;
}

void Model::stream_begin(Layer& L, int li, int j) {
    CudaTier& cu = cuda();
    const size_t kvd = (size_t)hp.n_kv * hp.hd;
    cu.stage_event(j % sw_n_, true, false);   // compute waits for this layer's weights
    if (L.dnet || L.ssm_in.t || L.sconv) {   // a state layer: its state as the CPU left it
        if (L.d_convst) cu.htod_async(L.d_convst, L.conv_st.data(), L.conv_st.size() * 4);
        if (L.d_ssmst) cu.htod_async(L.d_ssmst, L.ssm_st.data(), L.ssm_st.size() * 4);
        return;
    }
    if (n_past > 0) {   // the earlier positions of this layer, from the host cache
        const size_t o = (size_t)li * ctx * kvd;
        cu.htod_async(skc_, &kc_[o], (size_t)n_past * kvd * 2);
        cu.htod_async(svc_, &vc_[o], (size_t)n_past * kvd * 2);
    }
    L.d_kc = skc_; L.d_vc = svc_; L.d_ks = L.d_vs = 0;
    kv16_ = true;
}

void Model::stream_end(Layer& L, int li, int n, int j) {
    CudaTier& cu = cuda();
    if (L.dnet || L.ssm_in.t || L.sconv) {   // the new state goes back to the host (copied in at stream_flush)
        size_t off = 0;
        for (auto& q : stream_states_) off = std::max(off, q.off + q.n);
        for (auto* v : {&L.conv_st, &L.ssm_st}) {
            const uint64_t src = v == &L.conv_st ? L.d_convst : L.d_ssmst;
            if (!src || v->empty() || off + v->size() > sst_cap_) continue;
            cu.dtoh_async(sst_host_ + off, src, v->size() * 4);
            stream_states_.push_back({v->data(), off, v->size()}); off += v->size();
        }
        for (Lin* l : L.lins()) l->dptr.store(0);
        cu.stage_event(j % sw_n_, false, true);
        if (j + sw_n_ < (int)sq_.size()) stream_stage(j + sw_n_);
        return;
    }
    const size_t kvd = (size_t)hp.n_kv * hp.hd, rows = (size_t)n * kvd;
    const size_t need = (stream_rows_.size() + 1) * rows * 2;   // K and V of this layer, after the ones before it
    if (need > skv_host_cap_) {   // grows rarely: sized for every layer of a full chunk
        cu.sync();
        for (auto& r : stream_rows_) {   // rows still waiting go to the cache first
            const size_t o = ((size_t)r.li * ctx + n_past) * kvd;
            memcpy(&kc_[o], skv_host_ + r.off, rows * 2); memcpy(&vc_[o], skv_host_ + r.off + rows, rows * 2);
        }
        stream_rows_.clear();
        if (skv_host_) cu.host_free(skv_host_);
        skv_host_cap_ = (size_t)layers_.size() * gpu_batch_ * kvd * 2 * 2;
        skv_host_ = (uint16_t*)cu.host_alloc(skv_host_cap_);
        if (!skv_host_) skv_host_cap_ = 0;
    }
    if (skv_host_) {
        const size_t off = stream_rows_.size() * rows * 2;
        cu.dtoh_async(skv_host_ + off, skc_ + (uint64_t)n_past * kvd * 2, rows * 2);
        cu.dtoh_async(skv_host_ + off + rows, svc_ + (uint64_t)n_past * kvd * 2, rows * 2);
        stream_rows_.push_back({li, off});
    } else {   // no page-locked buffer: copy now (waits for the layer)
        const size_t o = ((size_t)li * ctx + n_past) * kvd;
        cu.dtoh(&kc_[o], skc_ + (uint64_t)n_past * kvd * 2, rows * 2);
        cu.dtoh(&vc_[o], svc_ + (uint64_t)n_past * kvd * 2, rows * 2);
    }
    for (Lin* l : L.lins()) l->dptr.store(0);
    L.d_kc = L.d_vc = 0;
    kv16_ = false;
    cu.stage_event(j % sw_n_, false, true);   // its slot is free once this compute is done
    if (j + sw_n_ < (int)sq_.size()) stream_stage(j + sw_n_);
}

void Model::stream_flush(int n) {   // the chunk is done: its streamed layers' new K/V rows (and states) into host memory
    if (stream_rows_.empty() && stream_states_.empty()) return;
    cuda().sync();
    for (auto& q : stream_states_) memcpy(q.dst, sst_host_ + q.off, q.n * 4);
    stream_states_.clear();
    const size_t kvd = (size_t)hp.n_kv * hp.hd, rows = (size_t)n * kvd;
    for (auto& r : stream_rows_) {
        const size_t o = ((size_t)r.li * ctx + n_past) * kvd;
        memcpy(&kc_[o], skv_host_ + r.off, rows * 2); memcpy(&vc_[o], skv_host_ + r.off + rows, rows * 2);
    }
    stream_rows_.clear();
}

void Model::stream_release() {   // after the request: the VRAM goes back to whoever needs it
    if (!sw_n_ && !skc_ && !skv_host_ && !sst_host_) return;
    CudaTier& cu = cuda();
    cu.sync();
    for (int k = 0; k < sw_n_; k++) cu.free(sw_[k]);
    sw_n_ = 0; sq_.clear(); sq_ok_.clear();
    if (skc_) cu.free(skc_);
    if (svc_) cu.free(svc_);
    if (skv_host_) cu.host_free(skv_host_);
    if (sst_host_) cu.host_free(sst_host_);
    skc_ = svc_ = 0; sw_cap_ = skv_cap_ = 0; skv_host_ = nullptr; skv_host_cap_ = 0; sst_host_ = nullptr; sst_cap_ = 0;
    stream_rows_.clear(); stream_states_.clear();
}

void Model::prefetch_thread() {
    PrefetchFn pf = (PrefetchFn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    for (;;) {
        int want;
        {
            std::unique_lock<std::mutex> l(pre_m_);
            pre_cv_.wait(l, [&] { return stop_ || pre_want_ >= 0; });
            if (stop_) return;
            want = pre_want_; pre_want_ = -1;
        }
        // Read ahead the next layers that still live on disk so the SSD works while the CPU computes.
        for (int i = want; i < want + 3 && i < (int)layers_.size(); i++) {
            Layer& L = layers_[i];
            if (L.state != TIER_DISK || !L.bytes()) continue;
            if (pf) { MemRange e{(PVOID)L.lo, L.bytes()}; pf(GetCurrentProcess(), 1, &e, 0); }
        }
    }
}

void Model::unload() {
    if (!loaded_ && !g_.base) return;
    for (auto& p : parked_) cuda().host_free(p.host);
    parked_.clear(); parked_bytes_ = 0;
    if (plog_) { cuda().host_free(plog_); plog_ = nullptr; }
    if (plogA_) { cuda().host_free(plogA_); plogA_ = nullptr; }
    stream_release();
    stop_ = true;
    pre_cv_.notify_all();
    if (tier_th_.joinable()) tier_th_.join();
    if (pre_th_.joinable()) pre_th_.join();
    pool_.stop();
    cuda().sync();
    for (void* p : pins_) cuda().host_free(p);   // RAM layers' page-locked copies (nothing reads them any more)
    pins_.clear();
    auto fr = [](Lin& l) { uint64_t p = l.dptr.exchange(0); if (p) cuda().free(p); };
    fr(out_);
    dev_ok_ = false;
    cuda().graph_destroy(graph_); graph_ = nullptr;
    for (auto& kv : seg_graphs_) cuda().graph_destroy(kv.second);
    seg_graphs_.clear();
    for (uint64_t p : dev_allocs_) cuda().free(p);
    dev_allocs_.clear();
    dX_ = dXN_ = dQ_ = dK_ = dV_ = dATT_ = dF1_ = dF2_ = dT_ = dLOG_ = dSC_ = dCS_ = d_onorm_ = 0;
    for (auto& L : layers_) {
        for (Lin* l : L.lins()) fr(*l);
        for (uint64_t* p : {&L.d_kc, &L.d_vc, &L.d_ks, &L.d_vs}) { if (*p) cuda().free(*p); *p = 0; }
        L.kv_cap = 0;
    }
    layers_.clear();
    out_.t = nullptr; out_state_ = TIER_DISK;
    if (dLOGA_) { cuda().free(dLOGA_); dLOGA_ = 0; } loga_rows_ = 0;
    if (dW16_) { cuda().free(dW16_); dW16_ = 0; } w16_cap_ = 0;
    kc_.clear(); kc_.shrink_to_fit(); vc_.clear(); vc_.shrink_to_fit();
    x_.clear(); xn_.clear(); q_.clear(); k_.clear(); v_.clear(); att_.clear(); ff1_.clear(); ff2_.clear(); tmp_.clear();
    bufn_ = 0; gpu_bytes_ = 0; ram_bytes_ = 0; n_past = 0;
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0);
    g_.close();
    if (loaded_) s_loaded--;
    loaded_ = false;
}

bool Model::park() {
    if (!loaded_ || !parked_.empty() || !fully_on_gpu()) return false;
    for (double t0 = now_sec(); migrating_ && now_sec() - t0 < 30;) Sleep(20);
    if (migrating_) return false;
    std::vector<Lin*> ls;
    for (auto& L : layers_) for (Lin* l : L.lins()) if (l->dptr.load()) ls.push_back(l);
    if (out_.dptr.load()) ls.push_back(&out_);
    size_t need = 0;
    for (Lin* l : ls) { size_t n = cuda().alloc_size(l->dptr.load()); if (!n) return false; need += n; }
    MEMORYSTATUSEX ms{sizeof(ms)}; GlobalMemoryStatusEx(&ms);
    if (ms.ullAvailPhys < need + (2ull << 30)) return false;   // keep 2 GB of RAM for everything else
    cuda().sync();
    for (Lin* l : ls) {
        uint64_t d = l->dptr.load(); size_t n = cuda().alloc_size(d);
        void* h = cuda().host_alloc(n);
        if (!h || !cuda().dtoh(h, d, n)) { cuda().host_free(h); wake(); return false; }
        parked_.push_back({l, h, n}); parked_bytes_ += (int64_t)n;
        l->dptr.store(0); cuda().free(d);
    }
    // Captured graphs hold the old addresses. The KV cache shrinks to 256 positions (a null cache would mean
    // "this layer is not on the GPU"); it grows again as the next conversation needs.
    cuda().graph_destroy(graph_); graph_ = nullptr;
    for (auto& kv : seg_graphs_) cuda().graph_destroy(kv.second);
    seg_graphs_.clear();
    {
        std::lock_guard<std::mutex> kl(kv_m_);
        const size_t kvd = (size_t)hp.n_kv * hp.hd, eb = kvq8_ ? 1 : 2, per[4] = {kvd * eb, kvd * eb, (size_t)hp.n_kv * 4, (size_t)hp.n_kv * 4};
        const int nbuf = kvq8_ ? 4 : 2, cap = std::min(ctx, 256);
        for (auto& L : layers_) {
            if (!L.d_kc || L.kv_cap <= cap) continue;
            uint64_t* cur[4] = {&L.d_kc, &L.d_vc, &L.d_ks, &L.d_vs};
            uint64_t nb[4] = {}; bool all = true;
            for (int i = 0; i < nbuf && all; i++) all = (nb[i] = cuda().alloc((size_t)cap * per[i])) != 0;
            if (!all) { for (int i = 0; i < nbuf; i++) cuda().free(nb[i]); continue; }   // keep the big cache
            for (int i = 0; i < nbuf; i++) { cuda().free(*cur[i]); *cur[i] = nb[i]; }
            L.kv_cap = cap;
        }
        kv_want_ = 0;
    }
    n_past = 0;
    return true;
}
bool Model::wake() {
    while (!parked_.empty()) {
        Parked& p = parked_.back();
        uint64_t d = cuda().alloc(p.bytes);
        if (!d) return false;
        if (!cuda().htod(d, p.host, p.bytes)) { cuda().free(d); return false; }
        p.l->dptr.store(d);
        cuda().host_free(p.host); parked_bytes_ -= (int64_t)p.bytes;
        parked_.pop_back();
    }
    return true;
}

void Model::ensure_buffers(int n) {
    if (n <= bufn_) return;
    bufn_ = n;
    size_t d = hp.n_embd, qd = (size_t)hp.n_head * hp.hd, kvd = (size_t)hp.n_kv * hp.hd, ff = hp.n_ff;
    x_.resize(n * d); xn_.resize(n * d); q_.resize(n * qd); k_.resize(n * kvd); v_.resize(n * kvd);
    att_.resize(n * qd); ff1_.resize(n * ff * 2); ff2_.resize(n * ff);
    moe_x_.resize(n * d); router_.resize((size_t)n * std::max(1, hp.n_expert));
    tmp_.resize(n * std::max({d, qd + 2 * kvd, 2 * ff}));
    logits_.resize(hp.n_vocab);
    qbuf_.resize(n * (std::max({d, qd, ff}) / 32 + 1));
    if (hp.mla_rank) {
        const size_t nh = hp.n_head;
        ml1_.resize(n * nh * std::max(hp.mla_nope + hp.n_rot, hp.mla_v)); ml2_.resize(n * (size_t)(hp.mla_rank + hp.n_rot));
        ml3_.resize(n * (size_t)std::max(hp.mla_rank, hp.mla_qlora)); ml4_.resize(n * nh * (hp.mla_nope + hp.mla_v));
    }
}

static double g_cpu_layer_t = 0, g_cpu_wait_t = 0;   // ITHACA_CPUPROF: time in CPU layers, waiting for the GPU part

void Model::matmul(Lin& w, const float* X, int n, float* Y) {
    uint64_t dp = w.dptr.load(std::memory_order_acquire);
    if (dp && cuda().matmul(dp, w.gqoff, w.gkind, X, n, w.cols, w.rows, Y)) return;
    static const bool prof = getenv("ITHACA_CPUPROF") != nullptr;
    const double t0 = prof ? now_sec() : 0;
    matmul_raw(w.t->type, w.t->data, w.rows, w.cols, X, n, Y);
    if (prof && n == 1) {   // decode on the CPU: matmul time and the bytes it read, against the whole step
        static double tm = 0, by = 0, tlast = 0, tstep = 0; static int calls = 0;
        tm += now_sec() - t0; by += (double)gtype_row_bytes(w.t->type, w.cols) * w.rows;
        if (++calls % 2000 == 0) { const double now = now_sec(); if (tlast) tstep = now - tlast; tlast = now;
            fprintf(stderr, "[cpu] matmuls %.0f%% of the time, %.1f GB/s while in them; CPU layers %.0f%% (of it waiting for the GPU part %.0f%%)\n", tstep > 0 ? 100 * tm / tstep : 0, by / tm / 1e9,
                    tstep > 0 ? 100 * g_cpu_layer_t / tstep : 0, tstep > 0 ? 100 * g_cpu_wait_t / tstep : 0); tm = by = 0; g_cpu_layer_t = g_cpu_wait_t = 0; }
    }
}

// One row of a quantized matrix against an activation prepared for its type (K-quants: BQ8K, Q4_0 / Q8_0: BQ8,
// anything else: floats, expanded into buf).
static float row_dot(int type, const uint8_t* wr, int cols, const BQ8K* qk, const BQ8* q8, const float* xf, float* buf) {
    if (qk) return dot_k(type, wr, qk, cols / 256);
    if (q8) return type == GT_Q4_0 ? dot_q4_0(wr, q8, cols / 32) : dot_q8_0(wr, q8, cols / 32);
    if (type == GT_F32) return dot_f32((const float*)wr, xf, cols);
    dequant_row(type, wr, buf, cols);
    return dot_f32(buf, xf, cols);
}

// Several matrices over the same input on the CPU (q, k, v; gate, up): the input quantized once per kind of dot
// product and all their rows in one job, instead of one job (and one quantization) each.
void Model::matmul_many(int cnt, Lin* const* w, float* const* Y, const float* X, int n) {
    bool cpu = !getenv("ITHACA_NO_MANY");
    for (int i = 0; i < cnt; i++) cpu = cpu && !w[i]->dptr.load() && w[i]->t && w[i]->cols == w[0]->cols;
    if (!cpu) { for (int i = 0; i < cnt; i++) matmul(*w[i], X, n, Y[i]); return; }
    const int cols = w[0]->cols;
    int mode[4]; int64_t start[5] = {0};
    bool needk = false, need8 = false;
    for (int i = 0; i < cnt; i++) {
        const int ty = w[i]->t->type;
        mode[i] = has_dot_k(ty) && cols % 256 == 0 && !getenv("ITHACA_NO_KDOT") ? 1 : ty == GT_Q4_0 || ty == GT_Q8_0 ? 2 : 0;
        needk |= mode[i] == 1; need8 |= mode[i] == 2;
        start[i + 1] = start[i] + w[i]->rows;
    }
    if (needk) { const int nb = cols / 256; if (qbk_.size() < (size_t)n * nb) qbk_.resize((size_t)n * nb); for (int t = 0; t < n; t++) quantize_act_k(X + (size_t)t * cols, qbk_.data() + (size_t)t * nb, cols); }
    if (need8) { const int nb = cols / 32; if (qbuf_.size() < (size_t)n * nb) qbuf_.resize((size_t)n * nb); for (int t = 0; t < n; t++) quantize_act(X + (size_t)t * cols, qbuf_.data() + (size_t)t * nb, cols); }
    pool_.run(start[cnt], 16, [&](int64_t b, int64_t e, int tid) {
        float* buf = scratch_[tid].data();
        int m = 0;
        for (int64_t r = b; r < e; r++) {
            while (r >= start[m + 1]) m++;
            const int ty = w[m]->t->type, rows = w[m]->rows; const int64_t rr = r - start[m];
            const uint8_t* wr = w[m]->t->data + rr * gtype_row_bytes(ty, cols);
            for (int t = 0; t < n; t++)
                Y[m][(size_t)t * rows + rr] = row_dot(ty, wr, cols, mode[m] == 1 ? qbk_.data() + (size_t)t * (cols / 256) : nullptr,
                                                       mode[m] == 2 ? qbuf_.data() + (size_t)t * (cols / 32) : nullptr, X + (size_t)t * cols, buf);
        }
    });
}

void Model::matmul_raw(int type, const uint8_t* base, int rows, int cols, const float* X, int n, float* Y) {
    const size_t rb = gtype_row_bytes(type, cols);
    if (type == GT_Q4_0 || type == GT_Q8_0) {
        const int nb = cols / 32;
        for (int t = 0; t < n; t++) quantize_act(X + (size_t)t * cols, qbuf_.data() + (size_t)t * nb, cols);
        const BQ8* qb = qbuf_.data();
        pool_.run(rows, 16, [&](int64_t b, int64_t e, int) {
            for (int64_t r = b; r < e; r++) {
                const uint8_t* wr = base + r * rb;
                for (int t = 0; t < n; t++)
                    Y[(size_t)t * rows + r] = type == GT_Q4_0 ? dot_q4_0(wr, qb + (size_t)t * nb, nb) : dot_q8_0(wr, qb + (size_t)t * nb, nb);
            }
        });
        return;
    }
    if (has_dot_k(type) && cols % 256 == 0 && !getenv("ITHACA_NO_KDOT")) {   // K-quants: int8 dot products on the blocks as stored
        const int nb = cols / 256;
        if (qbk_.size() < (size_t)n * nb) qbk_.resize((size_t)n * nb);
        for (int t = 0; t < n; t++) quantize_act_k(X + (size_t)t * cols, qbk_.data() + (size_t)t * nb, cols);
        const BQ8K* qb = qbk_.data();
        pool_.run(rows, 16, [&](int64_t b, int64_t e, int) {
            for (int64_t r = b; r < e; r++) {
                const uint8_t* wr = base + r * rb;
                for (int t = 0; t < n; t++) Y[(size_t)t * rows + r] = dot_k(type, wr, qb + (size_t)t * nb, nb);
            }
        });
        return;
    }
    pool_.run(rows, 16, [&](int64_t b, int64_t e, int tid) {
        float* buf = scratch_[tid].data();
        for (int64_t r = b; r < e; r++) {
            const float* wr;
            if (type == GT_F32) wr = (const float*)(base + r * rb);
            else { dequant_row(type, base + r * rb, buf, cols); wr = buf; }
            for (int t = 0; t < n; t++) Y[(size_t)t * rows + r] = dot_f32(wr, X + (size_t)t * cols, cols);
        }
    });
}

void Model::rmsnorm(const float* x, const float* w, float* y, int n, int dim) {
    for (int t = 0; t < n; t++) {
        const float* a = x + (size_t)t * dim; float* o = y + (size_t)t * dim;
        float ss = dot_f32(a, a, dim);
        float s = 1.0f / std::sqrt(ss / dim + hp.eps);
        for (int i = 0; i < dim; i++) o[i] = a[i] * s * w[i];
    }
}

void Model::rope(float* x, int nheads, int pos, bool swa) {
    int half = hp.n_rot / 2;
    float cs[512], sn[512];
    const std::vector<float>& f = swa ? inv_freq_swa_ : inv_freq_;
    for (int i = 0; i < half; i++) { float th = pos * f[i]; cs[i] = std::cos(th); sn[i] = std::sin(th); }
    for (int h = 0; h < nheads; h++) {
        float* v = x + (size_t)h * hp.hd;
        for (int i = 0; i < half; i++) {
            int i0 = hp.neox ? i : 2 * i, i1 = hp.neox ? i + half : 2 * i + 1;
            float a = v[i0], b = v[i1];
            v[i0] = a * cs[i] - b * sn[i];
            v[i1] = a * sn[i] + b * cs[i];
        }
    }
}


uint64_t Model::dev_vec(const std::vector<float>& v) {
    if (v.empty()) return 0;
    uint64_t p = cuda().alloc_upload(v.data(), v.size() * 4);
    if (p) dev_allocs_.push_back(p);
    return p;
}

bool Model::alloc_dev_buffers() {
    size_t B = gpu_batch_, d = hp.n_embd, qd = (size_t)hp.n_head * hp.hd, kvd = (size_t)hp.n_kv * hp.hd, ff = hp.n_ff;
    size_t tmax = std::max({d, qd + 2 * kvd, 2 * ff});
    struct { uint64_t* p; size_t n; } bufs[] = {
        {&dX_, B * d}, {&dXN_, B * d}, {&dQ_, B * qd}, {&dK_, B * kvd}, {&dV_, B * kvd}, {&dATT_, B * qd},
        {&dF1_, B * ff}, {&dF2_, B * ff}, {&dT_, B * tmax}, {&dLOG_, (size_t)hp.n_vocab},
        {&dSC_, (size_t)sc_rows_ * hp.n_head * (size_t)ctx}, {&dCS_, B * (size_t)hp.n_rot}, {&dCS2_, B * (size_t)hp.n_rot}, {&dPOS_, 4},
        {&dR_, B * (size_t)std::max(1, hp.n_expert)}, {&dG_, B * d}, {&dIdx_, B * (size_t)std::max(1, hp.n_expert_used)}, {&dWt_, B * (size_t)std::max(1, hp.n_expert_used)},
        {&dPM_, (size_t)hp.n_head * 16 * 8}, {&dPL_, (size_t)hp.n_head * 16 * 8}, {&dPO_, (size_t)hp.n_head * 16 * 8 * hp.hd}};   // up to 8 tokens (draft checks)
    if (hp.mla_rank) {
        const size_t nh = hp.n_head;
        struct { uint64_t* p; size_t n; } mb[] = {{&dML1_, B * nh * std::max(hp.mla_nope + hp.n_rot, hp.mla_v)}, {&dML2_, B * (hp.mla_rank + hp.n_rot)}, {&dML3_, B * std::max(hp.mla_rank, hp.mla_qlora)}};
        for (auto& b : mb) { *b.p = cuda().alloc(b.n * 4); if (!*b.p) return false; dev_allocs_.push_back(*b.p); }
    }
    if (recurrent_) {
        const size_t xbc = hp.ssm_inner + 2 * hp.ssm_groups * hp.ssm_state, tot = std::max<size_t>(hp.ssm_inner + xbc + hp.ssm_heads, 3 * d);
        struct { uint64_t* p; size_t n; } sb[] = {{&dZX_, B * tot}, {&dXC_, B * std::max<size_t>(xbc, 1)}, {&dSY_, B * std::max<size_t>(hp.ssm_inner, d)}};
        for (auto& b : sb) { *b.p = cuda().alloc(b.n * 4); if (!*b.p) return false; dev_allocs_.push_back(*b.p); }
    }
    if (hp.n_expert > 0) {   // grouped expert matmuls for prompts: every (token, expert) row at once
        const size_t R = B * (size_t)std::max(1, hp.n_expert_used), fe = hp.n_ff_exp;
        struct { uint64_t* p; size_t n; } moe[] = {{&dMG_, R * d}, {&dMF1_, R * fe}, {&dMF2_, R * fe}, {&dMT_, R * d}, {&dOff_, (size_t)hp.n_expert + 1}, {&dSI_, R}, {&dSW_, R}, {&dInv_, R}};
        for (auto& b : moe) { *b.p = cuda().alloc(b.n * 4); if (*b.p) dev_allocs_.push_back(*b.p); }
        if (!dMG_ || !dMF1_ || !dMF2_ || !dMT_ || !dOff_ || !dSI_ || !dSW_ || !dInv_) dMG_ = 0;   // the per-expert loop still works
    }
    for (auto& b : bufs) {
        *b.p = cuda().alloc(b.n * 4);
        if (!*b.p) return false;
        dev_allocs_.push_back(*b.p);
    }
    return cuda().reserve_act(B * std::max({d, qd, ff}));
}

bool Model::all_gpu() const {
    if (out_state_ != TIER_GPU) return false;
    for (auto& L : layers_) if (L.state != TIER_GPU) return false;
    return true;
}

void Model::fill_cs(int n) {
    int half = hp.n_rot / 2;
    cs_.resize((size_t)n * half * 2);
    cs2_.resize(hp.swa_window ? cs_.size() : 0);
    for (int t = 0; t < n; t++)
        for (int i = 0; i < half; i++) {
            float th = (n_past + t) * inv_freq_[i];
            cs_[((size_t)t * half + i) * 2] = std::cos(th);
            cs_[((size_t)t * half + i) * 2 + 1] = std::sin(th);
            if (!cs2_.empty()) {
                float t2 = (n_past + t) * inv_freq_swa_[i];
                cs2_[((size_t)t * half + i) * 2] = std::cos(t2);
                cs2_[((size_t)t * half + i) * 2 + 1] = std::sin(t2);
            }
        }
}

// Top-k routing: softmax over all experts, keep the k best (renormalized when the model says so).
void Model::route(const float* lg, int n, std::vector<std::vector<std::pair<int, float>>>& pe) {
    const int E = hp.n_expert, K = std::min(hp.n_expert_used, hp.n_expert);
    pe.assign(E, {});
    std::vector<std::pair<float, int>> p(E);
    for (int t = 0; t < n; t++) {
        const float* l = lg + (size_t)t * E;
        float mx = *std::max_element(l, l + E), s = 0;
        for (int e = 0; e < E; e++) { p[e] = {std::exp(l[e] - mx), e}; s += p[e].first; }
        std::partial_sort(p.begin(), p.begin() + K, p.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        float ws = 0;
        for (int k = 0; k < K; k++) ws += p[k].first;
        const float norm = hp.expert_norm ? ws : s;
        for (int k = 0; k < K; k++) pe[p[k].second].push_back({t, p[k].first / norm});
    }
}

static inline float act_silu(float x) { return x / (1.0f + std::exp(-x)); }
void Model::post_logits(float* v, size_t n) const {
    if (hp.logit_scale != 1.f) for (size_t i = 0; i < n; i++) v[i] /= hp.logit_scale;
    if (hp.final_softcap > 0) for (size_t i = 0; i < n; i++) v[i] = hp.final_softcap * std::tanh(v[i] / hp.final_softcap);
}

// Mamba-2 (Granite 4.0 H) on the CPU, token by token: in-projection to (z, xBC, dt); causal depthwise conv over xBC
// with the last conv_kernel - 1 inputs kept as state, SiLU; per head the scan S = exp(dt A) S + dt x B^T, y = S C + D x;
// y * silu(z), RMS-normed per group, out-projection. Follows llama.cpp's build_mamba2_layer (MIT, the ggml authors).
// Qwen3.5 Gated DeltaNet on the CPU (same math as k_dnet): conv over [q | k | v] (no bias) + SiLU; per value head h
// (key head h % groups): S *= exp(A softplus(alpha + dt bias)); delta = (v - S^T k) sigmoid(beta); S += k delta^T;
// o = S^T q (q, k L2-normed, q / sqrt(dk)); o RMS-normed * w * silu(z); out-projection. After the HF Qwen3-Next reference.
void Model::dnet_cpu(Layer& L, int n) {
    const int dk = hp.ssm_state, nk = hp.ssm_groups, nh = hp.ssm_heads, dv = hp.ssm_inner / nh, ck = hp.ssm_conv, C = 2 * nk * dk + hp.ssm_inner;
    std::vector<float> qkv((size_t)n * C), z((size_t)n * hp.ssm_inner), al((size_t)n * nh), be((size_t)n * nh), y((size_t)n * hp.ssm_inner), xc(C);
    {
        Lin* ws[4] = {&L.ssm_in, &L.dn_z, &L.dn_a, &L.dn_b}; float* ys[4] = {qkv.data(), z.data(), al.data(), be.data()};
        matmul_many(4, ws, ys, xn_.data(), n);
    }
    for (int t = 0; t < n; t++) {
        const float* xb = &qkv[(size_t)t * C];
        for (int c = 0; c < C; c++) {
            const float* w = &L.conv_w[(size_t)c * ck];
            float s = w[ck - 1] * xb[c];
            for (int k = 0; k < ck - 1; k++) s += w[k] * L.conv_st[(size_t)k * C + c];
            for (int k = 0; k < ck - 2; k++) L.conv_st[(size_t)k * C + c] = L.conv_st[(size_t)(k + 1) * C + c];
            L.conv_st[(size_t)(ck - 2) * C + c] = xb[c];
            xc[c] = act_silu(s);
        }
        for (int h = 0; h < 2 * nk; h++) {   // L2 norm of every q and k head
            float* v = &xc[(size_t)h * dk]; float ss = 0; for (int i = 0; i < dk; i++) ss += v[i] * v[i];
            const float r = 1.f / std::sqrt(ss + 1e-6f) * (h < nk ? 1.f / std::sqrt((float)dk) : 1.f);
            for (int i = 0; i < dk; i++) v[i] *= r;
        }
        float* yt = &y[(size_t)t * hp.ssm_inner];
        pool_.run(nh, 1, [&](int64_t h0, int64_t h1, int) {
            for (int64_t h = h0; h < h1; h++) {
                const int kh = (int)(h % nk);   // the GGUF orders value heads so they tile over the key heads
                const float* q = &xc[(size_t)kh * dk]; const float* k = &xc[(size_t)(nk + kh) * dk]; const float* v = &xc[(size_t)2 * nk * dk + h * dv];
                float a = al[(size_t)t * nh + h] + L.ssm_dtb[h]; a = a > 20.f ? a : std::log1p(std::exp(a));
                const float eg = std::exp(L.ssm_a[h] * a), beta = 1.f / (1.f + std::exp(-be[(size_t)t * nh + h]));
                float* S = &L.ssm_st[(size_t)h * dk * dv];   // [i key][j value]
                float* o = yt + h * dv; float ss = 0;
                float kv[512], dl[512];   // row-wise over S so the inner loops are contiguous (dv <= 512)
                for (int j = 0; j < dv; j++) { kv[j] = 0; o[j] = 0; }
                for (int i = 0; i < dk; i++) { float* Si = S + (size_t)i * dv; const float ki = k[i]; for (int j = 0; j < dv; j++) { Si[j] *= eg; kv[j] += Si[j] * ki; } }
                for (int j = 0; j < dv; j++) dl[j] = (v[j] - kv[j]) * beta;
                for (int i = 0; i < dk; i++) { float* Si = S + (size_t)i * dv; const float ki = k[i], qi = q[i]; for (int j = 0; j < dv; j++) { Si[j] += ki * dl[j]; o[j] += Si[j] * qi; } }
                for (int j = 0; j < dv; j++) ss += o[j] * o[j];
                const float r = 1.f / std::sqrt(ss / dv + hp.eps);
                for (int j = 0; j < dv; j++) o[j] *= r * L.ssm_norm[j] * act_silu(z[(size_t)t * hp.ssm_inner + h * dv + j]);
            }
        });
    }
    matmul(L.ssm_out, y.data(), n, tmp_.data());
}

void Model::dnet_gpu(Layer& L, int n, bool same_x) {
    CudaTier& cu = cuda();
    unsigned un = n, dk = hp.ssm_state, nk = hp.ssm_groups, nh = hp.ssm_heads, C = 2 * nk * dk + hp.ssm_inner, hpk = 0, zero = 0;   // hpk 0: value head h uses key head h % nk
    float eps = hp.eps;
    uint64_t dAl = dF2_, dBe = dF2_ + (uint64_t)gpu_batch_ * nh * 4;
    mmq(L.ssm_in.dptr.load(), L.ssm_in.gqoff, L.ssm_in.gkind, dXN_, n, L.ssm_in.cols, L.ssm_in.rows, dZX_, same_x);
    mmq(L.dn_z.dptr.load(), L.dn_z.gqoff, L.dn_z.gkind, dXN_, n, L.dn_z.cols, L.dn_z.rows, dF1_, true);
    cu.matmul_dev(L.dn_a.dptr.load(), L.dn_a.gqoff, L.dn_a.gkind, dXN_, n, L.dn_a.cols, L.dn_a.rows, dAl);
    cu.matmul_dev(L.dn_b.dptr.load(), L.dn_b.gqoff, L.dn_b.gkind, dXN_, n, L.dn_b.cols, L.dn_b.rows, dBe);
    cu.launch(CudaTier::SSM_CONV, (C + 255) / 256, 1, 256, {&dZX_, &L.d_convw, &L.d_convb, &L.d_convst, &dXC_, &un, &C, &C, &zero});
    cu.launch(CudaTier::DNET, nh, 1, 128, {&dXC_, &dF1_, &dAl, &dBe, &L.d_ssma, &L.d_dtb, &L.d_ssmnorm, &L.d_ssmst, &dSY_, &un, &C, &nk, &hpk, &nh, &eps});
    mmq(L.ssm_out.dptr.load(), L.ssm_out.gqoff, L.ssm_out.gkind, dSY_, n, L.ssm_out.cols, L.ssm_out.rows, dT_);
}

// LFM2 short convolution: (b, c, x) = in_proj(x); v = b * x; y = c * conv3(v) over the last 3 tokens; out_proj(y).
void Model::sconv_cpu(Layer& L, int n) {
    const int d = hp.n_embd;
    std::vector<float> bcx((size_t)n * 3 * d), y((size_t)n * d);
    matmul(L.ssm_in, xn_.data(), n, bcx.data());
    for (int t = 0; t < n; t++) {
        const float* r = &bcx[(size_t)t * 3 * d];
        for (int c = 0; c < d; c++) {
            const float v = r[c] * r[2 * d + c], *w = &L.conv_w[(size_t)c * 3];
            const float o = w[0] * L.conv_st[c] + w[1] * L.conv_st[d + c] + w[2] * v;
            L.conv_st[c] = L.conv_st[d + c]; L.conv_st[d + c] = v;
            y[(size_t)t * d + c] = r[d + c] * o;
        }
    }
    matmul(L.ssm_out, y.data(), n, tmp_.data());
}

void Model::mamba_cpu(Layer& L, int n) {
    const int di = hp.ssm_inner, ds = hp.ssm_state, ng = hp.ssm_groups, nh = hp.ssm_heads, hdim = di / nh, ck = hp.ssm_conv;
    const int xbc = di + 2 * ng * ds, tot = di + xbc + nh, d = hp.n_embd;
    std::vector<float> zx((size_t)n * tot), y((size_t)n * di), xc(xbc);
    matmul(L.ssm_in, xn_.data(), n, zx.data());
    for (int t = 0; t < n; t++) {
        const float* z = &zx[(size_t)t * tot]; const float* xb = z + di; const float* dt = xb + xbc;
        for (int c = 0; c < xbc; c++) {
            const float* w = &L.conv_w[(size_t)c * ck];
            float s = L.conv_b[c] + w[ck - 1] * xb[c];
            for (int k = 0; k < ck - 1; k++) s += w[k] * L.conv_st[(size_t)k * xbc + c];
            for (int k = 0; k < ck - 2; k++) L.conv_st[(size_t)k * xbc + c] = L.conv_st[(size_t)(k + 1) * xbc + c];
            L.conv_st[(size_t)(ck - 2) * xbc + c] = xb[c];
            xc[c] = act_silu(s);
        }
        const float* xs = xc.data(); const float* B = xs + di; const float* C = B + ng * ds;
        float* yt = &y[(size_t)t * di];
        pool_.run(nh, 1, [&](int64_t h0, int64_t h1, int) {
            for (int64_t h = h0; h < h1; h++) {
                float v = dt[h] + L.ssm_dtb[h]; v = v > 20.f ? v : std::log1p(std::exp(v));
                const float dA = std::exp(v * L.ssm_a[h]); const int g = (int)(h / (nh / ng));
                const float* Bg = B + g * ds; const float* Cg = C + g * ds;
                for (int p = 0; p < hdim; p++) {
                    const int i = (int)h * hdim + p; const float xv = xs[i]; float* S = &L.ssm_st[(size_t)i * ds]; float acc = 0;
                    for (int k = 0; k < ds; k++) { S[k] = S[k] * dA + v * xv * Bg[k]; acc += S[k] * Cg[k]; }
                    yt[i] = acc + L.ssm_d[h] * xv;
                }
            }
        });
        for (int i = 0; i < di; i++) yt[i] *= act_silu(z[i]);
        const int gs = di / ng;
        for (int g = 0; g < ng; g++) {
            float ss = 0; for (int i = 0; i < gs; i++) ss += yt[g * gs + i] * yt[g * gs + i];
            const float r = 1.f / std::sqrt(ss / gs + hp.eps);
            for (int i = 0; i < gs; i++) yt[g * gs + i] *= r * L.ssm_norm[g * gs + i];
        }
    }
    (void)d;
    matmul(L.ssm_out, y.data(), n, tmp_.data());
}
// gpt-oss: gate clamped to <= 7, up to [-7, 7]; gate * sigmoid(1.702 gate) * (up + 1)
static inline float act_oai(float g, float u) { g = std::min(g, 7.f); u = std::min(7.f, std::max(-7.f, u)); return g / (1.f + std::exp(-1.702f * g)) * (u + 1.f); }
static inline float act_gelu(float x) { return 0.5f * x * (1.f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

// Mixture-of-experts FFN on the CPU: tokens are grouped per expert so each expert's weights are read once.
void Model::moe_cpu(Layer& L, int n) {
    const int d = hp.n_embd, ff = hp.n_ff_exp;
    matmul(L.gate_inp, xn_.data(), n, router_.data());
    if (!L.b_inp.empty()) for (int t = 0; t < n; t++) for (int e = 0; e < hp.n_expert; e++) router_[(size_t)t * hp.n_expert + e] += L.b_inp[e];
    std::vector<std::vector<std::pair<int, float>>> pe;
    route(router_.data(), n, pe);
    auto bias = [&](const std::vector<float>& b, int e, float* y, int c, int w) { if (!b.empty()) for (int i = 0; i < c; i++) for (int j = 0; j < w; j++) y[(size_t)i * w + j] += b[(size_t)e * w + j]; };
    const size_t eg = gtype_row_bytes(L.gate_exps.t->type, d) * ff, eu = gtype_row_bytes(L.up_exps.t->type, d) * ff,
                 ed = gtype_row_bytes(L.down_exps.t->type, ff) * d;
    if (n <= 4 && !getenv("ITHACA_NO_MOEBATCH")) {
        // A few tokens (decoding): the input quantized once, then one job for the gate and up rows of every chosen
        // expert and one for their down rows, instead of three small jobs (and three quantizations) per expert.
        struct Task { int e, t, slot; };   // slot: this (expert, token)'s row in the scratch buffers
        std::vector<Task> tk;
        for (int e = 0; e < hp.n_expert; e++) for (auto& pr : pe[e]) tk.push_back({e, pr.first, (int)tk.size()});
        const int S = (int)tk.size();
        if (!S) return;
        const int tg = L.gate_exps.t->type, tu = L.up_exps.t->type, td = L.down_exps.t->type;
        auto prep = [&](int type, int cols, const float* x, int rows, std::vector<BQ8K>& qk, std::vector<BQ8>& q8) {
            if (has_dot_k(type) && cols % 256 == 0 && !getenv("ITHACA_NO_KDOT")) { qk.resize((size_t)rows * cols / 256); for (int r = 0; r < rows; r++) quantize_act_k(x + (size_t)r * cols, qk.data() + (size_t)r * cols / 256, cols); return 1; }
            if (type == GT_Q4_0 || type == GT_Q8_0) { q8.resize((size_t)rows * cols / 32); for (int r = 0; r < rows; r++) quantize_act(x + (size_t)r * cols, q8.data() + (size_t)r * cols / 32, cols); return 2; }
            return 0;
        };
        std::vector<BQ8K> xk, xk2, hk; std::vector<BQ8> x8, x82, h8;
        const int mg = prep(tg, d, xn_.data(), n, xk, x8), mu = tu == tg ? mg : prep(tu, d, xn_.data(), n, xk2, x82);
        const std::vector<BQ8K>& xku = tu == tg ? xk : xk2; const std::vector<BQ8>& x8u = tu == tg ? x8 : x82;
        std::vector<float> g((size_t)S * ff), u((size_t)S * ff), h((size_t)S * ff), o((size_t)S * d);
        pool_.run((int64_t)S * ff * 2, 64, [&](int64_t b, int64_t e_, int tid) {
            float* buf = scratch_[tid].data();
            for (int64_t i = b; i < e_; i++) {
                const int up = i >= (int64_t)S * ff; const int64_t j = up ? i - (int64_t)S * ff : i;
                const Task& T = tk[j / ff]; const int r = (int)(j % ff);
                const int type = up ? tu : tg, m = up ? mu : mg;
                const uint8_t* wr = (up ? L.up_exps.t->data + T.e * eu : L.gate_exps.t->data + T.e * eg) + (size_t)r * gtype_row_bytes(type, d);
                const BQ8K* qk = m == 1 ? (up ? xku : xk).data() + (size_t)T.t * (d / 256) : nullptr;
                const BQ8* q8 = m == 2 ? (up ? x8u : x8).data() + (size_t)T.t * (d / 32) : nullptr;
                (up ? u : g)[(size_t)T.slot * ff + r] = row_dot(type, wr, d, qk, q8, xn_.data() + (size_t)T.t * d, buf);
            }
        });
        for (auto& T : tk) {
            bias(L.b_gate, T.e, &g[(size_t)T.slot * ff], 1, ff); bias(L.b_up, T.e, &u[(size_t)T.slot * ff], 1, ff);
            float* hh = &h[(size_t)T.slot * ff]; const float* gg = &g[(size_t)T.slot * ff]; const float* uu = &u[(size_t)T.slot * ff];
            if (hp.oai) for (int i = 0; i < ff; i++) hh[i] = act_oai(gg[i], uu[i]);
            else { memcpy(hh, gg, ff * 4); act_mul(hh, uu, ff, hp.gelu); }
        }
        const int mdn = prep(td, ff, h.data(), S, hk, h8);
        pool_.run((int64_t)S * d, 64, [&](int64_t b, int64_t e_, int tid) {
            float* buf = scratch_[tid].data();
            for (int64_t i = b; i < e_; i++) {
                const Task& T = tk[i / d]; const int r = (int)(i % d);
                const uint8_t* wr = L.down_exps.t->data + T.e * ed + (size_t)r * gtype_row_bytes(td, ff);
                o[(size_t)T.slot * d + r] = row_dot(td, wr, ff, mdn == 1 ? hk.data() + (size_t)T.slot * (ff / 256) : nullptr,
                                                    mdn == 2 ? h8.data() + (size_t)T.slot * (ff / 32) : nullptr, &h[(size_t)T.slot * ff], buf);
            }
        });
        for (int e = 0; e < hp.n_expert; e++)   // weighted sum, in the order the per-expert loop used
            for (size_t i = 0; i < pe[e].size(); i++) {
                const Task* T = nullptr;
                for (auto& q : tk) if (q.e == e && q.t == pe[e][i].first) { T = &q; break; }
                float* ob = &o[(size_t)T->slot * d];
                bias(L.b_down, e, ob, 1, d);
                const float w = pe[e][i].second * hp.res_scale * hp.exp_scale;
                float* xr = &x_[(size_t)pe[e][i].first * d];
                for (int j = 0; j < d; j++) xr[j] += w * ob[j];
            }
        return;
    }
    for (int e = 0; e < hp.n_expert; e++) {
        const int c = (int)pe[e].size();
        if (!c) continue;
        for (int i = 0; i < c; i++) memcpy(&moe_x_[(size_t)i * d], &xn_[(size_t)pe[e][i].first * d], d * 4);
        matmul_raw(L.gate_exps.t->type, L.gate_exps.t->data + e * eg, ff, d, moe_x_.data(), c, ff1_.data());
        matmul_raw(L.up_exps.t->type, L.up_exps.t->data + e * eu, ff, d, moe_x_.data(), c, ff2_.data());
        bias(L.b_gate, e, ff1_.data(), c, ff); bias(L.b_up, e, ff2_.data(), c, ff);
        if (hp.oai) for (size_t i = 0; i < (size_t)c * ff; i++) ff1_[i] = act_oai(ff1_[i], ff2_[i]);
        else act_mul(ff1_.data(), ff2_.data(), (size_t)c * ff, hp.gelu);
        matmul_raw(L.down_exps.t->type, L.down_exps.t->data + e * ed, d, ff, ff1_.data(), c, tmp_.data());
        bias(L.b_down, e, tmp_.data(), c, d);
        for (int i = 0; i < c; i++) {
            float w = pe[e][i].second * hp.res_scale * hp.exp_scale;
            float* xr = &x_[(size_t)pe[e][i].first * d]; const float* yr = &tmp_[(size_t)i * d];
            for (int j = 0; j < d; j++) xr[j] += w * yr[j];
        }
    }
}

// Expert slice of a stacked GPU weight: rows [e*R, (e+1)*R).
static void expert_slice(const Lin& l, int e, int ne, uint64_t& W, uint64_t& qoff) {
    const size_t nb = l.cols / 32, R = l.rows / ne, boff = (size_t)e * R * nb;
    if (l.gkind >= CudaTier::K_IQ) { W = l.dptr.load() + (uint64_t)e * R * gtype_row_bytes(l.t->type, l.cols); qoff = 0; return; }
    const size_t sbytes = CudaTier::scale_bytes(l.gkind, boff), qb = l.gkind == CudaTier::K_Q8_0 ? 32 : l.gkind == CudaTier::K_Q6 ? 24 : 16;
    W = l.dptr.load() + sbytes;
    qoff = l.gqoff + boff * qb - sbytes;
}

// Mixture-of-experts FFN on the GPU. Routing is read back to the host (one small sync per layer),
// then each used expert runs on its gathered tokens and scatters the weighted result into x.
void Model::moe_gpu(Layer& L, int n, bool same_x) {
    CudaTier& cu = cuda();
    const int E = hp.n_expert;
    unsigned d = hp.n_embd, ff = hp.n_ff_exp;
    cu.matmul_dev(L.gate_inp.dptr.load(), L.gate_inp.gqoff, L.gate_inp.gkind, dXN_, n, L.gate_inp.cols, L.gate_inp.rows, dR_, same_x && n < 16);
    if (L.d_binp) { unsigned ue = E; cu.ew(CudaTier::BIAS, (unsigned)n * E, {&dR_, &L.d_binp, &ue}); }
    auto act = [&](uint64_t a, uint64_t b, unsigned cnt) { cu.ew(hp.oai ? CudaTier::OAI : hp.gelu ? CudaTier::GELU : CudaTier::SILU, cnt, {&a, &b}); };
    if (n == 1) {
        // Decode: route on the device and run the K experts as slots of one launch each (graph-capturable).
        const int K = std::min(hp.n_expert_used, E);
        cu.topk(dR_, E, K, hp.expert_norm, hp.res_scale * hp.exp_scale, dIdx_, dWt_);
        cu.matmul_experts(L.gate_exps.dptr.load(), L.gate_exps.gqoff, L.gate_exps.gkind, dIdx_, K, dXN_, 1, 0, d, ff, dF1_, true);
        cu.matmul_experts(L.up_exps.dptr.load(), L.up_exps.gqoff, L.up_exps.gkind, dIdx_, K, dXN_, 1, 0, d, ff, dF2_, true);
        if (L.d_bgate) { cu.ew(CudaTier::XBIAS, K * ff, {&dF1_, &L.d_bgate, &dIdx_, &ff}); cu.ew(CudaTier::XBIAS, K * ff, {&dF2_, &L.d_bup, &dIdx_, &ff}); }
        act(dF1_, dF2_, K * ff);
        cu.matmul_experts(L.down_exps.dptr.load(), L.down_exps.gqoff, L.down_exps.gkind, dIdx_, K, dF1_, K, 1, ff, d, dT_);
        if (L.d_bdown) cu.ew(CudaTier::XBIAS, K * d, {&dT_, &L.d_bdown, &dIdx_, &d});
        cu.wsum(dX_, dT_, dWt_, K, d);
        return;
    }
    if (tc_prefill_ && dMG_ && moe_grouped(L, n, same_x)) return;
    cu.dtoh(router_.data(), dR_, (size_t)n * E * 4);
    std::vector<std::vector<std::pair<int, float>>> pe;
    route(router_.data(), n, pe);
    std::vector<uint32_t> idx; std::vector<float> w; std::vector<size_t> off(E + 1);
    for (int e = 0; e < E; e++) {
        off[e] = idx.size();
        for (auto& p : pe[e]) { idx.push_back(p.first); w.push_back(p.second * hp.res_scale * hp.exp_scale); }
    }
    off[E] = idx.size();
    if (idx.empty()) return;
    cu.htod_async(dIdx_, idx.data(), idx.size() * 4);
    cu.htod_async(dWt_, w.data(), w.size() * 4);
    for (int e = 0; e < E; e++) {
        unsigned c = (unsigned)(off[e + 1] - off[e]);
        if (!c) continue;
        uint64_t pI = dIdx_ + off[e] * 4, pW = dWt_ + off[e] * 4, W, q;
        cu.ew(CudaTier::GATHER, c * d, {&dXN_, &pI, &dG_, &d});
        expert_slice(L.gate_exps, e, E, W, q); mmq(W, q, L.gate_exps.gkind, dG_, c, d, ff, dF1_);
        expert_slice(L.up_exps, e, E, W, q); mmq(W, q, L.up_exps.gkind, dG_, c, d, ff, dF2_, true);
        if (L.d_bgate) {
            uint64_t bg = L.d_bgate + (uint64_t)e * ff * 4, bu = L.d_bup + (uint64_t)e * ff * 4;
            cu.ew(CudaTier::BIAS, c * ff, {&dF1_, &bg, &ff}); cu.ew(CudaTier::BIAS, c * ff, {&dF2_, &bu, &ff});
        }
        act(dF1_, dF2_, c * ff);
        expert_slice(L.down_exps, e, E, W, q); mmq(W, q, L.down_exps.gkind, dF1_, c, ff, d, dT_);
        if (L.d_bdown) { uint64_t bd = L.d_bdown + (uint64_t)e * d * 4; cu.ew(CudaTier::BIAS, c * d, {&dT_, &bd, &d}); }
        cu.ew(CudaTier::SCATTER, c * d, {&dX_, &dT_, &pI, &pW, &d});
    }
}

// Prompt MoE in one launch per matrix: routing and grouping on the GPU (no host round trip), every expert's rows
// gathered at once, grouped int8 matmuls (grid z = expert), one atomic scatter back into x.
bool Model::moe_grouped(Layer& L, int n, bool same_x0) {
    CudaTier& cu = cuda();
    const int E = hp.n_expert, K = std::min(hp.n_expert_used, E);
    unsigned d = hp.n_embd, ff = hp.n_ff_exp, tot = (unsigned)(n * K);
    // check first: the router kernel overwrites the logits, so a fallback after it would route wrongly.
    // IQ / MXFP4 experts: each stacked matrix goes to the Q8_0 layout once (scratch dW16_), then the same grouped kernels.
    auto native = [&](const Lin& l) { const int rk = raw_kind(l.gkind, l.cols); return rk > 0 && gx().can_group(rk); };
    auto ok_kind = [&](const Lin& l) { return native(l) || (l.gkind >= CudaTier::K_IQ ? gx().can_group(CudaTier::K_Q8_0) : gx().can_group(l.gkind)); };
    if (!ok_kind(L.gate_exps) || !ok_kind(L.up_exps) || !ok_kind(L.down_exps)) return false;
    for (const Lin* l : {&L.gate_exps, &L.up_exps, &L.down_exps})
        if (l->gkind >= CudaTier::K_IQ && !native(*l)) {
            const size_t nblk = (size_t)l->rows / E * std::min(E, kExpChunk) * (l->cols / 32), need = (nblk * 2 + 255) / 256 * 256 + nblk * 32;
            if (need > w16_cap_) { cu.sync(); if (dW16_) cu.free(dW16_); dW16_ = cu.alloc(need); w16_cap_ = dW16_ ? need : 0; }
            if (!dW16_) return false;
        }
    if (!cu.moe_route(dR_, n, E, K, hp.expert_norm, hp.res_scale * hp.exp_scale, dIdx_, dWt_, dOff_, dSI_, dSW_, dInv_)) return false;
    // gate / up read the tokens through the routing (dSI_: grouped row -> token) instead of a gathered copy
    static const bool no_idx = getenv("ITHACA_NO_MOEIDX") != nullptr;
    auto grouped = [&](const Lin& l, uint64_t x, unsigned K_, unsigned N, uint64_t y, bool same_x, uint64_t idx = 0) {
        const size_t nb = l.cols / 32, R = l.rows / E;
        if (native(l)) {   // Q3_K / MXFP4 / IQ4_NL: the stacked GGUF blocks as they are, one launch
            const uint64_t Wq = l.dptr.load();
            return gx().linear_quant_grouped(x, tot, K_, Wq, Wq, raw_kind(l.gkind, l.cols), N, y, dOff_, E, n, 0, R * gtype_row_bytes(l.t->type, l.cols), same_x, idx, n);
        }
        if (l.gkind >= CudaTier::K_IQ) {   // a few experts at a time through the Q8_0 scratch (rows come from the absolute offsets)
            const size_t rb = gtype_row_bytes(l.t->type, l.cols);
            for (int e0 = 0; e0 < E; e0 += kExpChunk) {
                const int c = std::min(kExpChunk, E - e0);
                const size_t nblk = (size_t)c * R * nb, qo = (nblk * 2 + 255) / 256 * 256;
                if (!cu.iq_to_q8(l.dptr.load() + (uint64_t)e0 * R * rb, l.gkind, l.cols, (int)(c * R), dW16_, dW16_ + qo) ||
                    !gx().linear_quant_grouped(x, tot, K_, dW16_, dW16_ + qo, CudaTier::K_Q8_0, N, y, dOff_ + (uint64_t)e0 * 4, c, n, R * nb * 2, R * nb * 32, same_x || e0 > 0, idx, n))
                    return false;
            }
            return true;
        }
        const size_t qb = l.gkind == CudaTier::K_Q8_0 ? 32 : l.gkind == CudaTier::K_Q6 ? 24 : 16;
        uint64_t S = l.dptr.load();
        return gx().linear_quant_grouped(x, tot, K_, S, S + l.gqoff, l.gkind, N, y, dOff_, E, n, CudaTier::scale_bytes(l.gkind, R * nb), R * nb * qb, same_x, idx, n);
    };
    if (no_idx) cu.ew(CudaTier::GATHER, tot * d, {&dXN_, &dSI_, &dMG_, &d});
    if (L.d_bgate) { unsigned ue = E; cu.ew(CudaTier::ROWEXP, tot, {&dIdx_, &dOff_, &ue}); }   // expert of each grouped row, for the biases
    if (no_idx ? !grouped(L.gate_exps, dMG_, d, ff, dMF1_, false) || !grouped(L.up_exps, dMG_, d, ff, dMF2_, true)
               : !grouped(L.gate_exps, dXN_, d, ff, dMF1_, same_x0, dSI_) || !grouped(L.up_exps, dXN_, d, ff, dMF2_, true, dSI_)) return false;
    if (L.d_bgate) { cu.ew(CudaTier::XBIAS, tot * ff, {&dMF1_, &L.d_bgate, &dIdx_, &ff}); cu.ew(CudaTier::XBIAS, tot * ff, {&dMF2_, &L.d_bup, &dIdx_, &ff}); }
    const bool fused = !hp.oai && gx().act_quantize(dMF1_, dMF2_, tot, ff, hp.gelu);
    if (!fused) cu.ew(hp.oai ? CudaTier::OAI : hp.gelu ? CudaTier::GELU : CudaTier::SILU, tot * ff, {&dMF1_, &dMF2_});
    if (!grouped(L.down_exps, dMF1_, ff, d, dMT_, fused)) return false;
    if (L.d_bdown) cu.ew(CudaTier::XBIAS, tot * d, {&dMT_, &L.d_bdown, &dIdx_, &d});
    if (!cu.moe_combine(dX_, dMT_, dInv_, dWt_, n, K, d)) cu.ew(CudaTier::SCATTER, tot * d, {&dX_, &dMT_, &dSI_, &dSW_, &d});
    return true;
}

// Grows every VRAM layer's KV buffers to hold `need` positions (doubling, capped at ctx).
// If VRAM is short, on_vram_short gets a chance to free memory (the app drops the draft model).
bool Model::ensure_kv(int need) {
    if (!dev_ok_) return true;
    std::lock_guard<std::mutex> kl(kv_m_);
    kv_want_ = std::max(kv_want_, need);
    const size_t kvd = (size_t)hp.n_kv * hp.hd;
    bool grew = false;
    for (auto& L : layers_) {
        if (!L.d_kc || L.kv_cap >= need) continue;
        int cap = std::min(ctx, std::max(need, L.kv_cap * 2));
        cap = std::min(ctx, (cap + 255) / 256 * 256);
        // K, V (and their scales when int8): bytes per position for each buffer
        const size_t eb = kvq8_ ? 1 : 2, per[4] = {kvd * eb, kvd * eb, (size_t)hp.n_kv * 4, (size_t)hp.n_kv * 4};
        uint64_t* cur[4] = {&L.d_kc, &L.d_vc, &L.d_ks, &L.d_vs};
        const int nbuf = kvq8_ ? 4 : 2;
        uint64_t nb[4] = {};
        for (int attempt = 0; attempt < 2; attempt++) {
            bool all = true;
            for (int i = 0; i < nbuf && all; i++) all = (nb[i] = cuda().alloc((size_t)cap * per[i])) != 0;
            if (all) break;
            for (int i = 0; i < nbuf; i++) if (nb[i]) { cuda().free(nb[i]); nb[i] = 0; }
            if (attempt || !on_vram_short || !on_vram_short()) return false;
        }
        for (int i = 0; i < nbuf; i++) cuda().dtod(nb[i], *cur[i], (size_t)L.kv_cap * per[i]);
        cuda().sync();
        for (int i = 0; i < nbuf; i++) { cuda().free(*cur[i]); *cur[i] = nb[i]; }
        L.kv_cap = cap;
        grew = true;
    }
    if (grew) {   // captured graphs hold the old KV pointers
        cuda().graph_destroy(graph_); graph_ = nullptr;
        for (auto& kv : seg_graphs_) cuda().graph_destroy(kv.second);
        seg_graphs_.clear();
    }
    return true;
}

int64_t Model::kv_bytes_gpu() const {
    int64_t b = 0;
    for (auto& L : layers_) if (L.d_kc) b += (int64_t)L.kv_cap * kv_pos_bytes();
    return b;
}
size_t Model::kv_pos_bytes() const {
    const size_t kvd = (size_t)hp.n_kv * hp.hd;
    return kvq8_ ? kvd * 2 + (size_t)hp.n_kv * 8 : kvd * 4;
}

void Model::rewind(int n) {
    if (recurrent_ && n < n_past) {   // a state can't be rolled back: start over
        n = 0;
        for (auto& L : layers_) {
            std::fill(L.conv_st.begin(), L.conv_st.end(), 0.f); std::fill(L.ssm_st.begin(), L.ssm_st.end(), 0.f);
            if (L.d_convst) cuda().zero(L.d_convst, L.conv_st.size() * 4);
            if (L.d_ssmst) cuda().zero(L.d_ssmst, L.ssm_st.size() * 4);
        }
    }
    if (n < n_past) n_past = n;
    for (auto& L : layers_) if (L.kv_dev > n) L.kv_dev = n;
}

// Mamba-2 on the GPU (same math as mamba_cpu): in-projection, conv (k_ssm_conv), scan (k_ssm_scan, the state stays in
// VRAM), gate + group norm (k_ssm_gnorm), out-projection into dT_. No host syncs, so decode stays graph-captured.
void Model::mamba_gpu(Layer& L, int n, bool same_x) {
    CudaTier& cu = cuda();
    unsigned un = n, di = hp.ssm_inner, ds = hp.ssm_state, ng = hp.ssm_groups, nh = hp.ssm_heads, hdim = di / nh, hpg = nh / ng;
    unsigned xbc = di + 2 * ng * ds, tot = di + xbc + nh, dto = di + xbc, bo = di, co = di + ng * ds, gs = di / ng;
    float eps = hp.eps;
    mmq(L.ssm_in.dptr.load(), L.ssm_in.gqoff, L.ssm_in.gkind, dXN_, n, L.ssm_in.cols, L.ssm_in.rows, dZX_, same_x);
    cu.launch(CudaTier::SSM_CONV, (xbc + 255) / 256, 1, 256, {&dZX_, &L.d_convw, &L.d_convb, &L.d_convst, &dXC_, &un, &xbc, &tot, &di});
    // prompts: the register scan when a block's rows fit one group and at most 8 heads
    static const bool old_scan = getenv("ITHACA_OLD_SCAN") != nullptr;
    const unsigned nt = 128, rb = nt / std::max(1u, ds / 32);   // 128 threads: as fast as 256 and twice the blocks
    if (n > 1 && !old_scan && (ds == 64 || ds == 128 || ds == 256) && di % rb == 0 && (hpg * hdim) % rb == 0 && rb <= 8 * hdim) {
        const int op = ds == 64 ? CudaTier::SSM_SCANR2 : ds == 128 ? CudaTier::SSM_SCANR4 : CudaTier::SSM_SCANR8;
        cu.launch((CudaTier::Op)op, di / rb, 1, nt, {&dXC_, &dZX_, &L.d_dtb, &L.d_ssma, &L.d_ssmd, &L.d_ssmst, &dSY_, &un, &xbc, &tot, &dto, &di, &ds, &hdim, &hpg, &bo, &co});
    } else
        cu.launch(n == 1 ? CudaTier::SSM_SCAN1 : CudaTier::SSM_SCAN, di / (256 / ds), 1, 256, {&dXC_, &dZX_, &L.d_dtb, &L.d_ssma, &L.d_ssmd, &L.d_ssmst, &dSY_, &un, &xbc, &tot, &dto, &di, &ds, &hdim, &hpg, &bo, &co});
    cu.launch(CudaTier::SSM_GNORM, ng, un, 256, {&dSY_, &dZX_, &L.d_ssmnorm, &di, &tot, &gs, &eps});
    mmq(L.ssm_out.dptr.load(), L.ssm_out.gqoff, L.ssm_out.gkind, dSY_, n, L.ssm_out.cols, L.ssm_out.rows, dT_);
}

// DeepSeek V2 multi-head latent attention, expanded: kv_a = W x -> latent (RMS-normed) + one shared RoPE key;
// [k_nope | v] per head = W_kvb latent. Heads are written padded to hp.hd as [rope | nope | 0] (q and k) and
// [v | 0], so RoPE (first n_rot dims), the KV cache and the attention kernels are the ordinary ones.
void Model::mla_gpu(Layer& L, int n, bool same_x) {
    CudaTier& cu = cuda();
    unsigned un = n, nh = hp.n_head, hd = hp.hd, nope = hp.mla_nope, nr = hp.n_rot, vd = hp.mla_v, rank = hp.mla_rank, ka = rank + nr;
    float eps = hp.eps;
    mmq(L.kva.dptr.load(), L.kva.gqoff, L.kva.gkind, dXN_, n, L.kva.cols, L.kva.rows, dML2_, same_x);
    if (L.qa.t) {
        unsigned ql = L.qa.rows;
        mmq(L.qa.dptr.load(), L.qa.gqoff, L.qa.gkind, dXN_, n, L.qa.cols, L.qa.rows, dML3_, true);
        cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dML3_, &L.d_qan, &dML3_, &ql, &eps});
        mmq(L.qb.dptr.load(), L.qb.gqoff, L.qb.gkind, dML3_, n, L.qb.cols, L.qb.rows, dML1_);
    } else mmq(L.q.dptr.load(), L.q.gqoff, L.q.gkind, dXN_, n, L.q.cols, L.q.rows, dML1_, true);
    cu.ew(CudaTier::COPY2D, un * rank, {&dML2_, &ka, &dML3_, &rank, &rank});
    cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dML3_, &L.d_kvan, &dML3_, &rank, &eps});
    mmq(L.kvb.dptr.load(), L.kvb.gqoff, L.kvb.gkind, dML3_, n, L.kvb.cols, L.kvb.rows, dT_);
    cu.ew(CudaTier::MLA, un * nh * hd, {&dML1_, &dML2_, &dT_, &dQ_, &dK_, &dV_, &nh, &hd, &nope, &nr, &vd, &rank});
}

void Model::mla_cpu(Layer& L, int n) {
    const int nh = hp.n_head, hd = hp.hd, nope = hp.mla_nope, nr = hp.n_rot, vd = hp.mla_v, rank = hp.mla_rank, ka = rank + nr, qk = nope + nr;
    matmul(L.kva, xn_.data(), n, ml2_.data());
    if (L.qa.t) {
        matmul(L.qa, xn_.data(), n, ml3_.data());
        rmsnorm(ml3_.data(), L.qa_norm.data(), ml3_.data(), n, L.qa.rows);
        matmul(L.qb, ml3_.data(), n, ml1_.data());
    } else matmul(L.q, xn_.data(), n, ml1_.data());
    for (int t = 0; t < n; t++) memcpy(&ml3_[(size_t)t * rank], &ml2_[(size_t)t * ka], rank * 4);
    rmsnorm(ml3_.data(), L.kva_norm.data(), ml3_.data(), n, rank);
    matmul(L.kvb, ml3_.data(), n, ml4_.data());
    std::fill(q_.begin(), q_.begin() + (size_t)n * nh * hd, 0.f); std::fill(k_.begin(), k_.begin() + (size_t)n * nh * hd, 0.f); std::fill(v_.begin(), v_.begin() + (size_t)n * nh * hd, 0.f);
    for (int t = 0; t < n; t++)
        for (int h = 0; h < nh; h++) {
            const size_t th = (size_t)t * nh + h;
            float* q = &q_[th * hd]; float* k = &k_[th * hd]; float* v = &v_[th * hd];
            const float* qs = &ml1_[th * qk]; const float* kv = &ml4_[th * (nope + vd)];
            memcpy(q, qs + nope, nr * 4); memcpy(q + nr, qs, nope * 4);
            memcpy(k, &ml2_[(size_t)t * ka + rank], nr * 4); memcpy(k + nr, kv, nope * 4);
            memcpy(v, kv + nope, vd * 4);
        }
}

// Prompt batches go through the int8 tensor-core kernels; single tokens use the dp4a kernels.
void Model::mmq(uint64_t W, uint64_t qoff, int kind, uint64_t x, int n, int cols, int rows, uint64_t y, bool same_x) {
    {
        const int rk = n >= 16 && tc_prefill_ ? raw_kind(kind, cols) : -1;
        if (rk > 0 && gx().can_mmq(rk) && gx().linear_quant(x, n, cols, W, W, rk, rows, y, same_x)) return;
    }
    if (kind >= CudaTier::K_IQ && n >= 16 && tc_prefill_ && gx().can_mmq(CudaTier::K_Q8_0)) {
        // IQ prompts: the matrix goes to the Q8_0 layout once, then the int8 tensor-core matmul
        const size_t nblk = (size_t)rows * (cols / 32), qo = (nblk * 2 + 255) / 256 * 256, need = qo + nblk * 32;
        if (need > w16_cap_) { cuda().sync(); if (dW16_) cuda().free(dW16_); dW16_ = cuda().alloc(need); w16_cap_ = dW16_ ? need : 0; }
        if (dW16_ && cuda().iq_to_q8(W, kind, cols, rows, dW16_, dW16_ + qo) &&
            gx().linear_quant(x, n, cols, dW16_, dW16_ + qo, CudaTier::K_Q8_0, rows, y, same_x)) return;
    }
    if (n >= 16 && tc_prefill_ && gx().linear_quant(x, n, cols, W, W + qoff, kind, rows, y, same_x)) return;
    cuda().matmul_dev(W, qoff, kind, x, n, cols, rows, y, same_x);
}

void Model::gpu_layer(Layer& L, int n, unsigned nc) {
    CudaTier& cu = cuda();
    unsigned d = hp.n_embd, hd = hp.hd, nh = hp.n_head, nkv = hp.n_kv, qd = nh * hd, kvd = nkv * hd, ff = hp.n_ff;
    unsigned half = hp.n_rot / 2, neox = hp.neox ? 1 : 0, grp = nh / nkv, ctxu = ctx, un = n;
    float eps = hp.eps, res = hp.res_scale, scale = hp.attn_scale > 0 ? hp.attn_scale : 1.0f / std::sqrt((float)hd);
    static bool pp = getenv("ITHACA_PREPROF") != nullptr;
    const bool ppn = pp && n > 1;
    static double t_mm = 0;
    auto mm = [&](Lin& w, uint64_t x, uint64_t y, bool same_x = false) {
        double t = ppn ? (cu.sync(), now_sec()) : 0;
        mmq(w.dptr.load(), w.gqoff, w.gkind, x, n, w.cols, w.rows, y, same_x);
        if (ppn) { cu.sync(); t_mm += now_sec() - t; }
    };
    double T0 = ppn ? (cu.sync(), now_sec()) : 0;
    // Prompts whose matmuls all take the int8 path: norm (and the residual add before it) quantizes straight into
    // the int8 input, so the matmuls skip their own quantize pass.
    auto int8 = [&](Lin& w) { return n >= 16 && tc_prefill_ && (w.gkind >= CudaTier::K_IQ ? gx().can_mmq(CudaTier::K_Q8_0) : gx().can_mmq(w.gkind)); };
    auto attn8 = [&](Layer& l) { return !hp.no_prenorm && (l.ssm_in.t ? int8(l.ssm_in) : l.qkv.t ? int8(l.qkv) : int8(l.q) && int8(l.k) && int8(l.v)); };
    static double t_attn = 0, t_all = 0; static int calls = 0;
    const bool fa = (xn_ready_ == &L && xn_n_ == n && xn_past_ == n_past) || (attn8(L) && gx().add_norm_quant(dX_, 0, 0, 0.f, L.d_an, dXN_, n, d, eps));   // xn_ready_: the last layer already did it
    xn_ready_ = nullptr;
    // Small batches (decode, draft checks) use the dp4a matmuls, whose int8 input CudaTier makes: fused kernels can
    // make it on the way (norm + quantize, residual add + norm + quantize, ...), and the matmuls then skip their own pass.
    const bool small = !(n >= 16 && tc_prefill_);
    bool fq = small && cu_ready_ == &L && cu_n_ == n && cu_past_ == n_past;
    cu_ready_ = nullptr;
    if (hp.no_prenorm) cu.dtod(dXN_, dX_, (size_t)n * d * 4);
    else if (!fa && !fq) {
        if (small && cu.norm_quant(dX_, 0, 0, 0.f, L.d_an, dXN_, n, d, eps)) fq = true;
        else cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dX_, &L.d_an, &dXN_, &d, &eps});
    }
    const bool fx = fa || fq;   // dXN_'s int8 copy is ready for the first matmul
    if (L.dnet) dnet_gpu(L, n, fx);
    else if (L.sconv) {
        unsigned d3 = 3 * d;
        mmq(L.ssm_in.dptr.load(), L.ssm_in.gqoff, L.ssm_in.gkind, dXN_, n, L.ssm_in.cols, L.ssm_in.rows, dZX_, fx);
        cu.launch(CudaTier::SCONV, (d + 255) / 256, 1, 256, {&dZX_, &L.d_convw, &L.d_convst, &dSY_, &un, &d});
        mmq(L.ssm_out.dptr.load(), L.ssm_out.gqoff, L.ssm_out.gkind, dSY_, n, L.ssm_out.cols, L.ssm_out.rows, dT_);
        (void)d3;
    }
    else if (L.ssm_in.t) mamba_gpu(L, n, fx);
    else {
    if (L.kva.t) mla_gpu(L, n, fx);
    else if (L.qkv.t) {
        mm(L.qkv, dXN_, dT_, fx);
        unsigned W = qd + 2 * kvd;
        uint64_t sk = dT_ + qd * 4ull, sv = dT_ + (qd + kvd) * 4ull;
        cu.ew(CudaTier::COPY2D, un * qd, {&dT_, &W, &dQ_, &qd, &qd});
        cu.ew(CudaTier::COPY2D, un * kvd, {&sk, &W, &dK_, &kvd, &kvd});
        cu.ew(CudaTier::COPY2D, un * kvd, {&sv, &W, &dV_, &kvd, &kvd});
    } else {
        if (L.qgate) {   // per head [q | gate]: q to dQ_, the gate stays in dT_ for the output
            unsigned W2 = 2 * hd, nhq = un * nh;
            mm(L.q, dXN_, dT_, fx); cu.ew(CudaTier::COPY2D, nhq * hd, {&dT_, &W2, &dQ_, &hd, &hd});
            mm(L.k, dXN_, dK_, true); mm(L.v, dXN_, dV_, true);
        } else {
            // decode: q, k and v (or q and k when v is another quant type) in one launch
            bool done = false;
            if (n == 1 && small && L.q.gkind == L.k.gkind && L.q.gkind < CudaTier::N_KINDS) {
                const uint64_t W[3] = {L.q.dptr.load(), L.k.dptr.load(), L.v.dptr.load()}, qo[3] = {L.q.gqoff, L.k.gqoff, L.v.gqoff}, Y[3] = {dQ_, dK_, dV_};
                const int rows[3] = {L.q.rows, L.k.rows, L.v.rows};
                if (L.v.gkind == L.q.gkind) done = cu.matmul_multi(L.q.gkind, 3, W, qo, rows, Y, dXN_, L.q.cols, fx);
                else if (cu.matmul_multi(L.q.gkind, 2, W, qo, rows, Y, dXN_, L.q.cols, fx)) { mm(L.v, dXN_, dV_, true); done = true; }
            }
            if (!done) { mm(L.q, dXN_, dQ_, fx); mm(L.k, dXN_, dK_, true); mm(L.v, dXN_, dV_, true); }
        }
    }
    uint64_t cs = L.swa ? dCS2_ : dCS_;
    unsigned win = L.swa ? (unsigned)hp.swa_window : 0;
    const bool q8 = kvq8_ && !kv16_;   // a streamed layer's cache is fp16
    const bool qn_head = !L.d_qn || (int)L.q_norm.size() == (int)hd, kn_head = !L.d_kn || (int)L.k_norm.size() == (int)hd;
    if (!(!L.kva.t && qn_head && kn_head &&
          cu.qk_post(dQ_, dK_, dV_, L.d_bq, L.d_bk, L.d_bv, L.d_qn, L.d_kn, cs, L.d_kc, L.d_vc, q8 ? L.d_ks : 0, q8 ? L.d_vs : 0, dPOS_,
                     n, nh, nkv, hd, half, neox != 0, !L.nope, eps))) {
        if (L.d_bq) cu.ew(CudaTier::BIAS, un * qd, {&dQ_, &L.d_bq, &qd});
        if (L.d_bk) cu.ew(CudaTier::BIAS, un * kvd, {&dK_, &L.d_bk, &kvd});
        if (L.d_bv) cu.ew(CudaTier::BIAS, un * kvd, {&dV_, &L.d_bv, &kvd});
        if (L.d_qn) { const bool w = (int)L.q_norm.size() == (int)qd; cu.launch(CudaTier::RMSNORM, w ? un : un * nh, 1, 256, {&dQ_, &L.d_qn, &dQ_, w ? &qd : &hd, &eps}); }
        if (L.d_kn) { const bool w = (int)L.k_norm.size() == (int)kvd; cu.launch(CudaTier::RMSNORM, w ? un : un * nkv, 1, 256, {&dK_, &L.d_kn, &dK_, w ? &kvd : &hd, &eps}); }
        if (!L.nope) {
            cu.launch(CudaTier::ROPE, un, 1, 256, {&dQ_, &cs, &nh, &hd, &half, &neox, &qd});
            cu.launch(CudaTier::ROPE, un, 1, 256, {&dK_, &cs, &nkv, &hd, &half, &neox, &kvd});
        }
        if (q8) {
            cu.launch(CudaTier::KVSTORE_Q8, un * nkv, 1, 32, {&dK_, &L.d_kc, &L.d_ks, &dPOS_, &hd, &nkv});
            cu.launch(CudaTier::KVSTORE_Q8, un * nkv, 1, 32, {&dV_, &L.d_vc, &L.d_vs, &dPOS_, &hd, &nkv});
        } else {
            cu.ew(CudaTier::KVSTORE, un * kvd, {&dK_, &L.d_kc, &dPOS_, &kvd});
            cu.ew(CudaTier::KVSTORE, un * kvd, {&dV_, &L.d_vc, &dPOS_, &kvd});
        }
    }
    // Decode and draft checks (up to 8 tokens) split each head's keys over 16 CTAs (flash-decoding), so long chats
    // keep the GPU busy; one CTA reads a kv head's cache once for all its query heads.
    const bool gq = n <= 8 && f_gqa_ && !nc && !(n > 1 && tc_prefill_ && n >= 16);
    unsigned spl = gq ? 16 : 1;
    double Ta = ppn ? (cu.sync(), now_sec()) : 0;
    // Prompts: tensor-core flash attention straight from the KV cache. Decode: one CTA per kv head reads the
    // cache once for all query heads sharing it (GQA), split over 16 key ranges; else the per-head kernel.
    if (gq) {
        void* a[] = {&dQ_, &L.d_kc, &L.d_vc, &dPM_, &dPL_, &dPO_, &hd, &kvd, &grp, &dPOS_, &scale, &spl, &win, &L.d_ks, &L.d_vs, &nkv, &L.d_sinks, &hp.attn_softcap};
        cu.launch_raw(f_gqa_, nkv, spl, un, 256, 0, a);
    }
    else if (!(n > 1 && tc_prefill_ && gx().attn_prefill(dQ_, L.d_kc, L.d_vc, dATT_, n, n_past, qd, kvd, nh, grp, hd, scale, win, nc,
                                                        q8 ? L.d_ks : 0, q8 ? L.d_vs : 0, L.d_sinks, hp.attn_softcap)))
        cu.launch(CudaTier::ATTN, nh, un * spl, 256, {&dQ_, &L.d_kc, &L.d_vc, &dATT_, &dSC_, &nh, &hd, &kvd, &grp, &dPOS_, &ctxu, &scale, &spl, &dPM_, &dPL_, &dPO_, &win, &nc});
    bool cq = false;   // dATT_'s int8 copy made by the combine step
    if (spl > 1) {
        cq = small && !L.qgate && !L.kva.t && cu.attn_comb_q(dPM_, dPL_, dPO_, dATT_, nh, hd, spl, n);
        if (!cq) cu.launch(CudaTier::ATTN_COMB, nh, un, std::max(32u, (hd + 31) / 32 * 32), {&dPM_, &dPL_, &dPO_, &dATT_, &nh, &hd, &spl});
    }
    if (ppn) { cu.sync(); t_attn += now_sec() - Ta; }
    if (L.qgate) { unsigned W2 = 2 * hd; uint64_t g = dT_ + (uint64_t)hd * 4; cu.ew(CudaTier::SIGMUL, un * qd, {&dATT_, &g, &hd, &W2}); }
    if (L.kva.t) {   // MLA: the first value_length of each padded head
        unsigned vd = hp.mla_v, nhv = un * nh;
        cu.ew(CudaTier::COPY2D, nhv * vd, {&dATT_, &hd, &dML1_, &vd, &vd});
        mm(L.o, dML1_, dT_);
    } else
    mm(L.o, dATT_, dT_, cq);
    if (L.d_bo) cu.ew(CudaTier::BIAS, un * d, {&dT_, &L.d_bo, &d});
    }
    if (ppn && ++calls % 64 == 0) fprintf(stderr, "[prefill] attention %.0f ms, matmuls %.0f ms of %.0f ms layer time\n", t_attn * 1e3, t_mm * 1e3, t_all * 1e3);
    struct PP { bool on; double t0; double& acc; ~PP() { if (on) { cuda().sync(); acc += now_sec() - t0; } } } pp_guard{ppn, T0, t_all};
    // MoE: the experts gather their own tokens, so only the add + norm are saved (the int8 copy goes unused)
    const bool ff8 = !hp.no_prenorm && (L.gate_exps.t ? n >= 16 && tc_prefill_ : L.gateup.t ? int8(L.gateup) : int8(L.gate) && int8(L.up));
    const bool fb = ff8 && gx().add_norm_quant(dX_, dT_, L.d_pan, res, L.d_fn, dXN_, n, d, eps);
    bool fbq = false;   // decode: residual add + ffn norm + int8 copy in one kernel
    if (!fb && !hp.no_prenorm && small) fbq = cu.norm_quant(dX_, dT_, L.d_pan, res, L.d_fn, dXN_, n, d, eps);
    if (!fb && !fbq) {
        if (L.d_pan) cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dT_, &L.d_pan, &dT_, &d, &eps});
        cu.ew(CudaTier::ADD, un * d, {&dX_, &dT_, &res});
        if (hp.no_prenorm) cu.dtod(dXN_, dX_, (size_t)n * d * 4);
        else cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dX_, &L.d_fn, &dXN_, &d, &eps});
    }
    const bool fy = fb || fbq;
    if (L.gate.t) ff = L.gate.rows; else if (L.gateup.t) ff = L.gateup.rows / 2;
    if (L.gate_exps.t) {
        if (L.shexp) {   // shared experts: dense SwiGLU on every token, (gated and) added, then the routed experts
            mm(L.gate, dXN_, dF1_, fy); mm(L.up, dXN_, dF2_, true);
            if (n >= 16 && tc_prefill_ && gx().can_mmq(L.down.gkind) && gx().act_quantize(dF1_, dF2_, n, ff, false)) mm(L.down, dF1_, dT_, true);
            else { cu.ew(CudaTier::SILU, un * ff, {&dF1_, &dF2_}); mm(L.down, dF1_, dT_); }
            if (L.d_shg) cu.launch(CudaTier::GADD, un, 1, 256, {&dX_, &dT_, &dXN_, &L.d_shg, &d, &res});
            else cu.ew(CudaTier::ADD, un * d, {&dX_, &dT_, &res});
        }
        moe_gpu(L, n, fy); return;
    }
    if (L.gateup.t) {
        mm(L.gateup, dXN_, dT_, fy);
        cu.ew(CudaTier::SILU_SPLIT, un * ff, {&dT_, &dF1_, &ff});
    } else {
        // decode: gate, up, the activation and the down projection's int8 input in one launch
        if (n == 1 && small && L.gate.gkind == L.up.gkind && L.gate.gkind < CudaTier::N_KINDS && L.gate.cols == L.up.cols &&
            cu.matmul_glu(L.gate.gkind, L.gate.dptr.load(), L.gate.gqoff, L.up.dptr.load(), L.up.gqoff, dXN_, L.gate.cols, (int)ff, dF1_, hp.gelu, fy)) {
            mm(L.down, dF1_, dT_, true); goto ffn_done;
        }
        mm(L.gate, dXN_, dF1_, fy); mm(L.up, dXN_, dF2_, true);
        // prompts: the activation goes straight into the down projection's int8 input (dF1_ itself is not written)
        if (n >= 16 && tc_prefill_ && gx().can_mmq(L.down.gkind) && gx().act_quantize(dF1_, dF2_, n, ff, hp.gelu)) { mm(L.down, dF1_, dT_, true); goto ffn_done; }
        cu.ew(hp.gelu ? CudaTier::GELU : CudaTier::SILU, un * ff, {&dF1_, &dF2_});
    }
    mm(L.down, dF1_, dT_);
ffn_done:
    {   // prompts: this residual add and the next layer's input norm + quantize in one pass
        const size_t li = &L - layers_.data();
        Layer* nx = li + 1 < layers_.size() ? &layers_[li + 1] : nullptr;
        if (nx && nx->state == TIER_GPU && nx->d_an && attn8(*nx) && gx().add_norm_quant(dX_, dT_, L.d_pfn, res, nx->d_an, dXN_, n, d, eps)) { xn_ready_ = nx; xn_n_ = n; xn_past_ = n_past; return; }
        if (small && !hp.no_prenorm) {
            if (nx && nx->state == TIER_GPU && nx->d_an && cu.norm_quant(dX_, dT_, L.d_pfn, res, nx->d_an, dXN_, n, d, eps)) { cu_ready_ = nx; cu_n_ = n; cu_past_ = n_past; return; }
            if (!nx && head_fuse_ && d_onorm_ && cu.norm_quant(dX_, dT_, L.d_pfn, res, d_onorm_, dXN_, n, d, eps)) { head_done_ = true; return; }
        }
    }
    if (L.d_pfn) cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dT_, &L.d_pfn, &dT_, &d, &eps});
    cu.ew(CudaTier::ADD, un * d, {&dX_, &dT_, &res});
}

void Model::bench_gpu() {
    if (!dev_ok_ || layers_.empty() || layers_[0].state != TIER_GPU) { printf("gpu bench: layer 0 not on GPU\n"); return; }
    CudaTier& cu = cuda();
    Layer& L = layers_[0];
    const int R = 200;
    auto timeit = [&](const char* name, double bytes, auto fn) {
        float sink[4]; fn(); cu.dtoh(sink, dX_, 4);
        double t0 = now_sec();
        for (int i = 0; i < R; i++) fn();
        cu.dtoh(sink, dX_, 4);
        double us = (now_sec() - t0) / R * 1e6;
        printf("  %-14s %8.1f us  %6.1f GB/s\n", name, us, bytes / (us * 1e-6) / 1e9);
    };
    Lin* big = L.gate.t ? &L.gate : &L.gateup;
    Lin* down = &L.down;
    Lin* kk = L.k.t ? &L.k : &L.qkv;
    auto cost = [](Lin* l) { return (double)l->rows * (l->cols / 32) * (l->gkind == CudaTier::K_Q4_0 ? 18 : l->gkind == CudaTier::K_Q4M ? 20 : l->gkind == CudaTier::K_Q4K ? 18.5 : l->gkind == CudaTier::K_Q6 ? 28 : 34); };
    timeit("mm gate/up", cost(big), [&] { cu.matmul_dev(big->dptr.load(), big->gqoff, big->gkind, dXN_, 1, big->cols, big->rows, dT_); });
    timeit("mm down", cost(down), [&] { cu.matmul_dev(down->dptr.load(), down->gqoff, down->gkind, dF1_, 1, down->cols, down->rows, dT_); });
    timeit("mm k", cost(kk), [&] { cu.matmul_dev(kk->dptr.load(), kk->gqoff, kk->gkind, dXN_, 1, kk->cols, kk->rows, dK_); });
    unsigned d = hp.n_embd; float eps = hp.eps, one = 1.f;
    timeit("rmsnorm", d * 8.0, [&] { cu.launch(CudaTier::RMSNORM, 1, 1, 256, {&dX_, &L.d_an, &dXN_, &d, &eps}); });
    timeit("add", d * 12.0, [&] { cu.ew(CudaTier::ADD, d, {&dXN_, &dT_, &one}); });
    unsigned hd = hp.hd, nh = hp.n_head, kvd = hp.n_kv * hp.hd, grp = hp.n_head / hp.n_kv, ctxu = ctx; float sc = 0.1f;
    ensure_kv(std::min(ctx, 7000));
    for (unsigned pos : {64u, 1024u, 3000u, 6000u}) {
        if ((int)pos >= ctx) break;
        char nm[32]; snprintf(nm, sizeof nm, "attn @%u", pos);
        cu.htod(dPOS_, &pos, 4);
        unsigned spl = 16;
        unsigned z0 = 0;
        if (!kvq8_) timeit(nm, (double)pos * kvd * 4, [&] {   // the per-head kernel reads fp16 caches only
            cu.launch(CudaTier::ATTN, nh, spl, 256, {&dQ_, &L.d_kc, &L.d_vc, &dATT_, &dSC_, &nh, &hd, &kvd, &grp, &dPOS_, &ctxu, &sc, &spl, &dPM_, &dPL_, &dPO_, &z0, &z0});
            cu.launch(CudaTier::ATTN_COMB, nh, 1, 128, {&dPM_, &dPL_, &dPO_, &dATT_, &nh, &hd, &spl});
        });
        if (f_gqa_) {
            snprintf(nm, sizeof nm, "gqa @%u", pos);
            unsigned z1 = 0;
            timeit(nm, (double)pos * kvd * 4, [&] {
                unsigned nkv1 = hp.n_kv;
                void* a[] = {&dQ_, &L.d_kc, &L.d_vc, &dPM_, &dPL_, &dPO_, &hd, &kvd, &grp, &dPOS_, &sc, &spl, &z1, &L.d_ks, &L.d_vs, &nkv1, &L.d_sinks, &hp.attn_softcap};
                cu.launch_raw(f_gqa_, hp.n_kv, spl, 1, 256, 0, a);
            });
        }
    }
    if (out_.dptr.load()) timeit("mm output", cost(&out_), [&] { cu.matmul_dev(out_.dptr.load(), out_.gqoff, out_.gkind, dXN_, 1, out_.cols, out_.rows, dLOG_); });
}

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

static double g_ev[4]; static int g_evn;
const float* Model::eval(const int* toks, int n_all) {
    struct EvT { bool on; double t0; ~EvT() { if (on && ++g_evn % 20 == 0) fprintf(stderr, "[eval_all] layers %.1f head %.1f total %.1f ms\n", g_ev[0] / g_evn * 1e3, g_ev[1] / g_evn * 1e3, g_ev[2] / g_evn * 1e3); } };
    const bool evp = all_logits_ && getenv("ITHACA_SPECPROF");
    double ev0 = now_sec();
    EvT evt{evp, ev0};
    if (!loaded_ || n_all <= 0 || n_past + n_all > ctx) return nullptr;
    if (!parked_.empty() && !wake()) return nullptr;
    // A long prompt right after a (re)load reads far faster once the layers are in VRAM than on the CPU, and the
    // placement is fixed per request below, so give the background placement a moment to finish first.
    if (n_all > 64 && migrating_) for (double t0 = now_sec(); migrating_ && now_sec() - t0 < 30 && !(cancel && cancel->load());) Sleep(20);
    if (cancel && cancel->load()) return nullptr;
    if (!ensure_kv(n_past + n_all)) return nullptr;
    if (n_all == 1 && toks[0] >= 0 && dev_ok_ && !migrating_ && all_gpu()) {
        // Fully VRAM-resident decode: replay one CUDA graph for the whole forward pass.
        CudaTier& cu = cuda();
        const int d = hp.n_embd;
        bool kv_ok = true;
        for (auto& L : layers_) kv_ok &= L.kv_dev >= n_past;
        if (kv_ok) {
            ensure_buffers(1);
            size_t erb = gtype_row_bytes(embd_->type, d);
            int id = std::min(std::max(toks[0], 0), hp.n_vocab - 1);
            dequant_row(embd_->type, embd_->data + (size_t)id * erb, x_.data(), d);
            if (hp.emb_scale != 1.f) for (int i = 0; i < d; i++) x_[i] *= hp.emb_scale;
            fill_cs(1);
            unsigned p = n_past;
            cu.htod_async(dX_, x_.data(), (size_t)d * 4);
            cu.htod_async(dCS_, cs_.data(), cs_.size() * 4);
            if (!cs2_.empty()) cu.htod_async(dCS2_, cs2_.data(), cs2_.size() * 4);
            cu.htod_async(dPOS_, &p, 4);
            if (!graph_ && cu.begin_capture()) {
                head_fuse_ = true; head_done_ = false;
                for (auto& L : layers_) gpu_layer(L, 1);
                head_fuse_ = false;
                unsigned ud = d; float eps = hp.eps;
                if (!head_done_ && !cu.norm_quant(dX_, 0, 0, 0.f, d_onorm_, dXN_, 1, d, eps)) cu.launch(CudaTier::RMSNORM, 1, 1, 256, {&dX_, &d_onorm_, &dXN_, &ud, &eps});
                head_done_ = false;
                cu.matmul_dev(out_.dptr.load(), out_.gqoff, out_.gkind, dXN_, 1, out_.cols, out_.rows, dLOG_, true);
                graph_ = cu.end_capture();
                if (!graph_) fprintf(stderr, "[gpu] graph capture failed, using direct launches\n");
            }
            if (graph_) {
                cu.graph_launch(graph_);
                // page-locked logits: the copy runs at full PCIe speed, with no staging copy in the driver
                if (!plog_) plog_ = (float*)cu.host_alloc((size_t)hp.n_vocab * 4);
                float* lo = plog_ ? plog_ : logits_.data();
                cu.dtoh(lo, dLOG_, (size_t)hp.n_vocab * 4);
                post_logits(lo, (size_t)hp.n_vocab);
                for (auto& L : layers_) L.kv_dev = n_past + 1;
                n_past += 1;
                return lo;
            }
        }
    }
    const int B = dev_ok_ ? gpu_batch_ : 256;
    static const int stream_min = getenv("ITHACA_STREAM_MIN") ? atoi(getenv("ITHACA_STREAM_MIN")) : 32;
    struct StreamDone { Model* m; ~StreamDone() { m->stream_release(); } } stream_done{this};
    // Placement is fixed for the whole request: a layer that reaches VRAM mid-request joins at the next one.
    std::vector<char> on_gpu(hp.n_layer);
    for (int i = 0; i < hp.n_layer; i++) on_gpu[i] = dev_ok_ && layers_[i].state == TIER_GPU;
    const bool head_gpu = dev_ok_ && out_state_ == TIER_GPU;
    for (int c0 = 0, n = 0; c0 < n_all; c0 += n) {
        if (cancel && cancel->load()) return nullptr;   // Stop, or the client went away, during a long prompt
        // batches never mix text and image tokens: an image run is one non-causal block
        const bool img = toks[c0] < 0;
        n = 1;
        while (c0 + n < n_all && n < B && (toks[c0 + n] < 0) == img) n++;
        const unsigned nc = img ? (unsigned)n : 0;
        const int* tk = toks + c0;
        ensure_buffers(n);
        const int d = hp.n_embd, hd = hp.hd, qd = hp.n_head * hd, kvd = hp.n_kv * hd, ff_all = hp.n_ff;
        size_t erb = gtype_row_bytes(embd_->type, d);
        for (int t = 0; t < n; t++) {
            if (tk[t] < 0) {   // precomputed embedding (image): used as is, no embedding scale
                size_t row = (size_t)(-1 - tk[t]);
                if ((row + 1) * d <= ext_embd.size()) memcpy(&x_[(size_t)t * d], &ext_embd[row * d], d * 4);
                else memset(&x_[(size_t)t * d], 0, d * 4);
                continue;
            }
            int id = std::min(std::max(tk[t], 0), hp.n_vocab - 1);
            dequant_row(embd_->type, embd_->data + (size_t)id * erb, &x_[(size_t)t * d], d);
            if (hp.emb_scale != 1.f) for (int i = 0; i < d; i++) x_[(size_t)t * d + i] *= hp.emb_scale;
        }
        const float scale = hp.attn_scale > 0 ? hp.attn_scale : 1.0f / std::sqrt((float)hd);
        const int grp = hp.n_head / hp.n_kv;
        const size_t kvdz = (size_t)kvd;
        bool on_dev = false, cs_up = false;
        // a long enough chunk runs the layers kept in RAM on the GPU too (stream_plan)
        bool stream_now = dev_ok_ && !migrating_ && !nc && n >= stream_min && !getenv("ITHACA_NO_STREAM") && stream_plan(n, on_gpu);
        for (int li = 0; li < hp.n_layer; li++) {
            // a big model can spend minutes on one prompt chunk: Stop is honoured between layers too.
            // n_past only advances when the chunk completes, so the cache stays consistent.
            if (n > 1 && cancel && cancel->load()) { if (on_dev) cuda().sync(); return nullptr; }
            Layer& L = layers_[li];
            { std::lock_guard<std::mutex> l(pre_m_); pre_want_ = li + 1; }
            pre_cv_.notify_one();
            const int sj = stream_now && sj_ < (int)sq_.size() && sq_[sj_] == li ? sj_++ : -1;
            const bool strm = sj >= 0 && sq_ok_[sj];   // staged: runs on the GPU (an odd tensor: the CPU it is)
            if (on_gpu[li] || strm) {
                CudaTier& cu = cuda();
                if (!on_dev) { cu.htod_async(dX_, x_.data(), (size_t)n * d * 4); on_dev = true; }
                if (!cs_up) {
                    fill_cs(n);
                    cu.htod_async(dCS_, cs_.data(), cs_.size() * 4);
                    if (!cs2_.empty()) cu.htod_async(dCS2_, cs2_.data(), cs2_.size() * 4);
                    unsigned p = n_past; cu.htod_async(dPOS_, &p, 4);
                    cu.dtoh(&p, dPOS_, 4);  // small sync so the host buffers above are consumed
                    cs_up = true;
                }
                static const bool sprof = getenv("ITHACA_STREAMPROF") != nullptr;
                if (sprof && n > 1) {   // where a chunk's time goes: layers in VRAM, streamed layers (waits included)
                    static double t_res = 0, t_str = 0, t_last = 0; static int last_li = -1;
                    cu.sync(); const double t = now_sec();
                    if (last_li >= 0 && li > last_li) (strm ? t_str : t_res) += t - t_last;
                    t_last = t; last_li = li;
                    if (li == hp.n_layer - 1 || li == 0) { if (li == 0 && t_res + t_str > 0) fprintf(stderr, "[stream] chunk: VRAM layers %.0f ms, streamed %.0f ms\n", t_res * 1e3, t_str * 1e3); if (li == 0) t_res = t_str = 0; }
                }
                if (strm) { stream_begin(L, li, sj); gpu_layer(L, n, nc); stream_end(L, li, n, sj); continue; }
                auto kv_sync = [&](int k) {  // layer just moved to VRAM: bring its CPU-computed KV along
                    Layer& M = layers_[k];
                    if (M.kv_dev >= n_past) return;
                    // recurrent layers: the host state is at n_past (the CPU ran this layer until now)
                    if (M.d_convst) cu.htod(M.d_convst, M.conv_st.data(), M.conv_st.size() * 4);
                    if (M.d_ssmst) cu.htod(M.d_ssmst, M.ssm_st.data(), M.ssm_st.size() * 4);
                    size_t off = ((size_t)k * ctx + M.kv_dev) * kvdz;
                    const size_t npos = (size_t)(n_past - M.kv_dev), cnt = npos * kvdz * 2;
                    if (kvq8_) {   // quantize the fp16 host rows the same way k_kvstore_q8 does
                        const int nkv = hp.n_kv, hdd = hp.hd;
                        std::vector<int8_t> qk(npos * kvdz), qv(npos * kvdz);
                        std::vector<float> sk(npos * nkv), sv(npos * nkv);
                        for (int which = 0; which < 2; which++) {
                            const uint16_t* src = which ? &vc_[off] : &kc_[off];
                            int8_t* q = which ? qv.data() : qk.data(); float* sc = which ? sv.data() : sk.data();
                            for (size_t p = 0; p < npos; p++)
                                for (int h = 0; h < nkv; h++) {
                                    const uint16_t* r = src + p * kvdz + (size_t)h * hdd; float mx = 0;
                                    for (int i = 0; i < hdd; i++) mx = std::max(mx, std::fabs(h2f(r[i])));
                                    float inv = mx > 0 ? 127.f / mx : 0.f;
                                    sc[p * nkv + h] = mx / 127.f;
                                    for (int i = 0; i < hdd; i++) q[p * kvdz + (size_t)h * hdd + i] = (int8_t)std::lrintf(h2f(r[i]) * inv);
                                }
                        }
                        cu.htod(M.d_kc + (uint64_t)M.kv_dev * kvdz, qk.data(), qk.size());
                        cu.htod(M.d_vc + (uint64_t)M.kv_dev * kvdz, qv.data(), qv.size());
                        cu.htod(M.d_ks + (uint64_t)M.kv_dev * nkv * 4, sk.data(), sk.size() * 4);
                        cu.htod(M.d_vs + (uint64_t)M.kv_dev * nkv * 4, sv.data(), sv.size() * 4);
                    } else {
                        cu.htod_async(M.d_kc + (uint64_t)M.kv_dev * kvdz * 2, &kc_[off], cnt);
                        cu.htod_async(M.d_vc + (uint64_t)M.kv_dev * kvdz * 2, &vc_[off], cnt);
                    }
                };
                // Decode and draft checks (2-8 tokens, dense models: no host round trips inside a layer): replay a cached
                // CUDA graph for this whole run of VRAM layers, one per batch size.
                if ((n == 1 || (n <= 8 && hp.n_expert == 0 && !recurrent_)) && !nc && !migrating_) {
                    int e = li;
                    while (e < hp.n_layer && on_gpu[e]) kv_sync(e++);
                    void*& g = seg_graphs_[(n << 24) + li * 4096 + e];
                    if (!g && cu.begin_capture()) {
                        for (int k = li; k < e; k++) gpu_layer(layers_[k], n);
                        g = cu.end_capture();
                    }
                    if (g && cu.graph_launch(g)) {
                        for (int k = li; k < e; k++) layers_[k].kv_dev = n_past + n;
                        li = e - 1;
                        continue;
                    }
                }
                kv_sync(li);
                gpu_layer(L, n, nc);
                L.kv_dev = n_past + n;
                continue;
            }
            static const bool cprof = getenv("ITHACA_CPUPROF") != nullptr;
            struct LT { bool on; double t0; ~LT() { if (on) g_cpu_layer_t += now_sec() - t0; } } lt{cprof && n == 1, now_sec()};
            if (on_dev) { const double a = now_sec(); cuda().dtoh(x_.data(), dX_, (size_t)n * d * 4); on_dev = false; if (lt.on) g_cpu_wait_t += now_sec() - a; }

            if (hp.no_prenorm) memcpy(xn_.data(), x_.data(), (size_t)n * d * 4);
            else rmsnorm(x_.data(), L.attn_norm.data(), xn_.data(), n, d);
            if (L.dnet) dnet_cpu(L, n);
            else if (L.sconv) sconv_cpu(L, n);
            else if (L.ssm_in.t) mamba_cpu(L, n);
            else {
            if (L.kva.t) mla_cpu(L, n);
            else if (L.qkv.t) {
                matmul(L.qkv, xn_.data(), n, tmp_.data());
                for (int t = 0; t < n; t++) {
                    const float* s = &tmp_[(size_t)t * (qd + 2 * kvd)];
                    memcpy(&q_[(size_t)t * qd], s, qd * 4);
                    memcpy(&k_[(size_t)t * kvd], s + qd, kvd * 4);
                    memcpy(&v_[(size_t)t * kvd], s + qd + kvd, kvd * 4);
                }
            } else {
                if (L.qgate) {   // per head [q | gate]: q to q_, the gate kept for the output
                    qg_.resize((size_t)n * 2 * qd); matmul(L.q, xn_.data(), n, qg_.data());
                    for (int t = 0; t < n; t++) for (int h = 0; h < hp.n_head; h++) memcpy(&q_[(size_t)t * qd + (size_t)h * hd], &qg_[(size_t)t * 2 * qd + (size_t)h * 2 * hd], hd * 4);
                    matmul(L.k, xn_.data(), n, k_.data());
                    matmul(L.v, xn_.data(), n, v_.data());
                } else {
                    Lin* ws[3] = {&L.q, &L.k, &L.v}; float* ys[3] = {q_.data(), k_.data(), v_.data()};
                    matmul_many(3, ws, ys, xn_.data(), n);
                }
            }
            for (int t = 0; t < n; t++) {
                if (!L.bq.empty()) for (int i = 0; i < qd; i++) q_[(size_t)t * qd + i] += L.bq[i];
                if (!L.bk.empty()) for (int i = 0; i < kvd; i++) k_[(size_t)t * kvd + i] += L.bk[i];
                if (!L.bv.empty()) for (int i = 0; i < kvd; i++) v_[(size_t)t * kvd + i] += L.bv[i];
            }
            // per-head q/k norms, or across all heads at once (OLMo 2, OLMoE: the weight spans the whole projection)
            if (!L.q_norm.empty()) { const bool w = (int)L.q_norm.size() == qd; rmsnorm(q_.data(), L.q_norm.data(), q_.data(), w ? n : n * hp.n_head, w ? qd : hd); }
            if (!L.k_norm.empty()) { const bool w = (int)L.k_norm.size() == kvd; rmsnorm(k_.data(), L.k_norm.data(), k_.data(), w ? n : n * hp.n_kv, w ? kvd : hd); }
            for (int t = 0; t < n; t++) {
                int pos = n_past + t;
                if (!L.nope) { rope(&q_[(size_t)t * qd], hp.n_head, pos, L.swa); rope(&k_[(size_t)t * kvd], hp.n_kv, pos, L.swa); }
                size_t off = ((size_t)li * ctx + pos) * kvd;
                f32_to_f16(&k_[(size_t)t * kvd], &kc_[off], kvd);
                f32_to_f16(&v_[(size_t)t * kvd], &vc_[off], kvd);
            }
            const uint16_t* kbase = &kc_[(size_t)li * ctx * kvd];
            const uint16_t* vbase = &vc_[(size_t)li * ctx * kvd];
            const int span = n_past + 1;
            if (n == 1 && !nc && span >= 128 && !getenv("ITHACA_NO_SPLITATT")) {
                // One token: each head's positions are split over the threads too (a head per task left threads idle
                // or doing two heads while others did one). Each part keeps its own max, sum and output; merged below.
                const int S = std::max(1, std::min(16, span / 64)), H = hp.n_head;
                const int pos = n_past, j00 = L.swa && hp.swa_window && pos + 1 > hp.swa_window ? pos + 1 - hp.swa_window : 0, len = pos + 1 - j00;
                if (attp_.size() < (size_t)H * S * (hd + 2)) attp_.resize((size_t)H * S * (hd + 2));
                pool_.run((int64_t)H * S, 1, [&](int64_t b, int64_t e, int tid) {
                    float* sc = scratch_[tid].data();
                    for (int64_t idx = b; idx < e; idx++) {
                        const int h = (int)(idx / S), part = (int)(idx % S), kvh = h / grp;
                        const int j0 = j00 + (int)((int64_t)len * part / S), j1 = j00 + (int)((int64_t)len * (part + 1) / S);
                        float* P = &attp_[(size_t)idx * (hd + 2)];   // [max, sum, out...]
                        const float* qv = &q_[(size_t)h * hd];
                        float mx = -1e30f;
                        for (int j = j0; j < j1; j++) {
                            float s = dot_f16(qv, kbase + (size_t)j * kvd + kvh * hd, hd) * scale;
                            if (hp.attn_softcap > 0) s = hp.attn_softcap * std::tanh(s / hp.attn_softcap);
                            sc[j - j0] = s; if (s > mx) mx = s;
                        }
                        const int cnt = j1 - j0;
                        float sum = exp_sub(sc, cnt, mx);   // sc[i] = exp(sc[i] - mx), returns the sum
                        float* o = P + 2;
                        memset(o, 0, hd * 4);
                        for (int j = j0; j < j1; j++) axpy_f16(o, sc[j - j0], vbase + (size_t)j * kvd + kvh * hd, hd);
                        P[0] = cnt ? mx : -1e30f; P[1] = sum;
                    }
                });
                for (int h = 0; h < H; h++) {   // merge the parts: rescale each to the overall max
                    float M = -1e30f;
                    for (int part = 0; part < S; part++) M = std::max(M, attp_[((size_t)h * S + part) * (hd + 2)]);
                    float sum = 0;
                    if (!L.sinks.empty()) { M = std::max(M, L.sinks[h]); sum = std::exp(L.sinks[h] - M); }   // a logit with no value
                    float* o = &att_[(size_t)h * hd];
                    memset(o, 0, hd * 4);
                    for (int part = 0; part < S; part++) {
                        const float* P = &attp_[((size_t)h * S + part) * (hd + 2)];
                        if (P[1] == 0) continue;
                        const float f = std::exp(P[0] - M);
                        sum += P[1] * f;
                        for (int i = 0; i < hd; i++) o[i] += f * P[2 + i];
                    }
                    const float inv = 1.f / sum;
                    for (int i = 0; i < hd; i++) o[i] *= inv;
                }
            } else
            pool_.run((int64_t)n * hp.n_head, 1, [&](int64_t b, int64_t e, int tid) {
                float* sc = scratch_[tid].data();
                for (int64_t idx = b; idx < e; idx++) {
                    int t = (int)(idx / hp.n_head), h = (int)(idx % hp.n_head), kvh = h / grp;
                    // causal (or the whole block for image tokens), limited to the window on sliding layers
                    int pos = nc ? n_past + n - 1 : n_past + t;
                    int j0 = L.swa && hp.swa_window && pos + 1 > hp.swa_window ? pos + 1 - hp.swa_window : 0;
                    const float* qv = &q_[(size_t)t * qd + (size_t)h * hd];
                    float mx = -1e30f;
                    for (int j = j0; j <= pos; j++) {
                        float s = dot_f16(qv, kbase + (size_t)j * kvd + kvh * hd, hd) * scale;
                        if (hp.attn_softcap > 0) s = hp.attn_softcap * std::tanh(s / hp.attn_softcap);
                        sc[j] = s; if (s > mx) mx = s;
                    }
                    float sum = 0;
                    if (!L.sinks.empty()) { mx = std::max(mx, L.sinks[h]); sum = std::exp(L.sinks[h] - mx); }   // a logit with no value
                    for (int j = j0; j <= pos; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    float inv = 1.0f / sum;
                    float* o = &att_[(size_t)t * qd + (size_t)h * hd];
                    memset(o, 0, hd * 4);
                    for (int j = j0; j <= pos; j++) axpy_f16(o, sc[j] * inv, vbase + (size_t)j * kvd + kvh * hd, hd);
                }
            });
            if (L.qgate)
                for (int t = 0; t < n; t++) for (int h = 0; h < hp.n_head; h++) for (int i = 0; i < hd; i++)
                    att_[(size_t)t * qd + (size_t)h * hd + i] /= 1.f + std::exp(-qg_[(size_t)t * 2 * qd + (size_t)h * 2 * hd + hd + i]);
            if (L.kva.t) {   // MLA: the first value_length of each padded head
                const int vd = hp.mla_v;
                for (size_t r = 0; r < (size_t)n * hp.n_head; r++) memcpy(&ml1_[r * vd], &att_[r * hd], vd * 4);
                matmul(L.o, ml1_.data(), n, tmp_.data());
            } else
            matmul(L.o, att_.data(), n, tmp_.data());
            if (!L.bo.empty()) for (int t = 0; t < n; t++) for (int i = 0; i < d; i++) tmp_[(size_t)t * d + i] += L.bo[i];
            }
            if (!L.post_attn_norm.empty()) rmsnorm(tmp_.data(), L.post_attn_norm.data(), tmp_.data(), n, d);
            for (size_t i = 0; i < (size_t)n * d; i++) x_[i] += tmp_[i] * hp.res_scale;

            if (hp.no_prenorm) memcpy(xn_.data(), x_.data(), (size_t)n * d * 4);
            else rmsnorm(x_.data(), L.ffn_norm.data(), xn_.data(), n, d);
            const int ff = L.gate.t ? L.gate.rows : L.gateup.t ? L.gateup.rows / 2 : ff_all;
            if (L.gate_exps.t) {
                if (L.shexp) {   // shared experts: dense SwiGLU on every token, (gated and) added, then the routed experts
                    matmul(L.gate, xn_.data(), n, ff1_.data()); matmul(L.up, xn_.data(), n, ff2_.data());
                    act_mul(ff1_.data(), ff2_.data(), (size_t)n * ff, false);
                    matmul(L.down, ff1_.data(), n, tmp_.data());
                    for (int t = 0; t < n; t++) {
                        float g = hp.res_scale;
                        if (!L.shg.empty()) { float s = 0; for (int i = 0; i < d; i++) s += xn_[(size_t)t * d + i] * L.shg[i]; g /= 1.f + std::exp(-s); }
                        for (int i = 0; i < d; i++) x_[(size_t)t * d + i] += g * tmp_[(size_t)t * d + i];
                    }
                }
                moe_cpu(L, n); continue;
            }
            if (L.gateup.t) {
                matmul(L.gateup, xn_.data(), n, tmp_.data());
                for (int t = 0; t < n; t++)
                    for (int i = 0; i < ff; i++)
                        ff1_[(size_t)t * ff + i] = silu(tmp_[(size_t)t * 2 * ff + i]) * tmp_[(size_t)t * 2 * ff + ff + i];
            } else {
                Lin* ws[2] = {&L.gate, &L.up}; float* ys[2] = {ff1_.data(), ff2_.data()};
                matmul_many(2, ws, ys, xn_.data(), n);
                act_mul(ff1_.data(), ff2_.data(), (size_t)n * ff, hp.gelu);
            }
            matmul(L.down, ff1_.data(), n, tmp_.data());
            if (!L.post_ffn_norm.empty()) rmsnorm(tmp_.data(), L.post_ffn_norm.data(), tmp_.data(), n, d);
            for (size_t i = 0; i < (size_t)n * d; i++) x_[i] += tmp_[i] * hp.res_scale;
        }
        stream_flush(n);
        if (c0 + n >= n_all && head_gpu && out_.dptr.load()) {
            CudaTier& cu = cuda();
            if (!on_dev) { cu.htod_async(dX_, x_.data(), (size_t)n * d * 4); on_dev = true; }
            unsigned ud = d; float eps = hp.eps;
            if (evp) { cuda().sync(); g_ev[0] += now_sec() - ev0; }
            double evh = now_sec();
            if (all_logits_ && n > 1) {   // every position (draft verification)
                if (n > loga_rows_) {
                    if (dLOGA_) cu.free(dLOGA_);
                    loga_rows_ = std::max(n, 16); dLOGA_ = cu.alloc((size_t)loga_rows_ * hp.n_vocab * 4);
                }
                unsigned un = n;
                cu.launch(CudaTier::RMSNORM, un, 1, 256, {&dX_, &d_onorm_, &dXN_, &ud, &eps});
                mmq(out_.dptr.load(), out_.gqoff, out_.gkind, dXN_, n, out_.cols, out_.rows, dLOGA_);
                // page-locked rows for draft checks (up to 8): the copy runs at full PCIe speed
                const size_t cnt = (size_t)n * hp.n_vocab;
                if (n <= 8 && !plogA_) plogA_ = (float*)cu.host_alloc((size_t)8 * hp.n_vocab * 4);
                float* lo = n <= 8 && plogA_ ? plogA_ : (logits_.resize(cnt), logits_.data());
                cu.dtoh(lo, dLOGA_, cnt * 4);
                post_logits(lo, cnt);
                n_past += n;
                if (evp) { g_ev[1] += now_sec() - evh; g_ev[2] += now_sec() - ev0; }
                if (c0 + n >= n_all) return lo;
                continue;
            }
            uint64_t last = dX_ + (uint64_t)(n - 1) * d * 4;
            cu.launch(CudaTier::RMSNORM, 1, 1, 256, {&last, &d_onorm_, &dXN_, &ud, &eps});
            cu.matmul_dev(out_.dptr.load(), out_.gqoff, out_.gkind, dXN_, 1, out_.cols, out_.rows, dLOG_);
            cu.dtoh(logits_.data(), dLOG_, (size_t)hp.n_vocab * 4);
            post_logits(logits_.data(), logits_.size());
            n_past += n;
            continue;
        }
        if (on_dev) { cuda().dtoh(x_.data(), dX_, (size_t)n * d * 4); on_dev = false; }
        n_past += n;
        if (c0 + n >= n_all) {
            const int rows = all_logits_ ? n : 1;
            logits_.resize((size_t)rows * hp.n_vocab);
            rmsnorm(&x_[(size_t)(n - rows) * d], out_norm_.data(), xn_.data(), rows, d);
            matmul(out_, xn_.data(), rows, logits_.data());
            post_logits(logits_.data(), logits_.size());
        }
    }
    return logits_.data();
}

std::string Model::tier_json() {
    std::string s = "{\"loaded\":";
    s += loaded_ ? "true" : "false";
    if (!loaded_) return s + ",\"gpu\":\"" + gpu_init_info() + "\"}";
    char buf[256];
    snprintf(buf, sizeof buf, ",\"gpu_mb\":%lld,\"ram_mb\":%lld,\"load_ms\":%.0f,\"threads\":%d,\"ctx\":%d,\"n_past\":%d,\"out\":[%d,%d],\"layers\":[",
             (long long)(gpu_bytes_ >> 20), (long long)(ram_bytes_ >> 20), load_sec_ * 1000, pool_.size(), ctx, n_past,
             out_plan_, out_state_.load());
    s += buf;
    for (size_t i = 0; i < layers_.size(); i++) {
        snprintf(buf, sizeof buf, "%s[%d,%d,%zu]", i ? "," : "", layers_[i].plan.load(), layers_[i].state.load(), layers_[i].bytes() >> 20);
        s += buf;
    }
    s += std::string("],\"dev\":") + (dev_ok_ ? "true" : "false") + ",\"gpu\":\"" + gpu_info + "\",\"arch\":\"" + hp.arch + "\"}";
    return s;
}

// --quanttest <file.gguf>: for each quant type in the file, load one tensor with the GPU converter
// and compare a GPU matmul against a CPU dequantized reference.
int cpu_quant_selftest(const std::wstring& path) {   // --cputest: the CPU int8 dot products against the reference expansion
    GGUF g; std::string err;
    if (!g.open(path, err)) { printf("open failed: %s\n", err.c_str()); return 1; }
    std::vector<int> seen; int bad = 0;
    for (auto& t : g.tensors) {
        if (t.nd != 2 || !has_dot_k(t.type) || t.ne[0] % 256 || std::find(seen.begin(), seen.end(), t.type) != seen.end()) continue;
        seen.push_back(t.type);
        const int cols = (int)t.ne[0], rows = (int)std::min<int64_t>(t.ne[1], 1024), nb = cols / 256;
        const size_t rb = gtype_row_bytes(t.type, cols);
        std::vector<float> x(cols), row(cols);
        uint32_t sd = 7; for (auto& v : x) { sd = sd * 1664525 + 1013904223; v = ((sd >> 8) & 0xFFFF) / 32768.f - 1.f; }
        std::vector<BQ8K> q(nb); quantize_act_k(x.data(), q.data(), cols);
        double num = 0, den = 0;
        for (int r = 0; r < rows; r++) {
            dequant_row(t.type, t.data + r * rb, row.data(), cols);
            double a = 0; for (int i = 0; i < cols; i++) a += (double)row[i] * x[i];
            const double y = dot_k(t.type, t.data + r * rb, q.data(), nb);
            num += (y - a) * (y - a); den += a * a;
        }
        const double e = std::sqrt(num / std::max(den, 1e-30));
        double t0 = now_sec(); volatile float sink = 0; int reps = 0;
        do { for (int r = 0; r < rows; r++) sink = sink + dot_k(t.type, t.data + r * rb, q.data(), nb); reps++; } while (now_sec() - t0 < 0.3);
        const double gbs = (double)rows * rb * reps / (now_sec() - t0) / 1e9;
        printf("  %-6s %-30s rel.err %.5f  one thread %.1f GB/s  %s\n", gtype_name(t.type), t.name.c_str(), e, gbs, e < 0.02 ? "OK" : "BAD");
        bad += e >= 0.02;
    }
    return bad;
}

int quant_selftest(const std::wstring& path) {
    GGUF g; std::string err;
    if (!g.open(path, err)) { printf("open failed: %s\n", err.c_str()); return 1; }
    CudaTier& cu = Model::cuda();
    if (!cu.ok()) { printf("no GPU\n"); return 1; }
    HANDLE fh = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    std::vector<int> seen;
    for (auto& t : g.tensors) {
        static const bool layer0 = getenv("ITHACA_MMBENCH") && !strcmp(getenv("ITHACA_MMBENCH"), "layer");   // every matrix of block 0
        if ((t.nd != 2 && t.nd != 3) || !CudaTier::can_load(t.type)) continue;   // 3-D: expert 0 of a stack
        if (layer0 ? t.name.rfind("blk.0.", 0) != 0 : std::find(seen.begin(), seen.end(), t.type) != seen.end()) continue;
        seen.push_back(t.type);
        int cols = (int)t.ne[0], rows = (int)std::min<int64_t>(t.ne[1], getenv("ITHACA_QT_ROWS") ? atoi(getenv("ITHACA_QT_ROWS")) : 512);
        if (getenv("ITHACA_QT_COLS") && t.ne[0] % 256 == 0) {   // the same blocks read as a matrix of another width (rows of odd block counts)
            const int c2 = atoi(getenv("ITHACA_QT_COLS"));
            if (c2 > 0 && c2 % 256 == 0) { rows = (int)std::min<int64_t>(t.ne[0] * t.ne[1] / c2, rows); cols = c2; }
        }
        size_t nbytes = gtype_row_bytes(t.type, cols) * rows;
        int kind; uint64_t qoff;
        uint64_t W = cu.load_weight(fh, (uint64_t)(t.data - g.base), nbytes, t.type, rows, cols, kind, qoff);
        if (!W) { printf("  %-6s load failed\n", gtype_name(t.type)); continue; }
        std::vector<float> x(cols), y(rows), ref(rows), row(cols);
        uint32_t s = 1; for (auto& v : x) { s = s * 1664525 + 1013904223; v = ((s >> 8) & 0xFFFF) / 32768.f - 1.f; }
        cu.matmul(W, qoff, kind, x.data(), 1, cols, rows, y.data());
        double num = 0, den = 0;
        for (int r = 0; r < rows; r++) {
            dequant_row(t.type, t.data + r * gtype_row_bytes(t.type, cols), row.data(), cols);
            double a = 0; for (int c = 0; c < cols; c++) a += (double)row[c] * x[c];
            num += (y[r] - a) * (y[r] - a); den += a * a;
        }
        double e = std::sqrt(num / std::max(den, 1e-30));
        printf("  %-6s %-28s rel.err %.5f  %s\n", gtype_name(t.type), t.name.c_str(), e, e < 0.02 ? "OK" : "BAD");
        {   // several tokens at once (prompts use other kernels): each token row checked against its own reference
            const int T = 11; std::vector<float> X((size_t)T * cols), Y((size_t)T * rows);
            for (auto& v : X) { s = s * 1664525 + 1013904223; v = ((s >> 8) & 0xFFFF) / 32768.f - 1.f; }
            bool ran = cu.matmul(W, qoff, kind, X.data(), T, cols, rows, Y.data());
            double n2 = 0, d2 = 0;
            for (int r = 0; r < rows; r++) {
                dequant_row(t.type, t.data + r * gtype_row_bytes(t.type, cols), row.data(), cols);
                for (int k = 0; k < T; k++) { double a = 0; for (int c = 0; c < cols; c++) a += (double)row[c] * X[(size_t)k * cols + c]; double g = Y[(size_t)k * rows + r]; n2 += (g - a) * (g - a); d2 += a * a; }
            }
            double e2 = std::sqrt(n2 / std::max(d2, 1e-30));
            printf("  %-6s %-28s %d tokens: %s rel.err %.5f  %s\n", gtype_name(t.type), t.name.c_str(), T, ran ? "ran," : "LAUNCH FAILED,", e2, ran && e2 < 0.02 ? "OK" : "BAD");
        }
        {   // a prompt chunk through the int8 tensor-core matmuls, as Model::mmq picks them (Q3_K also through Q8_0)
            std::string ge; if (!gx().ok()) gx().init(ge);
            const int T = 64; std::vector<float> X((size_t)T * cols), Y((size_t)T * rows);
            for (auto& v : X) { s = s * 1664525 + 1013904223; v = ((s >> 8) & 0xFFFF) / 32768.f - 1.f; }
            uint64_t dX = cu.alloc(X.size() * 4), dY = cu.alloc(Y.size() * 4);
            const size_t nblk = (size_t)rows * (cols / 32), qo = (nblk * 2 + 255) / 256 * 256;
            uint64_t dQ8 = kind >= CudaTier::K_IQ ? cu.alloc(qo + nblk * 32) : 0;
            cu.htod(dX, X.data(), X.size() * 4);
            auto check = [&](const char* how, bool ran) {
                if (!ran) { printf("  %-6s %-28s prompt %-8s: no kernel\n", gtype_name(t.type), t.name.c_str(), how); return; }
                cu.dtoh(Y.data(), dY, Y.size() * 4);
                double n2 = 0, d2 = 0;
                for (int r = 0; r < rows; r++) {
                    dequant_row(t.type, t.data + r * gtype_row_bytes(t.type, cols), row.data(), cols);
                    for (int k = 0; k < T; k++) { double a = 0; for (int c2 = 0; c2 < cols; c2++) a += (double)row[c2] * X[(size_t)k * cols + c2]; double gv = Y[(size_t)k * rows + r]; n2 += (gv - a) * (gv - a); d2 += a * a; }
                }
                const double e3 = std::sqrt(n2 / std::max(d2, 1e-30));
                printf("  %-6s %-28s prompt %-8s: rel.err %.5f  %s\n", gtype_name(t.type), t.name.c_str(), how, e3, e3 < 0.02 ? "OK" : "BAD");
            };
            if (kind < CudaTier::K_IQ) check("int8", gx().can_mmq(kind) && gx().linear_quant(dX, T, cols, W, W + qoff, kind, rows, dY));
            else {
                const int rk = raw_kind_of(t.type, cols);
                if (rk > 0) check("native", gx().can_mmq(rk) && gx().linear_quant(dX, T, cols, W, W, rk, rows, dY));
                check("via Q8_0", dQ8 && cu.iq_to_q8(W, kind, cols, rows, dQ8, dQ8 + qo) && gx().linear_quant(dX, T, cols, dQ8, dQ8 + qo, CudaTier::K_Q8_0, rows, dY));
            }
            cu.free(dX); cu.free(dY); if (dQ8) cu.free(dQ8);
        }
        if (getenv("ITHACA_PPBENCH")) {   // full-size tensor, a 512-token prompt through the int8 tensor-core matmul
            int R = (int)t.ne[1]; size_t nb2 = gtype_row_bytes(t.type, cols) * R; int k2; uint64_t q2;
            uint64_t W2 = cu.load_weight(fh, (uint64_t)(t.data - g.base), nb2, t.type, R, cols, k2, q2);
            std::string ge; if (!gx().ok()) gx().init(ge);
            const int M = 512; uint64_t X = cu.alloc((size_t)M * cols * 4), Y = cu.alloc((size_t)M * R * 4);
            std::vector<float> hx((size_t)M * cols); for (auto& v : hx) { s = s * 1664525 + 1013904223; v = ((s >> 8) & 0xFFFF) / 32768.f - 1.f; }
            cu.htod(X, hx.data(), hx.size() * 4);
            const int rk2 = raw_kind_of(t.type, cols), kk = rk2 > 0 ? rk2 : k2; const uint64_t S2 = rk2 > 0 ? W2 : W2 + q2;
            if (W2 && X && Y && gx().can_mmq(kk) && gx().linear_quant(X, M, cols, W2, S2, kk, R, Y)) {
                cu.sync(); const int it = 20; double t0 = now_sec();
                for (int i = 0; i < it; i++) gx().linear_quant(X, M, cols, W2, S2, kk, R, Y, true);
                cu.sync(); double us = (now_sec() - t0) / it * 1e6;
                printf("      prompt 512 x %d x %d: %8.1f us  %.1f TOPS\n", R, cols, us, 2.0 * M * R * cols / (us * 1e6));
            } else printf("      prompt: no int8 tensor-core path for this type\n");
            cu.free(X); cu.free(Y); cu.free(W2);
        }
        if (getenv("ITHACA_MMBENCH")) {   // full-size tensor, time n = 1..8 tokens
            int R = (int)t.ne[1]; size_t nb2 = gtype_row_bytes(t.type, cols) * R; int k2; uint64_t q2;
            uint64_t W2 = cu.load_weight(fh, (uint64_t)(t.data - g.base), nb2, t.type, R, cols, k2, q2);
            uint64_t X = cu.alloc((size_t)8 * cols * 4), Y = cu.alloc((size_t)8 * R * 4);
            for (int n : {1, 2, 4, 6, 8}) {
                cu.matmul_dev(W2, q2, k2, X, n, cols, R, Y); cu.sync();
                double t0 = now_sec();
                for (int it = 0; it < 50; it++) cu.matmul_dev(W2, q2, k2, X, n, cols, R, Y);
                cu.sync();
                double us = (now_sec() - t0) / 50 * 1e6;
                printf("      n=%d  %7.1f us  (%.0f GB/s of weights)\n", n, us, CudaTier::gpu_bytes(t.type, R, cols) / (us * 1e3));
            }
            cu.free(X); cu.free(Y); cu.free(W2);
        }
        cu.free(W);
    }
    CloseHandle(fh);
    return 0;
}

int gpu_scan_selftest() {   // --scantest: the register Mamba-2 prompt scan against k_ssm_scan on random data, every state size
    CudaTier cu; std::string info;
    if (!cu.init(info)) { printf("no GPU: %s\n", info.c_str()); return 1; }
    struct Cfg { unsigned ds, di, nh, ng, n; };
    const Cfg cfgs[] = {{64, 2048, 32, 1, 37}, {64, 1024, 64, 2, 512}, {128, 3072, 48, 1, 512}, {128, 2048, 64, 2, 23}, {128, 8192, 128, 8, 300}, {256, 4096, 64, 8, 129}, {256, 2048, 16, 1, 512}};
    int bad = 0; uint32_t sd = 1;
    auto rnd = [&](float lo, float hi) { sd = sd * 1664525 + 1013904223; return lo + (hi - lo) * ((sd >> 8) & 0xFFFFFF) / 16777216.f; };
    for (const Cfg& g : cfgs) {
        unsigned un = g.n, di = g.di, ds = g.ds, ng = g.ng, nh = g.nh, hdim = di / nh, hpg = nh / ng;
        unsigned xbc = di + 2 * ng * ds, tot = di + xbc + nh, dto = di + xbc, bo = di, co = di + ng * ds;
        std::vector<float> X((size_t)un * xbc), ZX((size_t)un * tot), dtb(nh), A(nh), D(nh), S((size_t)di * ds);
        for (auto& v : X) v = rnd(-1, 1);
        for (auto& v : ZX) v = rnd(-3, 1);
        for (unsigned h = 0; h < nh; h++) { dtb[h] = rnd(-1, 0.5f); A[h] = -std::exp(rnd(-1, 2)); D[h] = rnd(-1, 1); }
        for (auto& v : S) v = rnd(-0.5f, 0.5f);
        uint64_t dX = cu.alloc(X.size() * 4), dZ = cu.alloc(ZX.size() * 4), db = cu.alloc(nh * 4), dA = cu.alloc(nh * 4), dD = cu.alloc(nh * 4), dS = cu.alloc(S.size() * 4), dY = cu.alloc((size_t)un * di * 4);
        cu.htod(dX, X.data(), X.size() * 4); cu.htod(dZ, ZX.data(), ZX.size() * 4); cu.htod(db, dtb.data(), nh * 4); cu.htod(dA, A.data(), nh * 4); cu.htod(dD, D.data(), nh * 4);
        std::vector<float> so(S.size()), sn(S.size()), yo((size_t)un * di), yn((size_t)un * di);
        cu.htod(dS, S.data(), S.size() * 4);
        cu.launch(CudaTier::SSM_SCAN, di / (256 / ds), 1, 256, {&dX, &dZ, &db, &dA, &dD, &dS, &dY, &un, &xbc, &tot, &dto, &di, &ds, &hdim, &hpg, &bo, &co});
        cu.dtoh(so.data(), dS, S.size() * 4); cu.dtoh(yo.data(), dY, yo.size() * 4);
        cu.htod(dS, S.data(), S.size() * 4);
        const unsigned rb = 128 / (ds / 32);
        const int op = ds == 64 ? CudaTier::SSM_SCANR2 : ds == 128 ? CudaTier::SSM_SCANR4 : CudaTier::SSM_SCANR8;
        cu.launch((CudaTier::Op)op, di / rb, 1, 128, {&dX, &dZ, &db, &dA, &dD, &dS, &dY, &un, &xbc, &tot, &dto, &di, &ds, &hdim, &hpg, &bo, &co});
        cu.dtoh(sn.data(), dS, S.size() * 4); cu.dtoh(yn.data(), dY, yn.size() * 4);
        {   // CPU reference in double
            std::vector<double> St(S.begin(), S.end()); double eo = 0, en = 0, mx = 0;
            for (unsigned t = 0; t < un; t++)
                for (unsigned r = 0; r < di; r++) {
                    const unsigned h = r / hdim, gg = h / hpg;
                    double dt = ZX[(size_t)t * tot + dto + h] + dtb[h]; dt = dt > 20 ? dt : std::log1p(std::exp(dt));
                    const double da = std::exp(dt * A[h]), x = X[(size_t)t * xbc + r]; double y = 0;
                    for (unsigned k = 0; k < ds; k++) {
                        double& st = St[(size_t)r * ds + k];
                        st = st * da + dt * x * X[(size_t)t * xbc + bo + gg * ds + k];
                        y += st * X[(size_t)t * xbc + co + gg * ds + k];
                    }
                    y += D[h] * x;
                    const size_t i = (size_t)t * di + r;
                    eo = std::max(eo, std::fabs(yo[i] - y)); en = std::max(en, std::fabs(yn[i] - y)); mx = std::max(mx, std::fabs(y));
                }
            printf("     reference: old kernel off by %.3g, new by %.3g (max %.3g)\n", eo, en, mx);
        }
        double ms = 0, as = 0, my = 0, ay = 0;
        for (size_t i = 0; i < so.size(); i++) { ms = std::max(ms, (double)std::fabs(so[i] - sn[i])); as = std::max(as, (double)std::fabs(so[i])); }
        for (size_t i = 0; i < yo.size(); i++) { my = std::max(my, (double)std::fabs(yo[i] - yn[i])); ay = std::max(ay, (double)std::fabs(yo[i])); }
        const bool ok = ms <= 1e-5 * as + 1e-12 && my <= 1e-5 * ay + 1e-12 && ay > 0;
        printf("%s ds %u di %u heads %u groups %u tokens %u: y %.3g of %.3g, state %.3g of %.3g\n", ok ? "ok  " : "BAD ", ds, di, nh, ng, un, my, ay, ms, as);
        bad += !ok;
        for (uint64_t p : {dX, dZ, db, dA, dD, dS, dY}) cu.free(p);
    }
    return bad ? 1 : 0;
}
