// Ithaca: double-click to start. Serves a chat UI on http://127.0.0.1:7860 and opens your browser.
// CLI: Ithaca.exe --model path.gguf --prompt "hello" [-n 128] [--threads N] [--ctx N] [--vram MB] [--ram MB]
#include <thread>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <shellapi.h>
#include "chat.h"
#include "privacy.h"
#include "json.h"
#include <cstdio>
#include <algorithm>

extern const char* kIndexHtml;
extern std::wstring g_store_dir;
bool handle_store(const std::string& method, const std::string& path, const std::string& body, int& code, std::string& type, std::string& out);
bool handle_hub(const std::string& method, const std::string& path, const std::string& body, int& code, std::string& type, std::string& out);
bool handle_agent(const std::string& method, const std::string& path, const std::string& body, int& code, std::string& type, std::string& out);

static Model g_model, g_draft;   // g_draft: small model for speculative decoding
static Vision g_vision;
static Chat g_chat(g_model, &g_vision);
static bool g_has_vision = false;   // an mmproj for the loaded model sits next to it

std::string b64decode(const std::string& in) {
    static int T[256]; static bool init = false;
    if (!init) { for (int i = 0; i < 256; i++) T[i] = -1; const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; i++) T[(unsigned char)a[i]] = i; init = true; }
    size_t s = in.find(','); s = (in.compare(0, 5, "data:") == 0 && s != std::string::npos) ? s + 1 : 0;   // accept data: URLs
    std::string out; int v = 0, bits = 0;
    for (size_t i = s; i < in.size(); i++) {
        int c = T[(unsigned char)in[i]];
        if (c < 0) continue;
        v = (v << 6) | c; bits += 6;
        if (bits >= 8) { bits -= 8; out += (char)((v >> bits) & 0xFF); }
    }
    return out;
}
static std::vector<Msg> parse_msgs(const J& arr) {
    std::vector<Msg> msgs;
    for (auto& m : arr.a) {
        Msg x{m["role"].str("user"), m["content"].str(), {}};
        for (auto& im : m["images"].a) x.images.push_back(b64decode(im.str()));
        msgs.push_back(std::move(x));
    }
    return msgs;
}
static std::mutex g_gen;           // one generation / load at a time
static std::atomic<bool> g_stop{false};
[[noreturn]] static void quit_now();
std::atomic<bool> g_busy{false};
// Editions (build flag ITHACA_EDITION, or --window <edition>): "" is the classic exe that opens your browser;
// "app", "chat", "image", "video", "audio" open Ithaca's own window (appwin.cpp) showing everything or one part.
#ifndef ITHACA_EDITION
#define ITHACA_EDITION ""
#endif
static std::string g_edition = ITHACA_EDITION;
static std::atomic<int> g_bound_port{0};
static int serve(int port, bool open_browser, bool explicit_port);
// What the model is busy with, for the status shown on every page: "chat", "coding", "orchestration", "api", "load:<name>"
static std::mutex g_task_m;
static std::string g_task;
struct Task {
    explicit Task(const std::string& t) { std::lock_guard<std::mutex> l(g_task_m); g_task = t; }
    ~Task() { std::lock_guard<std::mutex> l(g_task_m); g_task.clear(); }
};
static std::string task_now() { std::lock_guard<std::mutex> l(g_task_m); return g_task; }
static std::string g_last_stats = "{}";
static std::mutex g_stats_m;
static LoadOpts g_opts;
static std::vector<std::wstring> g_extra_dirs;
static std::wstring g_cfg_path, g_exe_dir;

static std::mutex g_draft_m;
static std::string g_draft_state = "off";   // shown in the UI
// Speculative decoding: loads `path` as the draft model into whatever VRAM the main model left over.
// A draft only helps when it runs entirely on the GPU, so anything else is unloaded again.
// Returns "" when the draft is active, otherwise the reason it isn't.
static std::string attach_draft(const std::wstring& path) {
    g_chat.set_draft(nullptr);
    g_draft.unload();
    if (!g_model.loaded() || !g_model.gpu_bytes()) return "needs the main model on the GPU";
    LoadOpts o = g_opts; o.vram_mb = 1 << 20; o.ram_mb = 0;
    std::string err;
    // The draft's KV cache can be the biggest part; when VRAM is short, give it a shorter context.
    // Past that length the chat simply continues without drafting.
    for (int ctx = std::max(1024, o.ctx); ctx >= 1024; ctx /= 2) {
        o.ctx = ctx;
        if (!g_draft.load(path, o, err)) return err; if (g_draft.recurrent()) { g_draft.unload(); return "draft model has state layers"; }
        while (g_draft.migrating()) Sleep(20);
        if (g_draft.fully_on_gpu()) {
            g_chat.set_draft(&g_draft);
            // the draft lives in VRAM the main model may need later: it steps aside when the chat grows
            g_model.on_vram_short = [] {
                if (!g_chat.draft()) return false;
                g_chat.set_draft(nullptr); g_draft.unload();
                std::lock_guard<std::mutex> l(g_draft_m); g_draft_state = "paused: the conversation needed its VRAM";
                return true;
            };
            return "";
        }
        g_draft.unload();
    }
    size_t fr = 0, tot = 0; Model::cuda().mem_info(fr, tot);
    return "not enough free VRAM for the draft model (" + std::to_string(fr >> 20) + " MB free)";
}

// ---------- config ----------
static void save_cfg() {
    std::string s = "{\"model\":" + json_esc(g_model.path_utf8) + ",\"threads\":" + std::to_string(g_opts.threads) +
                    ",\"ctx\":" + std::to_string(g_opts.ctx) + ",\"vram_mb\":" + std::to_string(g_opts.vram_mb) +
                    ",\"ram_mb\":" + std::to_string(g_opts.ram_mb) + ",\"dirs\":[";
    for (size_t i = 0; i < g_extra_dirs.size(); i++) s += (i ? "," : "") + json_esc(w_to_utf8(g_extra_dirs[i]));
    s += "]}";
    FILE* f = _wfopen(g_cfg_path.c_str(), L"wb");
    if (f) { fwrite(s.data(), 1, s.size(), f); fclose(f); }
}
static std::string load_cfg() {
    FILE* f = _wfopen(g_cfg_path.c_str(), L"rb");
    if (!f) return "";
    std::string txt; char b[4096]; size_t r;
    while ((r = fread(b, 1, sizeof b, f)) > 0) txt.append(b, r);
    fclose(f);
    J j; if (!json_parse(txt, j)) return "";
    g_opts.threads = (int)j["threads"].num(0); g_opts.ctx = (int)j["ctx"].num(4096);
    g_opts.vram_mb = (int64_t)j["vram_mb"].num(-1); g_opts.ram_mb = (int64_t)j["ram_mb"].num(-1);
    for (auto& d : j["dirs"].a) g_extra_dirs.push_back(utf8_to_w(d.str()));
    return j["model"].str();
}

// ---------- model discovery ----------
static void scan(const std::wstring& dir, int depth, std::vector<std::pair<std::wstring, uint64_t>>& out) {
    if (depth > 5) return;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        std::wstring n = fd.cFileName;
        if (n == L"." || n == L"..") continue;
        std::wstring p = dir + L"\\" + n;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (n[0] != L'.' && n != L"node_modules") scan(p, depth + 1, out);
            continue;
        }
        if (n.size() < 5 || _wcsicmp(n.c_str() + n.size() - 5, L".gguf") != 0) continue;
        std::wstring lo = n; for (auto& c : lo) c = towlower(c);
        if (lo.rfind(L"incomplete", 0) == 0 || lo.find(L"mmproj") != std::wstring::npos) continue;
        if (lo.find(L"-of-0000") != std::wstring::npos) continue;  // split shards
        out.push_back({p, ((uint64_t)fd.nFileSizeHigh << 32) | fd.nFileSizeLow});
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}
static std::vector<std::pair<std::wstring, uint64_t>> model_files() {
    std::vector<std::wstring> dirs = {g_exe_dir + L"\\models"};
    wchar_t buf[MAX_PATH];
    if (GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH)) dirs.push_back(std::wstring(buf) + L"\\nomic.ai\\GPT4All");
    if (GetEnvironmentVariableW(L"USERPROFILE", buf, MAX_PATH)) {
        std::wstring u = buf;
        for (auto s : {L"\\.lmstudio\\models", L"\\.cache\\lm-studio\\models", L"\\models", L"\\Documents\\models", L"\\Downloads"}) dirs.push_back(u + s);
    }
    for (auto& d : g_extra_dirs) dirs.push_back(d);
    std::vector<std::pair<std::wstring, uint64_t>> found;
    for (auto& d : dirs) scan(d, d.find(L"Downloads") != std::wstring::npos ? 4 : 0, found);
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    return found;
}
// What a GGUF holds, from its header: parameters (total and, for mixture-of-experts, used per token), architecture,
// and whether Ithaca can run it (with the reason when not). Cached per file and size.
struct ModelInfo { std::string json; };
static std::string fmt_params(double n) {
    char b[32];
    if (n >= 1e9) snprintf(b, sizeof b, n >= 1e10 ? "%.0fB" : "%.1fB", n / 1e9); else snprintf(b, sizeof b, "%.0fM", n / 1e6);
    return b;
}
// What each model file is (architecture, size, supported?) costs a read of its header, and a fresh start with dozens
// of models took ~20 s of disk reads before the model list showed. The answers are kept in memory and on disk
// (store\model_info.cache: path, size, info per line) and only files that are new or changed size are read again.
static std::mutex g_mi_m;
static std::map<std::wstring, std::pair<uint64_t, std::string>> g_mi_cache;
static bool g_mi_loaded = false;
static std::wstring mi_file() { return g_store_dir + L"\\model_info.cache"; }
static void mi_load() {
    if (g_mi_loaded) return;
    g_mi_loaded = true;
    FILE* f = _wfopen(mi_file().c_str(), L"rb"); if (!f) return;
    std::string all; char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) all.append(b, r); fclose(f);
    for (size_t p = 0; p < all.size();) {
        size_t e = all.find('\n', p); if (e == std::string::npos) e = all.size();
        std::string line = all.substr(p, e - p); p = e + 1;
        size_t t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        g_mi_cache[utf8_to_w(line.substr(0, t1))] = {strtoull(line.c_str() + t1 + 1, nullptr, 10), line.substr(t2 + 1)};
    }
}
static void mi_save() {
    std::string s;
    for (auto& kv : g_mi_cache) s += w_to_utf8(kv.first) + "\t" + std::to_string(kv.second.first) + "\t" + kv.second.second + "\n";
    std::wstring tmp = mi_file() + L".tmp";
    FILE* f = _wfopen(tmp.c_str(), L"wb"); if (!f) return;
    bool ok = fwrite(s.data(), 1, s.size(), f) == s.size(); fclose(f);
    if (ok) MoveFileExW(tmp.c_str(), mi_file().c_str(), MOVEFILE_REPLACE_EXISTING);
}
static std::string model_info_json(const std::wstring& path, uint64_t size) {
    { std::lock_guard<std::mutex> l(g_mi_m); mi_load(); auto it = g_mi_cache.find(path); if (it != g_mi_cache.end() && it->second.first == size) return it->second.second; }
    GGUF g; std::string err, out;
    if (!g.open(path, err)) out = ",\"supported\":false,\"why\":" + json_esc("Can't read this file: " + err);
    else {
        const std::string a = g.gets("general.architecture");
        double total = 0, exps = 0; std::string bad_type;
        bool ssm = false;
        for (auto& t : g.tensors) {
            double n = (double)t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            total += n;
            if (t.name.find("_exps.") != std::string::npos) exps += n;
            if (t.name.find(".ssm_") != std::string::npos) ssm = true;
            if (!gtype_supported(t.type) && bad_type.empty()) bad_type = gtype_name(t.type);
        }
        const int64_t E = g.geti(a + ".expert_count", 0), K = g.geti(a + ".expert_used_count", 0);
        static const char* ok_arch[] = {"llama", "qwen2", "qwen2vl", "qwen3", "phi3", "granite", "mistral", "gemma3", "granitemoe", "qwen3moe", "gpt-oss", "granitehybrid", "ernie4_5", "smollm3", "olmo2", "olmoe", "gemma2", "lfm2", "qwen35", "qwen2moe", "deepseek2"};
        const bool arch_ok = std::find_if(std::begin(ok_arch), std::end(ok_arch), [&](const char* x) { return a == x; }) != std::end(ok_arch);
        std::string why;
        if (a == "clip" || a == "mmproj") why = "Image projector for a vision model, not a chat model. Keep it next to its model.";
        else if (g.geti("split.count", 1) > 1 && g.geti("split.no", 0) > 0) why = "Later part of a split model: load its first part (-00001-of-...).";
        else if (ssm && !arch_ok) why = "Hybrid models (Mamba or linear-attention layers) aren't supported yet.";
        else if (a == "deepseek2" && g.geti(a + ".expert_gating_func", 1) == 2) why = "DeepSeek V3-style routing isn't supported yet.";
        else if (a == "deepseek2" && !g.get("blk.0.attn_kv_b.weight")) why = "This DeepSeek file was made by a newer converter (split attn_kv_b), which isn't supported yet.";
        else if (!arch_ok) why = "The '" + a + "' architecture isn't supported yet.";
        else if (!bad_type.empty()) why = "Uses the " + bad_type + " weight format, which isn't supported yet.";
        out = ",\"arch\":" + json_esc(a) + ",\"params\":" + json_esc(total > 0 ? fmt_params(total) : "");
        if (E > 1 && K > 0 && exps > 0) out += ",\"active\":" + json_esc(fmt_params(total - exps + exps * K / E));
        out += std::string(",\"supported\":") + (why.empty() ? "true" : "false") + (why.empty() ? "" : ",\"why\":" + json_esc(why));
    }
    std::lock_guard<std::mutex> l(g_mi_m); g_mi_cache[path] = {size, out}; mi_save();
    return out;
}
static std::string models_json() {
    auto found = model_files();
    std::string s = "[";
    for (size_t i = 0; i < found.size(); i++) {
        std::wstring name = found[i].first.substr(found[i].first.find_last_of(L'\\') + 1);
        s += (i ? "," : "") + std::string("{\"path\":") + json_esc(w_to_utf8(found[i].first)) + ",\"name\":" +
             json_esc(w_to_utf8(name)) + ",\"mb\":" + std::to_string(found[i].second >> 20) + model_info_json(found[i].first, found[i].second) + "}";
    }
    return s + "]";
}

// ---------- automatic speculative decoding ----------
// After a model loads, look for a much smaller model with the same tokenizer and run it as the draft.
static std::atomic<int> g_load_gen{0};
static void set_draft_state(const std::string& s) { std::lock_guard<std::mutex> l(g_draft_m); g_draft_state = s; }
static bool spec_enabled() {
    std::wstring p = g_store_dir + L"\\server.json";   // a server-wide setting (devices' own settings are private)
    FILE* f = _wfopen(p.c_str(), L"rb");
    if (!f) return true;
    std::string t; char b[4096]; size_t r;
    while ((r = fread(b, 1, sizeof b, f)) > 0) t.append(b, r);
    fclose(f);
    J j; json_parse(t, j);
    const J& v = j["spec_decode"];
    return v.t == J::BOOL ? v.b : true;
}
// Compatible draft models, best first (same family, then larger = better guesses).
static std::vector<std::wstring> find_drafts() {
    std::wstring main = utf8_to_w(g_model.path_utf8);
    for (auto& c : main) if (c == L'/') c = L'\\';   // the file list uses backslashes
    uint64_t main_sz = 0;
    for (auto& f : model_files()) if (_wcsicmp(f.first.c_str(), main.c_str()) == 0) main_sz = f.second;
    if (!main_sz) return {};
    static const char* ok_arch[] = {"llama", "qwen2", "qwen3", "phi3", "granite", "mistral", "gemma3", "granitemoe", "qwen3moe", "gpt-oss", "granitehybrid", "ernie4_5", "smollm3", "olmo2", "olmoe", "gemma2", "lfm2", "qwen35", "qwen2moe", "deepseek2"};
    std::vector<std::pair<int, std::wstring>> found;
    const int nv = g_model.tok.n_vocab();
    for (auto& f : model_files()) {
        if (f.second * 6 > main_sz || f.second < (50u << 20) || _wcsicmp(f.first.c_str(), main.c_str()) == 0) continue;
        GGUF g; std::string err;
        if (!g.open(f.first, err)) continue;
        std::string a = g.gets("general.architecture");
        if (std::find_if(std::begin(ok_arch), std::end(ok_arch), [&](const char* x) { return a == x; }) == std::end(ok_arch)) continue;
        Tokenizer t;
        if (!t.load(g, err)) continue;
        // Same vocabulary: sizes within a few percent and nearly every sampled token string identical.
        // Families often share the base vocabulary but differ in a few special tokens at the end
        // (Qwen2.5 vs Qwen3); that's fine, since a wrong guess is simply rejected by the main model.
        int dv = t.n_vocab(), n = std::min(nv, dv);
        if (std::abs(nv - dv) > nv / 50 + 512) continue;
        int checked = 0, match = 0;
        for (int i = 0; i < n; i += 7) { checked++; match += t.text(i) == g_model.tok.text(i); }
        if (match < checked * 98 / 100) continue;
        int score = (a == g_model.hp.arch ? 1000000 : 0) + (int)(f.second >> 20);   // same family first, then the largest that is still small
        found.push_back({score, f.first});
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::wstring> out;
    for (auto& f : found) out.push_back(f.second);
    return out;
}
static void start_draft(bool force = false) {   // force: the user just switched it on
    const int gen = ++g_load_gen;
    if (!force && !spec_enabled()) { g_chat.lookup = false; set_draft_state("off"); return; }
    if (g_model.recurrent()) { g_chat.lookup = false; set_draft_state("not available: this model's state layers can't undo rejected guesses"); return; }
    if (g_model.hp.n_expert > 0) {   // every guessed token pulls in its own experts: checking costs more than it saves
        g_chat.lookup = false; set_draft_state("not used with mixture-of-experts models: checking guesses costs them more than it saves"); return;
    }
    g_chat.lookup = true;   // until a draft model is attached: guesses from the conversation itself
    set_draft_state("looking for a draft model");
    std::thread([gen] {
        while (g_model.migrating() && gen == g_load_gen) Sleep(50);
        std::lock_guard<std::mutex> l(g_gen);
        if (gen != g_load_gen || !g_model.loaded()) return;
        std::vector<std::wstring> ds = find_drafts();
        if (ds.empty()) { set_draft_state("lookup"); return; }
        std::string why;
        for (auto& d : ds) {   // when the best draft doesn't fit next to the main model, a smaller one may
            why = attach_draft(d);
            if (why.empty()) { set_draft_state("on: " + w_to_utf8(d.substr(d.find_last_of(L"\\/") + 1))); return; }
        }
        set_draft_state("off: " + why);
    }).detach();
}
static void stop_draft(const char* why) {
    ++g_load_gen;
    g_chat.set_draft(nullptr);
    g_draft.unload();
    set_draft_state(why);
}

static bool do_load(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> l(g_gen);
    stop_draft("off");
    g_chat.reset();
    g_vision.unload();
    if (!g_model.load(utf8_to_w(path), g_opts, err)) return false;
    g_has_vision = !find_mmproj(utf8_to_w(path), g_model.hp.n_embd).empty();
    save_cfg();
    start_draft();
    return true;
}

// VRAM handoff for media jobs: the chat model gives back its GPU memory while an image/video/speech
// job runs (Windows would otherwise page GPU memory over PCIe), then reloads in the background.
static std::string g_released_path, g_released_name;   // name: shown while the model is unloaded for a media job
static std::mutex g_release_m;
void chat_model_release() {
    std::lock_guard<std::mutex> rl(g_release_m);
    std::lock_guard<std::mutex> l(g_gen);
    if (!g_model.loaded() || g_model.gpu_bytes() == 0) return;
    g_released_path = g_model.path_utf8; g_released_name = g_model.hp.name;
    stop_draft("paused while media is generated");
    g_chat.reset();
    if (!g_model.park()) g_model.unload();   // parked: weights wait in RAM and return in a fraction of a second
}
// True while the chat model is still moving into VRAM (right after a load or a restore): the VRAM it is about to
// take still looks free, so a media job starting now has to count it as taken.
bool chat_model_settling() { return g_model.loaded() && g_model.migrating(); }
void media_release_engines();
void chat_model_restore() {
    std::lock_guard<std::mutex> rl(g_release_m);
    if (g_released_path.empty()) return;
    media_release_engines();
    std::string p = g_released_path, err;
    g_released_path.clear();
    std::lock_guard<std::mutex> l(g_gen);
    if (g_model.parked()) { if (g_model.wake()) start_draft(); else { g_model.unload(); if (g_model.load(utf8_to_w(p), g_opts, err)) start_draft(); } }
    else if (!g_model.loaded() && g_model.load(utf8_to_w(p), g_opts, err)) start_draft();   // opens instantly; layers return to VRAM in the background
}

// After a media job the chat model comes back only once no other job follows (a reply may make several in a row,
// and reloading between them made each one fight the reload for the GPU), or right away when a chat request needs it.
bool media_busy();
static std::atomic<int> g_restore_gen{0};
void chat_model_restore_later() {
    const int gen = ++g_restore_gen;
    std::thread([gen] {
        for (int i = 0; i < 40; i++) {   // 2 s without a new media job
            Sleep(50);
            if (g_restore_gen != gen) return;
            if (media_busy()) i = 0;
        }
        chat_model_restore();
    }).detach();
}
static bool chat_model_paused() { std::lock_guard<std::mutex> rl(g_release_m); return !g_released_path.empty(); }
static std::string chat_model_name() {   // the loaded model, or the one waiting to come back after a media job
    if (g_model.loaded() && !g_model.hp.name.empty()) return g_model.hp.name;
    std::lock_guard<std::mutex> rl(g_release_m); return g_released_path.empty() ? std::string() : g_released_name;
}
// For agents and scripts (/v1/ithaca/...): where the chat model is, and how much VRAM is free.
static std::string ithaca_status_json(double ms = -1) {
    size_t f = 0, t = 0; Model::cuda().mem_info(f, t);
    const bool paused = chat_model_paused();
    std::string state = g_model.parked() ? "parked" : paused ? "unloaded" : !g_model.loaded() ? "none" : g_model.fully_on_gpu() ? "gpu" : g_model.migrating() ? "loading" : "partial";
    std::string s = "{\"chat_model\":" + (g_model.loaded() || paused ? json_esc(chat_model_name()) : std::string("null")) + ",\"state\":\"" + state + "\"";
    MEMORYSTATUSEX mst{sizeof(mst)}; GlobalMemoryStatusEx(&mst);
    s += ",\"ram_free_mb\":" + std::to_string(mst.ullAvailPhys >> 20);
    s += ",\"vram_free_mb\":" + std::to_string(f >> 20) + ",\"vram_total_mb\":" + std::to_string(t >> 20) + ",\"parked_mb\":" + std::to_string(g_model.parked_bytes() >> 20);
    extern bool media_busy();
    s += std::string(",\"media_busy\":") + (media_busy() ? "true" : "false");
    if (ms >= 0) s += ",\"ms\":" + std::to_string((long long)ms);
    return s + "}";
}

// ---------- HTTP ----------
// Watches a streaming client while a reply is generated. The long-prompt step sends nothing, so a failed send
// can't reveal a closed page; a closed connection sets g_stop, which also ends the prompt step (Model::cancel).
struct ClientWatch {
    std::atomic<bool> done{false}; std::thread t;
    explicit ClientWatch(SOCKET s) {
        t = std::thread([this, s] {
            while (!done) {
                fd_set f; FD_ZERO(&f); FD_SET(s, &f); timeval tv{0, 200000};
                int r = select(0, &f, nullptr, nullptr, &tv);
                if (r < 0) break;
                if (r > 0) { char c; int n = recv(s, &c, 1, MSG_PEEK); if (n <= 0) { g_stop = true; break; } Sleep(200); }
            }
        });
    }
    ~ClientWatch() { done = true; t.join(); }
};
static bool send_all(SOCKET s, const std::string& d) {
    size_t off = 0;
    while (off < d.size()) {
        int r = send(s, d.data() + off, (int)(d.size() - off), 0);
        if (r <= 0) return false;
        off += r;
    }
    return true;
}
// Extra headers for this request's response (Set-Cookie). The string lives in handle(); thread-local storage only
// holds a pointer to it (MinGW frees thread_local objects with destructors through the wrong heap at thread exit).
static thread_local std::string* t_hdrs = nullptr;
static void respond(SOCKET s, int code, const std::string& type, const std::string& body) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : code == 302 ? " Found" : " Error") + "\r\nContent-Type: " + type +
                    "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\n" +
                    "X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n" + (t_hdrs ? *t_hdrs : std::string()) + "Connection: close\r\n\r\n";
    if (t_hdrs) t_hdrs->clear();
    send_all(s, h + body);
}

// ---------- OpenAI-compatible API (/v1) ----------
// Lets other programs use Ithaca like llama.cpp's server or Ollama: chat (streaming, vision, stop strings,
// model switching), images (generate and edit), speech and video. `--server` runs it without the app page.
static bool g_server_mode = false;   // --server: API only, no app page, no browser
static std::string g_api_key;        // --api-key / ITHACA_API_KEY: required as "Authorization: Bearer <key>"

static std::string hdr_value(const std::string& hdr_lower, const std::string& name) {   // name lower-case, without ':'
    size_t p = hdr_lower.find("\r\n" + name + ":");
    if (p == std::string::npos) return "";
    p += name.size() + 3;
    size_t e = hdr_lower.find("\r\n", p);
    std::string v = hdr_lower.substr(p, e == std::string::npos ? std::string::npos : e - p);
    while (!v.empty() && v[0] == ' ') v.erase(0, 1);
    return v;
}
static std::string rand_id(const char* prefix) {
    static std::mt19937_64 r(std::random_device{}());
    char b[40]; snprintf(b, sizeof b, "%s%012llx", prefix, (unsigned long long)(r() & 0xFFFFFFFFFFFFull));
    return b;
}
static std::string b64encode(const std::string& in) {
    static const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o; o.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = (uint8_t)in[i] << 16 | (i + 1 < in.size() ? (uint8_t)in[i + 1] << 8 : 0) | (i + 2 < in.size() ? (uint8_t)in[i + 2] : 0);
        o += a[v >> 18 & 63]; o += a[v >> 12 & 63]; o += i + 1 < in.size() ? a[v >> 6 & 63] : '='; o += i + 2 < in.size() ? a[v & 63] : '=';
    }
    return o;
}
static void respond_json(SOCKET s, int code, const std::string& body) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Error") + "\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
    send_all(s, h + body);
}
static void v1_error(SOCKET s, int code, const std::string& msg, const char* type = "invalid_request_error") {
    respond_json(s, code, "{\"error\":{\"message\":" + json_esc(msg) + ",\"type\":\"" + type + "\"}}");
}
// multipart/form-data (the OpenAI SDKs send image edits this way): name -> raw bytes
static std::map<std::string, std::string> parse_multipart(const std::string& body, const std::string& boundary) {
    std::map<std::string, std::string> out;
    const std::string d = "--" + boundary;
    size_t p = body.find(d);
    while (p != std::string::npos) {
        p += d.size();
        if (body.compare(p, 2, "--") == 0) break;
        size_t he = body.find("\r\n\r\n", p);
        if (he == std::string::npos) break;
        std::string h = body.substr(p, he - p);
        size_t np = h.find("name=\"");
        size_t next = body.find("\r\n" + d, he + 4);
        if (next == std::string::npos) break;
        if (np != std::string::npos) out[h.substr(np + 6, h.find('"', np + 6) - np - 6)] = body.substr(he + 4, next - he - 4);
        p = next + 2;
    }
    return out;
}
// The loaded chat model's id, as clients see it.
static std::string model_id() {
    if (!g_model.loaded()) return "none";
    std::string p = g_model.path_utf8;
    std::string n = p.substr(p.find_last_of("\\/") + 1);
    if (n.size() > 5 && _stricmp(n.c_str() + n.size() - 5, ".gguf") == 0) n.resize(n.size() - 5);
    return n;
}
// A requested model: the loaded one, or a local GGUF whose file name matches (case-insensitive, ".gguf" optional).
static std::string find_model(const std::string& want) {
    std::string w = want; for (auto& c : w) c = (char)tolower(c);
    if (w.empty() || w == "default" || w == "ithaca") return "";
    std::string cur = model_id(); for (auto& c : cur) c = (char)tolower(c);
    if (w == cur) return "";
    for (auto& f : model_files()) {
        std::string n = w_to_utf8(f.first.substr(f.first.find_last_of(L'\\') + 1)), lo = n;
        for (auto& c : lo) c = (char)tolower(c);
        if (lo == w || lo == w + ".gguf") return w_to_utf8(f.first);
    }
    return "";
}
// OpenAI messages: content is a string or a list of parts ({type:"text"} / {type:"image_url", image_url:{url:"data:..."}}).
static std::vector<Msg> v1_msgs(const J& arr) {
    std::vector<Msg> out;
    for (auto& m : arr.a) {
        Msg x{m["role"].str("user"), "", {}};
        const J& c = m["content"];
        if (c.t == J::STR) x.content = c.s;
        else for (auto& part : c.a) {
            std::string t = part["type"].str();
            if (t == "text") x.content += part["text"].str();
            else if (t == "image_url") {
                const J& u = part["image_url"];
                std::string url = u.t == J::STR ? u.s : u["url"].str();
                if (url.rfind("data:", 0) == 0) x.images.push_back(b64decode(url));
            }
        }
        if (x.role == "developer") x.role = "system";
        out.push_back(std::move(x));
    }
    return out;
}
static void v1_chat(SOCKET s, const J& j, bool text_completion = false) {
    std::string want = find_model(j["model"].str());
    std::string err;
    if (!want.empty()) {   // switch models on request
        g_stop = true;
        if (!do_load(want, err)) { v1_error(s, 400, "could not load " + j["model"].str() + ": " + err); return; }
    }
    chat_model_restore();
    std::vector<Msg> msgs = v1_msgs(j["messages"]);
    if (msgs.empty()) { v1_error(s, 400, "messages is empty"); return; }
    GenOpts o;
    o.temp = (float)j["temperature"].num(o.temp);
    o.top_p = (float)j["top_p"].num(o.top_p);
    o.top_k = (int)j["top_k"].num(o.top_k);
    o.rep_pen = (float)j["repeat_penalty"].num(o.rep_pen);
    o.max_tokens = (int)j["max_completion_tokens"].num(j["max_tokens"].num(o.max_tokens));
    std::vector<std::string> stops;
    if (j["stop"].t == J::STR) stops.push_back(j["stop"].s);
    for (auto& x : j["stop"].a) if (x.t == J::STR && !x.s.empty()) stops.push_back(x.s);
    const bool stream = j["stream"].t == J::BOOL && j["stream"].b;
    const std::string id = rand_id(text_completion ? "cmpl-" : "chatcmpl-"), created = std::to_string((long long)time(nullptr));
    std::lock_guard<std::mutex> l(g_gen);
    if (!g_model.loaded()) { v1_error(s, 503, "no chat model is loaded (start Ithaca with --model file.gguf, or pass \"model\")", "server_error"); return; }
    const std::string mid = model_id();
    // one streamed piece: a chat delta, or plain text for /v1/completions
    auto piece = [&](const std::string* txt, const char* finish) {
        const std::string fr = finish ? "\"" + std::string(finish) + "\"" : "null";
        if (text_completion)
            return "data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + created + ",\"model\":" + json_esc(mid) +
                   ",\"choices\":[{\"index\":0,\"text\":" + json_esc(txt ? *txt : "") + ",\"finish_reason\":" + fr + "}]}\n\n";
        return "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + json_esc(mid) +
               ",\"choices\":[{\"index\":0,\"delta\":" + (txt ? "{\"content\":" + json_esc(*txt) + "}" : std::string("{}")) + ",\"finish_reason\":" + fr + "}]}\n\n";
    };
    if (stream) {
        send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
        if (!text_completion) send_all(s, "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + json_esc(mid) +
                                          ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
    }
    std::string text, sent;   // sent: what a stream has delivered (held back while it could be the start of a stop string)
    bool stopped_by_stop = false;
    g_stop = false; g_busy = true;
    ClientWatch watch(s);
    Task task("api");
    GenStats st = g_chat.generate(msgs, o, [&](const std::string& t) {
        if (g_stop) return false;
        text += t;
        for (auto& sp : stops) {
            size_t k = text.find(sp);
            if (k != std::string::npos) { text.resize(k); stopped_by_stop = true; break; }
        }
        if (stream) {
            size_t hold = 0;   // keep back a tail that may still become a stop string
            for (auto& sp : stops) for (size_t n = std::min(sp.size() - 1, text.size()); n > hold; n--) if (text.compare(text.size() - n, n, sp, 0, n) == 0) { hold = n; break; }
            if (stopped_by_stop) hold = 0;
            if (text.size() - hold > sent.size()) {
                std::string d = text.substr(sent.size(), text.size() - hold - sent.size());
                sent += d;
                if (!send_all(s, piece(&d, nullptr))) return false;
            }
        }
        return !stopped_by_stop;
    });
    g_busy = false;
    const char* finish = stopped_by_stop ? "stop" : st.gen_tokens >= o.max_tokens ? "length" : "stop";
    char usage[160];
    snprintf(usage, sizeof usage, "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}", st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens);
    if (stream) {
        if (text.size() > sent.size()) { std::string rest = text.substr(sent.size()); send_all(s, piece(&rest, nullptr)); }
        if (!st.error.empty()) send_all(s, "data: {\"error\":{\"message\":" + json_esc(st.error) + "}}\n\n");
        send_all(s, piece(nullptr, finish));
        send_all(s, "data: [DONE]\n\n");
        return;
    }
    if (!st.error.empty() && text.empty()) { v1_error(s, 500, st.error, "server_error"); return; }
    // reasoning models: the <think> part goes to reasoning_content (as DeepSeek's API does), the answer to content
    std::string reasoning, answer = text;
    size_t te = text.find("</think>");
    if (te != std::string::npos) {
        size_t ts = text.find("<think>");
        reasoning = text.substr(ts == std::string::npos ? 0 : ts + 7, te - (ts == std::string::npos ? 0 : ts + 7));
        answer = text.substr(te + 8);
        while (!answer.empty() && (answer[0] == '\n' || answer[0] == ' ')) answer.erase(0, 1);
    }
    if (text_completion) {
        respond_json(s, 200, "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + created + ",\"model\":" + json_esc(mid) +
                     ",\"choices\":[{\"index\":0,\"text\":" + json_esc(answer) + ",\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage + "}");
        return;
    }
    respond_json(s, 200, "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + created + ",\"model\":" + json_esc(mid) +
                 ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + json_esc(answer) +
                 (reasoning.empty() ? "" : ",\"reasoning_content\":" + json_esc(reasoning)) + "},\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage + "}");
}
// Media results come back as {"url":"/outputs/x"}; clients get an absolute URL or the bytes as base64.
static std::string media_result(const std::string& r, const std::string& host, bool b64, std::string& err) {
    J x; json_parse(r, x);
    if (!x["error"].str().empty()) { err = x["error"].str(); return ""; }
    std::string url = x["url"].str();
    if (b64) {
        extern bool media_read_output(const std::string&, std::string&, std::string&);
        std::string data, type;
        if (!media_read_output(url.substr(9), data, type)) { err = "result not found"; return ""; }
        return "{\"b64_json\":\"" + b64encode(data) + "\",\"seed\":" + std::to_string((long long)x["seed"].num(0)) + "}";
    }
    return "{\"url\":" + json_esc("http://" + (host.empty() ? std::string("127.0.0.1") : host) + url) + ",\"seed\":" + std::to_string((long long)x["seed"].num(0)) + "}";
}
// Builds the engines' request JSON from OpenAI-style fields (size "WxH", guidance_scale, negative_prompt ...).
static J media_req(const J& j, const std::string& kind) {
    std::string r = "{\"kind\":\"" + kind + "\",\"prompt\":" + json_esc(j["prompt"].str(j["input"].str())) + ",\"text\":" + json_esc(j["input"].str(j["prompt"].str()));
    std::string size = j["size"].str();
    int w = 0, h = 0;
    if (sscanf(size.c_str(), "%dx%d", &w, &h) == 2 && w > 0 && h > 0) r += ",\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) + ",\"fit\":" + (j["fit"].t == J::BOOL && !j["fit"].b ? "false" : "true");
    auto num = [&](const char* to, const char* a, const char* b = nullptr) { const J& v = j[a].t == J::NUM ? j[a] : b ? j[b] : j[a]; if (v.t == J::NUM) r += std::string(",\"") + to + "\":" + std::to_string(v.n); };
    num("steps", "steps", "num_inference_steps"); num("cfg", "cfg", "guidance_scale"); num("seed", "seed"); num("strength", "strength");
    num("seconds", "seconds", "duration"); num("speed", "speed");
    auto str = [&](const char* to, const char* a, const char* b = nullptr) { std::string v = j[a].str(b ? j[b].str() : ""); if (!v.empty()) r += std::string(",\"") + to + "\":" + json_esc(v); };
    str("negative", "negative_prompt", "negative"); str("sampler", "sampler"); str("scheduler", "scheduler"); str("voice", "voice");
    str("init_image", "image"); str("mask", "mask");
    J out; json_parse(r + "}", out);
    return out;
}
static void v1_media(SOCKET s, const std::string& path, const J& j0, const std::string& host, const std::map<std::string, std::string>& form) {
    J j = j0;
    if (!form.empty()) {   // multipart: rebuild a JSON request (images as base64)
        std::string r = "{";
        for (auto& kv : form) {
            if (r.size() > 1) r += ",";
            r += json_esc(kv.first) + ":" + (kv.first == "image" || kv.first == "mask" ? json_esc(b64encode(kv.second)) : (kv.first == "n" || kv.first == "strength" || kv.first == "seed" || kv.first == "steps" ? kv.second : json_esc(kv.second)));
        }
        json_parse(r + "}", j);
    }
    extern std::string media_generate_image(const J&); extern std::string media_generate_video(const J&); extern std::string media_generate_audio(const J&);
    const bool b64 = j["response_format"].str("url") == "b64_json";
    std::string err;
    if (path == "/v1/audio/speech") {
        std::string r = media_generate_audio(media_req(j, "audio"));
        J x; json_parse(r, x);
        if (!x["error"].str().empty()) { v1_error(s, 400, x["error"].str()); return; }
        extern bool media_read_output(const std::string&, std::string&, std::string&);
        std::string data, type;
        if (!media_read_output(x["url"].str().substr(9), data, type)) { v1_error(s, 500, "audio not found", "server_error"); return; }
        std::string h = "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: " + std::to_string(data.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        send_all(s, h + data);
        return;
    }
    const bool video = path == "/v1/videos/generations";
    if (!video && j["prompt"].str().empty()) { v1_error(s, 400, "prompt is required"); return; }
    if (path == "/v1/images/edits" && j["image"].str().empty()) { v1_error(s, 400, "image is required (base64, a data: URL, or a multipart file)"); return; }
    const int n = std::max(1, std::min(8, (int)j["n"].num(1)));
    std::string data;
    for (int i = 0; i < n; i++) {
        J req = media_req(j, video ? "video" : "image");
        for (auto& kv : req.o) if (kv.first == "seed") kv.second.n += i;   // n > 1: consecutive seeds
        std::string one = media_result(video ? media_generate_video(req) : media_generate_image(req), host, b64, err);
        if (one.empty()) { v1_error(s, 400, err); return; }
        data += (i ? "," : "") + one;
    }
    respond_json(s, 200, "{\"created\":" + std::to_string((long long)time(nullptr)) + ",\"data\":[" + data + "]}");
}
static std::string v1_models() {
    std::string s = "{\"object\":\"list\",\"data\":[";
    const std::string created = std::to_string((long long)time(nullptr));
    bool first = true;
    auto add = [&](const std::string& id, const std::string& kind, bool loaded) {
        s += (first ? "" : ",") + std::string("{\"id\":") + json_esc(id) + ",\"object\":\"model\",\"created\":" + created + ",\"owned_by\":\"local\",\"kind\":\"" + kind + "\",\"loaded\":" + (loaded ? "true" : "false") + "}";
        first = false;
    };
    if (g_model.loaded()) add(model_id(), "chat", true);
    const std::string cur = model_id();
    for (auto& f : model_files()) {
        std::string n = w_to_utf8(f.first.substr(f.first.find_last_of(L'\\') + 1));
        if (n.size() > 5) n.resize(n.size() - 5);
        if (n != cur) add(n, "chat", false);
    }
    return s + "]}";
}
// Returns false when the path is not part of the API.
static bool handle_v1(SOCKET s, const std::string& method, const std::string& path, const std::string& hdr_lower, const std::string& body) {
    const bool v1 = path.rfind("/v1/", 0) == 0 || path == "/v1" || path == "/health";
    if (!v1) return false;
    if (method == "OPTIONS") {
        send_all(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Max-Age: 86400\r\nConnection: close\r\n\r\n");
        return true;
    }
    if (path == "/health") { respond_json(s, 200, std::string("{\"status\":\"ok\",\"model\":") + json_esc(model_id()) + "}"); return true; }
    if (!g_api_key.empty()) {
        std::string a = hdr_value(hdr_lower, "authorization");   // lower-cased header; compare the key case-insensitively too
        std::string k = g_api_key; for (auto& c : k) c = (char)tolower(c);
        if (a != "bearer " + k) { v1_error(s, 401, "missing or wrong API key (send \"Authorization: Bearer <key>\")", "authentication_error"); return true; }
    }
    J j;
    std::map<std::string, std::string> form;
    std::string ctype = hdr_value(hdr_lower, "content-type");
    if (ctype.rfind("multipart/form-data", 0) == 0) {
        size_t b = ctype.find("boundary=");
        // the boundary is case-sensitive: read it from the raw body's first line instead of the lower-cased header
        if (b != std::string::npos && body.rfind("--", 0) == 0) form = parse_multipart(body, body.substr(2, body.find("\r\n") - 2));
    } else if (!body.empty()) json_parse(body, j);
    const std::string host = hdr_value(hdr_lower, "host");
    if (path == "/v1/models" && method == "GET") respond_json(s, 200, v1_models());
    else if (path == "/v1/chat/completions" && method == "POST") v1_chat(s, j);
    else if (path == "/v1/ithaca/status" && method == "GET") respond_json(s, 200, ithaca_status_json());
    else if (path == "/v1/ithaca/park" && method == "POST") {   // free the chat model's VRAM; it stays warm in RAM until woken or asked to chat
        double t0 = now_sec();
        g_restore_gen++;   // cancel a pending restore after a media job
        chat_model_release();
        respond_json(s, 200, ithaca_status_json((now_sec() - t0) * 1e3));
    }
    else if (path == "/v1/ithaca/wake" && method == "POST") {
        double t0 = now_sec();
        chat_model_restore();
        respond_json(s, 200, ithaca_status_json((now_sec() - t0) * 1e3));
    }
    else if (path == "/v1/completions" && method == "POST") {   // plain prompts are answered as a single user message
        std::string r = "{\"model\":" + json_esc(j["model"].str()) + ",\"messages\":[{\"role\":\"user\",\"content\":" + json_esc(j["prompt"].str()) + "}]";
        for (const char* k : {"temperature", "top_p", "top_k", "max_tokens", "stream", "stop"}) if (j[k].t != J::NUL) r += std::string(",\"") + k + "\":" + (j[k].t == J::STR ? json_esc(j[k].s) : j[k].t == J::BOOL ? (j[k].b ? "true" : "false") : j[k].t == J::NUM ? std::to_string(j[k].n) : "null");
        J cj; json_parse(r + "}", cj); v1_chat(s, cj, true);
    }
    else if ((path == "/v1/images/generations" || path == "/v1/images/edits" || path == "/v1/videos/generations" || path == "/v1/audio/speech") && method == "POST")
        v1_media(s, path, j, host, form);
    else v1_error(s, 404, "unknown endpoint " + path, "not_found_error");
    return true;
}

static void handle(SOCKET s) {
    std::string req;
    char buf[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        int r = recv(s, buf, sizeof buf, 0);
        if (r <= 0) { closesocket(s); return; }
        req.append(buf, r);
        hdr_end = req.find("\r\n\r\n");
        if (req.size() > (1 << 20)) { closesocket(s); return; }
    }
    size_t clen = 0;
    std::string lower = req.substr(0, hdr_end);
    for (auto& c : lower) c = (char)tolower(c);
    const std::string line0 = req.substr(0, req.find("\r\n")), method0 = line0.substr(0, line0.find(' '));
    const std::string path0 = line0.substr(method0.size() + 1, line0.find(' ', method0.size() + 1) - method0.size() - 1);
    {
        size_t p = lower.find("content-length:");
        if (p != std::string::npos) clen = strtoul(lower.c_str() + p + 15, nullptr, 10);
        // Reject cross-site requests: only our own page may drive the app. Web apps may call /v1 only with an API key.
        size_t o = lower.find("\r\norigin:");
        const bool keyed_v1 = !g_api_key.empty() && (path0.rfind("/v1", 0) == 0 || path0 == "/health");
        if (o != std::string::npos && !keyed_v1) {
            std::string origin = lower.substr(o + 9, lower.find("\r\n", o + 2) - o - 9);
            while (!origin.empty() && (origin[0] == ' ' || origin[0] == '\t')) origin.erase(0, 1);
            while (!origin.empty() && (origin.back() == ' ' || origin.back() == '\t')) origin.pop_back();
            // exact host match: "http://localhost.evil.com" must not pass
            std::string host = origin.rfind("http://", 0) == 0 ? origin.substr(7) : origin.rfind("https://", 0) == 0 ? origin.substr(8) : "";
            if (!host.empty() && host[0] != '[') host = host.substr(0, host.find(':'));
            else if (!host.empty()) host = host.substr(0, host.find(']') + 1);
            if (host != "127.0.0.1" && host != "localhost" && host != "[::1]") {
                respond(s, 403, "text/plain", "forbidden"); closesocket(s); return;
            }
        }
    }
    if (clen > (64u << 20)) { closesocket(s); return; }
    while (req.size() < hdr_end + 4 + clen) {
        int r = recv(s, buf, sizeof buf, 0);
        if (r <= 0) break;
        req.append(buf, r);
    }
    std::string body = req.substr(hdr_end + 4);
    std::string line = req.substr(0, req.find("\r\n"));
    std::string method = line.substr(0, line.find(' '));
    std::string path = line.substr(method.size() + 1, line.find(' ', method.size() + 1) - method.size() - 1);
    if (size_t q = path.find('?'); q != std::string::npos && path.rfind("/v1", 0) == 0) path.resize(q);

    // Which device is asking (privacy.h). API requests use the shared store and never see a device's data.
    const bool api_req = path.rfind("/v1", 0) == 0 || path == "/health";
    const int pstate = api_req ? 0 : privacy_begin(req.substr(0, hdr_end + 2));
    std::string hdrs; t_hdrs = &hdrs;
    struct PrivacyEnd { ~PrivacyEnd() { privacy_end(); t_hdrs = nullptr; } } privacy_end_;
    privacy_api_request(api_req);

    if (handle_v1(s, method, path, lower, body)) { shutdown(s, SD_SEND); closesocket(s); return; }
    if (g_server_mode) {   // API only: the app page and its internal endpoints (which include running code) are off
        int code; std::string type, out;
        if (path.rfind("/outputs/", 0) == 0 && handle_store(method, path, body, code, type, out)) respond(s, code, type, out);
        else if (path == "/") respond(s, 200, "text/plain; charset=utf-8", "Ithaca API server. OpenAI-compatible endpoints under /v1 (see GET /v1/models).\n");
        else respond(s, 404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
        shutdown(s, SD_SEND); closesocket(s); return;
    }
    const std::string page = path.substr(0, path.find('?'));   // the page itself, whatever its query string
    const bool device_path = path.rfind("/api/", 0) == 0 || path.rfind("/outputs/", 0) == 0 || path.rfind("/voices/", 0) == 0;
    if (page == "/" || page == "/index.html") {
        bool redirect = false;
        *t_hdrs += privacy_page(path.size() > page.size() ? path.substr(page.size() + 1) : "", pstate, redirect);
        if (redirect) {
            std::string q = path.size() > page.size() ? path.substr(page.size() + 1) : "", keep;
            for (size_t b = 0; b <= q.size();) {
                size_t e = q.find('&', b); if (e == std::string::npos) e = q.size();
                std::string kv = q.substr(b, e - b);
                if (!kv.empty() && kv.rfind("k=", 0) != 0 && kv.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789=_-") == std::string::npos) keep += (keep.empty() ? "?" : "&") + kv;
                b = e + 1;
            }
            *t_hdrs += "Location: /" + keep + "\r\n"; respond(s, 302, "text/plain", "moved");
        }
        else { *t_hdrs += "X-Frame-Options: SAMEORIGIN\r\n"; respond(s, 200, "text/html; charset=utf-8", kIndexHtml); }
    }
    else if (page.rfind("/api/device", 0) == 0) {
        int code = 200; std::string out, sc;
        handle_device(method, page, body, code, out, sc);
        *t_hdrs += sc;
        respond(s, code, "application/json", out);
    }
    // everything else of the app needs a device that is unlocked
    else if (device_path && path != "/api/status" && pstate != 1)
        respond(s, 423, "application/json", std::string("{\"error\":\"") + (pstate == 2 ? "This device is locked." : "No device key: allow cookies for this page.") +
                                                "\",\"locked\":" + (pstate == 2 ? "true" : "false") + "}");
    else if (path == "/api/models") { respond(s, 200, "application/json", models_json()); }
    else if (path == "/api/status") {
        std::string st = g_model.tier_json();
        st.pop_back();
        {
            std::lock_guard<std::mutex> l(g_stats_m);
            extern std::string media_progress_json();
            st += ",\"task\":" + json_esc(task_now()) + ",\"media\":" + media_progress_json() + ",\"busy\":" + std::string(g_busy ? "true" : "false") + ",\"paused\":" + std::string(chat_model_paused() ? "true" : "false") + ",\"stats\":" + g_last_stats +
                  ",\"model\":" + json_esc(g_model.path_utf8) + ",\"name\":" + json_esc(chat_model_name()) +
                  ",\"opts\":{\"threads\":" + std::to_string(g_opts.threads) + ",\"ctx\":" + std::to_string(g_opts.ctx) +
                  ",\"vram_mb\":" + std::to_string(g_opts.vram_mb) + ",\"ram_mb\":" + std::to_string(g_opts.ram_mb) +
                  "},\"hw_threads\":" + std::to_string(std::thread::hardware_concurrency()) + ",\"vision\":" + (g_has_vision ? "true" : "false") + ",\"draft\":" + [] { std::lock_guard<std::mutex> l(g_draft_m); return json_esc(g_draft_state); }() + "}";
        }
        respond(s, 200, "application/json", st);
    }
    else if (path == "/api/count" && method == "POST") {
        // Tokens the conversation would occupy, for the context meter.
        J j; json_parse(body, j);
        std::vector<Msg> msgs;
        for (auto& m : j["messages"].a) msgs.push_back({m["role"].str("user"), m["content"].str()});
        int n = 0, ctx = 0;
        if (g_model.loaded()) { n = (int)g_model.tok.encode(g_chat.render(msgs), true).size(); ctx = g_model.ctx; }
        respond(s, 200, "application/json", "{\"tokens\":" + std::to_string(n) + ",\"ctx\":" + std::to_string(ctx) + "}");
    }
    else if (path == "/api/spec" && method == "POST") {   // {on}: speculative decoding on/off (the UI saves the pref)
        J j; json_parse(body, j);
        { FILE* f = _wfopen((g_store_dir + L"\\server.json").c_str(), L"wb"); if (f) { fprintf(f, "{\"spec_decode\":%s}", j["on"].t == J::BOOL && j["on"].b ? "true" : "false"); fclose(f); } }
        if (j["on"].t == J::BOOL && j["on"].b) { if (g_model.loaded()) start_draft(true); }
        else { std::lock_guard<std::mutex> l(g_gen); g_chat.lookup = false; stop_draft("off"); }
        respond(s, 200, "application/json", "{}");
    }
    else if (path == "/api/doc/extract" && method == "POST") {   // {name, data: base64} -> extracted text
        extern std::string doc_extract_json(const std::string&, const std::string&);
        J j; json_parse(body, j);
        respond(s, 200, "application/json", doc_extract_json(j["name"].str("file"), b64decode(j["data"].str())));
    }
    else if (path == "/api/quit" && method == "POST") {
        respond(s, 200, "application/json", "{}");
        closesocket(s);
        printf("  Quit requested from the app.\n");
        quit_now();
    }
    else if (path == "/api/stop" && method == "POST") { g_stop = true; respond(s, 200, "application/json", "{}"); }
    else if (path == "/api/adddir" && method == "POST") {
        J j; json_parse(body, j);
        std::string d = j["dir"].str();
        while (!d.empty() && (d.back() == '\\' || d.back() == '/' || d.back() == '"')) d.pop_back();
        if (!d.empty() && d[0] == '"') d.erase(0, 1);
        if (!d.empty()) { g_extra_dirs.push_back(utf8_to_w(d)); save_cfg(); }
        respond(s, 200, "application/json", models_json());
    }
    else if (path == "/api/load" && method == "POST") {
        J j; json_parse(body, j);
        g_opts.threads = (int)j["threads"].num(g_opts.threads);
        g_opts.ctx = (int)j["ctx"].num(g_opts.ctx);
        g_opts.vram_mb = (int64_t)j["vram_mb"].num((double)g_opts.vram_mb);
        g_opts.ram_mb = (int64_t)j["ram_mb"].num((double)g_opts.ram_mb);
        std::string p = j["path"].str(g_model.path_utf8);
        g_stop = true;
        Task task("load:" + p.substr(p.find_last_of("\\/") + 1));
        std::string err;
        if (p.empty()) respond(s, 400, "application/json", "{\"error\":\"no model selected\"}");
        else if (do_load(p, err)) respond(s, 200, "application/json", g_model.tier_json());
        else respond(s, 400, "application/json", "{\"error\":" + json_esc(err) + "}");
    }
    else if (path == "/api/chat" && method == "POST") {
        chat_model_restore();   // paused for a media job: bring it back now (no-op otherwise)
        J j; json_parse(body, j);
        std::vector<Msg> msgs = parse_msgs(j["messages"]);
        GenOpts o;
        o.temp = (float)j["temperature"].num(o.temp);
        o.top_p = (float)j["top_p"].num(o.top_p);
        o.top_k = (int)j["top_k"].num(o.top_k);
        o.rep_pen = (float)j["repeat_penalty"].num(o.rep_pen);
        o.max_tokens = (int)j["max_tokens"].num(o.max_tokens);
        o.json_after = j["json_after"].str();
        send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
        std::lock_guard<std::mutex> l(g_gen);
        if (!g_model.loaded()) { send_all(s, "data: {\"error\":\"no model loaded\"}\n\n"); closesocket(s); return; }
        // stop strings (the coding agent pauses at "</tool_call>"): text that could still become one is held back
        std::vector<std::string> stops; size_t hold = 0;
        for (auto& x : j["stop"].a) if (x.t == J::STR && !x.s.empty()) { stops.push_back(x.s); hold = std::max(hold, x.s.size() - 1); }
        std::string pend; bool hit = false;
        g_stop = false; g_busy = true;
        ClientWatch watch(s);
        std::string purpose = j["purpose"].str("chat");
        if (purpose != "coding" && purpose != "orchestration") purpose = "chat";
        Task task(purpose);
        GenStats st = g_chat.generate(msgs, o, [&](const std::string& t) {
            if (g_stop) return false;
            if (stops.empty()) return send_all(s, "data: {\"t\":" + json_esc(t) + "}\n\n");
            pend += t;
            size_t cut = std::string::npos;
            for (auto& x : stops) { size_t p = pend.find(x); if (p < cut) cut = p; }
            if (cut != std::string::npos) { hit = true; if (cut) send_all(s, "data: {\"t\":" + json_esc(pend.substr(0, cut)) + "}\n\n"); pend.clear(); return false; }
            if (pend.size() <= hold) return true;
            size_t n = pend.size() - hold;
            while (n > 0 && ((unsigned char)pend[n] & 0xC0) == 0x80) n--;   // never split a UTF-8 character
            if (!n) return true;
            std::string out = pend.substr(0, n); pend.erase(0, n);
            return send_all(s, "data: {\"t\":" + json_esc(out) + "}\n\n");
        });
        if (!hit && !pend.empty()) send_all(s, "data: {\"t\":" + json_esc(pend) + "}\n\n");
        g_busy = false;
        char sb[512];
        snprintf(sb, sizeof sb, "{\"prompt\":%d,\"reused\":%d,\"gen\":%d,\"prefill_tps\":%.1f,\"tps\":%.2f}",
                 st.prompt_tokens, st.reused, st.gen_tokens, st.prefill_tps, st.gen_tps);
        { std::lock_guard<std::mutex> l2(g_stats_m); g_last_stats = sb; }
        if (!st.error.empty()) send_all(s, "data: {\"error\":" + json_esc(st.error) + "}\n\n");
        send_all(s, std::string("data: {\"done\":true,\"stats\":") + sb + "}\n\n");
    }
    else {
        int code; std::string type, out;
        // the coding agent's file tools: only for this PC (never through --host or a tunnel)
        sockaddr_storage pa{}; int pl = sizeof pa;
        const bool local = getpeername(s, (sockaddr*)&pa, &pl) == 0 && ((pa.ss_family == AF_INET && ((sockaddr_in*)&pa)->sin_addr.s_addr == htonl(INADDR_LOOPBACK)) ||
                           (pa.ss_family == AF_INET6 && IN6_IS_ADDR_LOOPBACK(&((sockaddr_in6*)&pa)->sin6_addr)));
        if ((path.rfind("/api/code/", 0) == 0 || path.rfind("/api/codechats/", 0) == 0) && !local) respond(s, 403, "application/json", "{\"error\":\"The coding agent only works on this PC.\"}");
        else if (handle_store(method, path, body, code, type, out) || handle_hub(method, path, body, code, type, out) || handle_agent(method, path, body, code, type, out)) respond(s, code, type, out);
        else respond(s, 404, "text/plain", "not found");
    }
    shutdown(s, SD_SEND);
    closesocket(s);
}

// ---------- lifetime ----------
// Everything Ithaca starts dies with it: child processes (code run from chat) sit in a kill-on-close job,
// and quitting ends the process, which releases all RAM, pinned memory and VRAM.
HANDLE g_job = nullptr;
static void make_job() {
    g_job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (g_job) SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &li, sizeof li);
}
[[noreturn]] static void quit_now() {
    g_stop = true;
    if (g_job) TerminateJobObject(g_job, 0);
    // never hang on the way out (a stuck driver call or a busy thread): hard exit after 3 s
    std::thread([] { Sleep(3000); TerminateProcess(GetCurrentProcess(), 0); }).detach();
    fflush(stdout);
    ExitProcess(0);
}
static BOOL WINAPI on_console(DWORD ev) {
    switch (ev) {
    case CTRL_C_EVENT: case CTRL_BREAK_EVENT: case CTRL_CLOSE_EVENT: case CTRL_LOGOFF_EVENT: case CTRL_SHUTDOWN_EVENT:
        quit_now();
    }
    return FALSE;
}

// One Ithaca at a time: a second launch just opens the running one instead of loading models twice.
static int run_edition(int port, bool explicit_port, const std::string& model) {
    extern int run_app_window(const std::string& url, const std::wstring& title, const std::wstring& profile_dir);
    std::wstring title = L"Ithaca";
    if (g_edition != "app" && !g_edition.empty()) { std::wstring e = utf8_to_w(g_edition); e[0] = towupper(e[0]); title += L" " + e; }
    const std::wstring profile = g_store_dir + L"\\webview";   // the window's own cookies and cache, apart from any browser
    auto url_for = [&](int p) { return "http://127.0.0.1:" + std::to_string(p) + "/?k=" + privacy_launch_token() + "&e=" + g_edition; };
    HANDLE m = CreateMutexW(nullptr, TRUE, L"Local\\IthacaServer");
    if (m && GetLastError() == ERROR_ALREADY_EXISTS) {   // Ithaca is already running: a window on it (one GPU, one server)
        int p = 0; FILE* f = _wfopen((g_store_dir + L"\\port.txt").c_str(), L"rb");
        if (f) { if (fscanf(f, "%d", &p) != 1) p = 0; fclose(f); }
        return run_app_window(url_for(p ? p : port), title, profile);
    }
    privacy_init(false);
    std::thread([port, explicit_port] { serve(port, false, explicit_port); }).detach();
    for (int i = 0; i < 200 && g_bound_port == 0; i++) Sleep(25);
    if (g_bound_port <= 0) { MessageBoxW(nullptr, L"Ithaca could not open a local port.", title.c_str(), MB_ICONERROR); return 1; }
    // the chat model loads behind the window (the page shows it loading); the media editions don't need it
    if (!model.empty() && (g_edition == "app" || g_edition == "chat"))
        std::thread([model] { std::string err; do_load(model, err); }).detach();   // do_load takes the generation lock itself
    int r = run_app_window(url_for(g_bound_port), title, profile);
    g_stop = true;   // window closed: Ithaca closes with it
    quit_now();
    return r;
}
static bool other_instance(int port, bool open_browser) {
    HANDLE m = CreateMutexW(nullptr, TRUE, L"Local\\IthacaServer");
    if (!(m && GetLastError() == ERROR_ALREADY_EXISTS)) return false;   // we keep the mutex until exit
    int p = 0; FILE* f = _wfopen((g_store_dir + L"\\port.txt").c_str(), L"rb");
    if (f) { if (fscanf(f, "%d", &p) != 1) p = 0; fclose(f); }
    std::string url = "http://127.0.0.1:" + std::to_string(p ? p : port) + "/";
    printf("\n  Ithaca is already running: %s\n", url.c_str());
    if (open_browser) ShellExecuteA(nullptr, "open", (url + "?k=" + privacy_launch_token()).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return true;
}

static std::string g_host = "127.0.0.1";   // --host: listen address (0.0.0.0 = every network interface)
static int serve(int port, bool open_browser, bool explicit_port) {
    WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd);
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (g_host != "127.0.0.1" && g_host != "localhost" && inet_pton(AF_INET, g_host.c_str(), &a.sin_addr) != 1) { printf("bad --host address: %s\n", g_host.c_str()); return 1; }
    int bound = 0;
    for (int p = port; p < port + 20; p++) {
        a.sin_port = htons((u_short)p);
        if (bind(ls, (sockaddr*)&a, sizeof a) == 0) { bound = p; break; }
    }
    if (!bound || listen(ls, 16) != 0) { printf("could not open a local port\n"); g_bound_port = -1; return 1; }
    g_bound_port = bound;
    std::string url = "http://127.0.0.1:" + std::to_string(bound) + "/";
    if (!explicit_port && !g_server_mode) { FILE* f = _wfopen((g_store_dir + L"\\port.txt").c_str(), L"wb"); if (f) { fprintf(f, "%d", bound); fclose(f); } }
    if (g_server_mode) {
        std::string base = "http://" + (g_host == "0.0.0.0" ? std::string("<this PC's address>") : g_host) + ":" + std::to_string(bound) + "/v1";
        printf("\n  Ithaca API server: %s\n"
               "    GET  /v1/models                 POST /v1/chat/completions (stream, vision, stop, \"model\" switches)\n"
               "    POST /v1/completions            POST /v1/images/generations  POST /v1/images/edits\n"
               "    POST /v1/audio/speech           POST /v1/videos/generations  GET  /health\n"
               "  Model: %s%s\n  Press Ctrl+C to stop.\n\n", base.c_str(), g_model.loaded() ? g_model.path_utf8.c_str() : "(none yet: pass --model, or send \"model\" in a request)",
               g_api_key.empty() ? "" : "\n  An API key is required (Authorization: Bearer <key>).");
        fflush(stdout);
        if (g_host != "127.0.0.1" && g_api_key.empty()) printf("  Note: other devices on your network can use this server. Add --api-key <key> to require a key.\n\n");
    } else
        printf("\n  Ithaca is running:  %s\n  (close this window, press Ctrl+C or use Quit in the app to stop it)\n\n", url.c_str());
    if (open_browser) ShellExecuteA(nullptr, "open", (url + "?k=" + privacy_launch_token()).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    g_model.cancel = &g_stop;   // Stop (or a closed page) also ends a long prompt step
    // read the model lists now, in the background, so the pages that show them open at once
    std::thread([] { models_json(); extern void store_warm(); store_warm(); }).detach();
    for (;;) {
        SOCKET c = accept(ls, nullptr, nullptr);
        // send replies at once: with Nagle's algorithm every small reply waited ~200 ms for the browser's ACK
        if (c != INVALID_SOCKET) { BOOL nd = TRUE; setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof nd); }
        if (c == INVALID_SOCKET) continue;
        std::thread(handle, c).detach();
    }
}

int main() {
    SetConsoleOutputCP(CP_UTF8);
    make_job();
    SetConsoleCtrlHandler(on_console, TRUE);
    int argc; wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    for (int i = 0; i < argc; i++) args.push_back(w_to_utf8(wargv[i]));
    wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH);
    g_exe_dir = exe; g_exe_dir = g_exe_dir.substr(0, g_exe_dir.find_last_of(L'\\'));
    g_cfg_path = g_exe_dir + L"\\ithaca.json";
    g_store_dir = g_exe_dir;
    std::string last = load_cfg();

    std::string model, prompt, image, draft;
    int n = 128, port = 7860; bool browser = true, wait = false, gpubench = false, explicit_port = false, bench = false; float temp = 0.f;
    for (size_t i = 1; i < args.size(); i++) {
        auto nx = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : ""; };
        const std::string& k = args[i];
        if (k == "--model" || k == "-m") model = nx();
        else if (k == "--prompt" || k == "-p") prompt = nx();
        else if (k == "--image") image = nx();
        else if (k == "--bench") { bench = true; if (prompt.empty()) prompt = "bench"; }
        else if (k == "--draft") draft = nx();
        else if (k == "--draft-k") g_chat.draft_k = atoi(nx().c_str());
        else if (k == "-n") n = atoi(nx().c_str());
        else if (k == "--threads" || k == "-t") g_opts.threads = atoi(nx().c_str());
        else if (k == "--ctx" || k == "-c") g_opts.ctx = atoi(nx().c_str());
        else if (k == "--vram") g_opts.vram_mb = atoll(nx().c_str());
        else if (k == "--ram") g_opts.ram_mb = atoll(nx().c_str());
        else if (k == "--temp") temp = (float)atof(nx().c_str());
        else if (k == "--port") { port = atoi(nx().c_str()); explicit_port = true; }
        else if (k == "--no-browser") browser = false;
        else if (k == "--window") g_edition = i + 1 < args.size() && args[i + 1][0] != '-' ? nx() : "app";
        else if (k == "--server") { g_server_mode = true; browser = false; }
        else if (k == "--host") g_host = nx();
        else if (k == "--api-key") g_api_key = nx();
        else if (k == "--wait") wait = true;
        else if (k == "--gpubench") { wait = true; gpubench = true; }
        else if (k == "--scantest") { extern int gpu_scan_selftest(); return gpu_scan_selftest(); }
        else if (k == "--cputest") { extern int cpu_quant_selftest(const std::wstring&); return cpu_quant_selftest(utf8_to_w(nx())); }
        else if (k == "--quanttest") { extern int quant_selftest(const std::wstring&); return quant_selftest(utf8_to_w(nx())); }
        else if (k == "--vktest") { extern int vk_selftest(); return vk_selftest(); }
        else if (k == "--fatest") { extern int fa_selftest(); return fa_selftest(); }
        else if (k == "--dqdump") {   // --dqdump <file.gguf> <out.bin> [rows]: first rows of one tensor per quant type, as f32 (for reference checks)
            std::wstring f = utf8_to_w(nx()); std::string out = nx(); int rows = atoi(nx().c_str()); if (rows <= 0) rows = 4;
            GGUF g; std::string err; if (!g.open(f, err)) { printf("%s\n", err.c_str()); return 1; }
            FILE* o = fopen(out.c_str(), "wb"); std::vector<int> seen;
            for (auto& t : g.tensors) {
                if (t.nd != 2 || std::find(seen.begin(), seen.end(), t.type) != seen.end()) continue;
                seen.push_back(t.type);
                int cols = (int)t.ne[0], n = (int)std::min<int64_t>(rows, t.ne[1]);
                std::vector<float> y((size_t)cols * n);
                for (int r = 0; r < n; r++) dequant_row(t.type, t.data + r * gtype_row_bytes(t.type, cols), y.data() + (size_t)r * cols, cols);
                printf("%s %s %d %d\n", t.name.c_str(), gtype_name(t.type), n, cols);
                fwrite(y.data(), 4, y.size(), o);
            }
            fclose(o); return 0;
        }
        else if (k == "--extract") {   // --extract <file>: print the text Ithaca would read from a document
            extern std::string doc_extract_json(const std::string&, const std::string&);
            std::string p = nx(), b; FILE* f = _wfopen(utf8_to_w(p).c_str(), L"rb"); char buf[65536]; size_t r;
            if (f) { while ((r = fread(buf, 1, sizeof buf, f)) > 0) b.append(buf, r); fclose(f); }
            double t0 = now_sec();
            J j; json_parse(doc_extract_json(p, b), j);
            if (!j["error"].str().empty()) { printf("error: %s\n", j["error"].str().c_str()); return 1; }
            printf("%s: %d pages, %d chars in %.0f ms\n%s\n", j["kind"].str().c_str(), (int)j["pages"].num(0), (int)j["chars"].num(0), (now_sec() - t0) * 1000, j["text"].str().c_str());
            return 0;
        }
        else if (k == "--sdgen") {   // --sdgen <checkpoint> <prompt> <out.png> [steps] [size]
            extern int sd_cli_generate(const std::wstring&, const std::string&, const std::wstring&, int, int);
            std::string ck = nx(), pr = nx(), out = nx(), st = nx(), sz = nx();
            return sd_cli_generate(utf8_to_w(ck), pr, utf8_to_w(out), st.empty() ? 25 : atoi(st.c_str()), sz.empty() ? 0 : atoi(sz.c_str()));
        }
        else if (k == "--wangen") {   // --wangen <dit> <prompt> <out.mp4> [w h frames steps]
            extern int wan_cli_generate(const std::wstring&, const std::string&, const std::wstring&, int, int, int, int);
            std::string ck = nx(), pr = nx(), out = nx(), w = nx(), h = nx(), f = nx(), st = nx();
            return wan_cli_generate(utf8_to_w(ck), pr, utf8_to_w(out), w.empty() ? 832 : atoi(w.c_str()), h.empty() ? 480 : atoi(h.c_str()),
                                    f.empty() ? 49 : atoi(f.c_str()), st.empty() ? 20 : atoi(st.c_str()));
        }
        else if (k == "--ttsgen") {   // --ttsgen <model> <voice.wav> <voice text> <text> <out.wav>
            extern int tts_cli(const std::wstring&, const std::wstring&, const std::string&, const std::string&, const std::wstring&);
            std::string ck = nx(), vw = nx(), vt = nx(), tx = nx(), out = nx();
            return tts_cli(utf8_to_w(ck), utf8_to_w(vw), vt, tx, utf8_to_w(out));
        }
        else if (k == "--ttstest") {
            extern int tts_selftest(const std::wstring&, const std::wstring&);
            std::string ck = nx(), rd = nx();
            return tts_selftest(utf8_to_w(ck), utf8_to_w(rd));
        }
        else if (k == "--wantest") {
            extern int wan_selftest(const std::wstring&, const std::wstring&);
            std::string ck = nx(), rd = nx();
            return wan_selftest(utf8_to_w(ck), utf8_to_w(rd));
        }
        else if (k == "--sdtest") {
            extern int sd_selftest(const std::wstring&, const std::wstring&);
            std::string ck = nx(), rd = nx();
            return sd_selftest(utf8_to_w(ck), utf8_to_w(rd));
        }
        else if (k == "--help" || k == "-h") {
            printf("Ithaca [--model file.gguf] [--prompt text -n N] [--threads N] [--ctx N] [--vram MB|0] [--ram MB] [--port P] [--no-browser]\n");
            printf("Ithaca --server [--model file.gguf] [--host 0.0.0.0] [--port 8080] [--api-key KEY]   (OpenAI-compatible API, no app page)\n");
            return 0;
        }
    }

    if (!prompt.empty()) {
        std::string err;
        double t0 = now_sec();
        if (!g_model.load(utf8_to_w(model.empty() ? last : model), g_opts, err)) { printf("load failed: %s\n", err.c_str()); return 1; }
        if (!draft.empty()) {
            while (g_model.migrating()) Sleep(20);
            std::string why = attach_draft(utf8_to_w(draft));
            printf("[draft: %s]\n", why.empty() ? "on" : why.c_str());
        }
        printf("[%s | %s | %d layers | %s | opened in %.0f ms]\n", g_model.hp.name.c_str(), g_model.hp.arch.c_str(),
               g_model.hp.n_layer, g_model.gpu_info.c_str(), (now_sec() - t0) * 1000);
        double load_s = 0;
        if (wait || bench) { while (g_model.migrating()) Sleep(50); load_s = now_sec() - t0; printf("[tiers settled after %.1f s]\n", load_s); }
        if (gpubench) { g_model.bench_gpu(); g_model.unload(); return 0; }
        if (bench) {   // --bench: same measurements as llama-bench (pp512 / tg128), averaged over 3 runs
            std::string filler;
            while ((int)g_model.tok.encode(filler, false).size() < 600) filler += "The quick brown fox jumps over the lazy dog while the river keeps flowing past the old mill. ";
            std::vector<int> t = g_model.tok.encode(filler, true);
            t.resize(512);
            g_model.rewind(0); g_model.eval(t.data(), 64);   // warm-up (JIT, graphs)
            double pp = 0, tg = 0;
            const int depth = getenv("ITHACA_BENCH_DEPTH") ? std::min(atoi(getenv("ITHACA_BENCH_DEPTH")), g_model.ctx - 160) : 0;   // tg after this many tokens
            for (int run = 0; run < 3; run++) {
                g_model.rewind(0);
                double t0 = now_sec();
                g_model.eval(t.data(), 512);
                double t1 = now_sec();
                for (int dd = 512; dd < depth; dd += 512) g_model.eval(t.data(), std::min(512, depth - dd));   // longer chats
                const double t1b = now_sec();
                int id = t[100];
                for (int i = 0; i < 128; i++) g_model.eval(&id, 1);
                double t2 = now_sec();
                pp += 512 / (t1 - t0); tg += 128 / (t2 - t1b);
            }
            if (getenv("ITHACA_GXPROF")) gx().print_profile();
            if (getenv("ITHACA_VERIFY_CHECK")) {   // a draft check must give the same logits as plain steps
                const int V = g_model.hp.n_vocab;
                for (int n : {2, 4, 8}) {
                    std::vector<float> one((size_t)n * V);
                    g_model.rewind(600);
                    for (int i = 0; i < n; i++) { const float* l = g_model.eval(&t[100 + i], 1); memcpy(&one[(size_t)i * V], l, V * 4); }
                    g_model.rewind(600);
                    const float* all = g_model.eval_all(t.data() + 100, n);
                    for (int i = 0; i < n; i++) {
                        double md = 0; int am1 = 0, am2 = 0;
                        for (int v = 0; v < V; v++) {
                            md = std::max(md, (double)std::fabs(one[(size_t)i * V + v] - all[(size_t)i * V + v]));
                            if (one[(size_t)i * V + v] > one[(size_t)i * V + am1]) am1 = v;
                            if (all[(size_t)i * V + v] > all[(size_t)i * V + am2]) am2 = v;
                        }
                        printf("VCHECK n=%d row %d max|diff| %.3g argmax %d %d\n", n, i, md, am1, am2);
                    }
                }
            }
            if (getenv("ITHACA_BENCH_VERIFY")) {   // what checking n drafted tokens costs, against one plain step
                for (int n : {1, 2, 3, 4, 6, 8}) {
                    if (getenv("ITHACA_BENCH_VERIFY_N") && n != atoi(getenv("ITHACA_BENCH_VERIFY_N"))) continue;
                    double tv = 0;
                    for (int r = 0; r < (getenv("ITHACA_BENCH_VERIFY_N") ? 200 : 24); r++) {
                        g_model.rewind(600);
                        const double a0 = now_sec();
                        if (n == 1) g_model.eval(&t[100], 1); else g_model.eval_all(t.data() + 100, n);
                        if (r >= 4) tv += now_sec() - a0;
                    }
                    printf("VERIFY n=%d %.2f ms\n", n, tv / 20 * 1e3);
                }
            }
            printf("BENCH model=%s load_s=%.2f pp512=%.1f tg128=%.2f vram_mb=%lld depth=%d\n", g_model.hp.name.c_str(), load_s, pp / 3, tg / 3, (long long)(g_model.gpu_bytes() >> 20), std::max(depth, 512));
            g_model.unload();
            return 0;
        }
        if (getenv("ITHACA_EVALBENCH")) {   // batch-of-n forward cost vs single-token decode
            std::vector<int> t = g_model.tok.encode("The quick brown fox jumps over the lazy dog and keeps running", true);
            g_model.eval(t.data(), (int)t.size());
            int base = g_model.n_past;
            for (int n : {1, 2, 4, 6, 8}) {
                double t0 = now_sec();
                for (int it = 0; it < 10; it++) { g_model.rewind(base); if (n == 1) g_model.eval(t.data(), 1); else g_model.eval_all(t.data(), n); }
                printf("  n=%d  %.1f ms per forward\n", n, (now_sec() - t0) / 10 * 1e3);
            }
            return 0;
        }
        if (getenv("ITHACA_RAW")) {   // greedy continuation of the prompt as plain text (no chat template), for checks against llama.cpp
            std::vector<int> t = g_model.tok.encode(prompt, true);
            if (const char* pc = getenv("ITHACA_PPL")) {   // like llama-perplexity -c N: chunks of N tokens, scored on their second half
                const int c = atoi(pc) > 0 ? atoi(pc) : 128, V = g_model.hp.n_vocab; double nll = 0; int cnt = 0;
                for (size_t c0 = 0; c0 + c <= t.size(); c0 += c) {
                    std::vector<int> ch(t.begin() + c0, t.begin() + c0 + c);
                    if (g_model.tok.add_bos && g_model.tok.bos >= 0) ch[0] = g_model.tok.bos;
                    g_model.rewind(0);
                    const float* lg = g_model.eval(ch.data(), c / 2 + 1);   // llama-perplexity scores tokens c/2 + 1 .. c - 1
                    for (int i = c / 2 + 1; i < c; i++) {
                        float mx = *std::max_element(lg, lg + V); double s = 0;
                        for (int v = 0; v < V; v++) s += std::exp((double)lg[v] - mx);
                        nll += std::log(s) + mx - lg[ch[i]]; cnt++;
                        if (i + 1 < c) lg = g_model.eval(&ch[i], 1);
                    }
                    printf("[%zu] %.4f\n", c0 / c + 1, std::exp(nll / cnt));
                }
                printf("PPL %.4f over %d tokens\n", std::exp(nll / cnt), cnt); g_model.unload(); return 0;
            }
            if (const char* ag = getenv("ITHACA_AGREE")) {   // teacher-forced: how often our argmax is the next token of the given text
                const int start = std::max(1, std::min((int)t.size() - 1, atoi(ag))); int same = 0, cnt = 0;
                const float* lg = g_model.eval(t.data(), start);
                for (int i = start; i < (int)t.size(); i++) {
                    int id = (int)(std::max_element(lg, lg + g_model.hp.n_vocab) - lg); same += id == t[i]; cnt++;
                    lg = g_model.eval(&t[i], 1);
                }
                printf("AGREE %d/%d\n", same, cnt); g_model.unload(); return 0;
            }
            if (getenv("ITHACA_NLL")) {   // mean negative log-likelihood of the prompt: first half as one batch, the rest token by token
                const int h = (int)t.size() / 2; double nll = 0; int cnt = 0;
                auto acc = [&](const float* lg, int next) {
                    const int V = g_model.hp.n_vocab; float mx = *std::max_element(lg, lg + V); double s = 0;
                    for (int v = 0; v < V; v++) s += std::exp((double)lg[v] - mx);
                    nll += std::log(s) + mx - lg[next]; cnt++;
                };
                const float* lg = g_model.eval(t.data(), h);
                for (int i = h; i < (int)t.size(); i++) { acc(lg, t[i]); lg = g_model.eval(&t[i], 1); }
                printf("NLL %.4f over %d tokens (%zu in the prompt)\n", nll / cnt, cnt, t.size()); g_model.unload(); return 0;
            }
            printf("[tokens:"); for (int id : t) printf(" %d", id); printf("]\n%s", prompt.c_str());
            const float* lg = g_model.eval(t.data(), (int)t.size());
            for (int i = 0; i < (n > 0 ? n : 32) && lg; i++) {
                int id = (int)(std::max_element(lg, lg + g_model.hp.n_vocab) - lg);
                if (g_model.tok.is_stop(id)) { printf(" [end of text]"); break; }
                std::string p = g_model.tok.piece(id); fwrite(p.data(), 1, p.size(), stdout); fflush(stdout);
                lg = g_model.eval(&id, 1);
            }
            printf("\n"); g_model.unload(); return 0;
        }
        GenOpts o; o.max_tokens = n; o.temp = temp;
        Msg um{"user", prompt, {}};
        if (!image.empty()) {
            FILE* f = _wfopen(utf8_to_w(image).c_str(), L"rb"); std::string b; char buf[65536]; size_t r;
            if (f) { while ((r = fread(buf, 1, sizeof buf, f)) > 0) b.append(buf, r); fclose(f); }
            um.images.push_back(b);
        }
        GenStats st = g_chat.generate({um}, o, [](const std::string& t) { fwrite(t.data(), 1, t.size(), stdout); fflush(stdout); return true; });
        if (g_chat.image_ms > 0) printf("\n[image encoded in %.0f ms]", g_chat.image_ms);
        if (!st.error.empty()) printf("\nerror: %s\n", st.error.c_str());
        if (st.drafted) printf("\n[draft: %d of %d guesses accepted (%.0f%%)]", st.accepted, st.drafted, 100.0 * st.accepted / st.drafted);
        printf("\n\n[prompt %d tok @ %.1f tok/s | gen %d tok @ %.2f tok/s]\n%s\n", st.prompt_tokens, st.prefill_tps, st.gen_tokens, st.gen_tps,
               g_model.tier_json().c_str());
        g_model.unload();
        return 0;
    }

    if (g_api_key.empty()) { char kb[256]; if (GetEnvironmentVariableA("ITHACA_API_KEY", kb, sizeof kb)) g_api_key = kb; }
    if (g_server_mode && !explicit_port) { port = 8080; explicit_port = true; }   // like llama.cpp's server; the app keeps 7860
    if (!g_edition.empty() && !g_server_mode) return run_edition(port, explicit_port, model.empty() ? last : model);
    if (!explicit_port && other_instance(port, browser)) return 0;
    privacy_init(g_server_mode);
    std::string m = model.empty() ? last : model;
    if (!m.empty()) {
        std::string err;
        if (do_load(m, err)) printf("  loaded %s\n", m.c_str());
        else printf("  could not load %s: %s\n", m.c_str(), err.c_str());
    }
    return serve(port, browser, explicit_port);
}
