// xdump: layer rows of a GGUF model through llama.cpp on the CPU, written as .bhid (docs/design/xfuse.md 4.3).
// The smoke data source (src=llamacpp). hidden-probe-dump no longer dumps anything on the current llama.cpp build
// (no LLAMA_DUMP_DIR patch in 956591f), so this tool takes the same l_out-L tensor through cb_eval directly.
//
//   xdump MODEL.gguf LAYER PROMPTS.txt OUT_DIR [THREADS]     one prompt per line -> OUT_DIR/p<k>.bhid + p<k>.ids
//
// Build: g++ -O2 -std=c++17 miniagi/xfuse/xdump.cpp -I $L/include -I $L/ggml/include -L $L/build/bin -lllama -lggml -lggml-base
//        -Wl,-rpath,$L/build/bin -o .work/xfuse/xdump        (L = ~/Projects/imports/llama.cpp)
// Run with HIP_VISIBLE_DEVICES=-1: it is a CPU job (n_gpu_layers 0).
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Cap {
    std::string want;
    std::vector<float> rows;
    int64_t n_embd = 0, n_rows = 0;
    bool got = false;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    Cap * c = (Cap *) ud;
    if (std::strcmp(t->name, c->want.c_str()) != 0) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[2] != 1 || t->ne[3] != 1) {
        std::fprintf(stderr, "FAIL tensor: %s is not a 2-D f32 tensor\n", t->name);
        std::exit(1);
    }
    c->n_embd = t->ne[0];
    c->n_rows = t->ne[1];
    c->rows.resize((size_t) (c->n_embd * c->n_rows));
    ggml_backend_tensor_get(t, c->rows.data(), 0, ggml_nbytes(t));
    c->got = true;
    return true;
}

static void put32(std::string & s, uint32_t v) { s.append((const char *) &v, 4); }

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: xdump MODEL.gguf LAYER PROMPTS.txt OUT_DIR [THREADS]\n");
        return 2;
    }
    const char * model_path = argv[1];
    int layer = std::atoi(argv[2]);
    std::string out_dir = argv[4];
    int threads = argc > 5 ? std::atoi(argv[5]) : 8;

    std::vector<std::string> prompts;
    {
        std::ifstream f(argv[3]);
        std::string line;
        while (std::getline(f, line)) if (!line.empty()) prompts.push_back(line);
    }
    if (prompts.empty()) { std::fprintf(stderr, "FAIL prompts: %s is empty\n", argv[3]); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { std::fprintf(stderr, "FAIL model: cannot load %s\n", model_path); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    Cap cap;
    cap.want = "l_out-" + std::to_string(layer);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 4096;
    cp.n_ubatch = 4096;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "FAIL ctx: cannot create a context\n"); return 1; }

    for (size_t k = 0; k < prompts.size(); k++) {
        const std::string & p = prompts[k];
        std::vector<llama_token> toks(p.size() + 8);
        int n = llama_tokenize(vocab, p.c_str(), (int32_t) p.size(), toks.data(), (int32_t) toks.size(), true, false);
        if (n <= 0) { std::fprintf(stderr, "FAIL tokenize: prompt %zu\n", k); return 1; }
        toks.resize(n);
        cap.got = false;
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_get_one(toks.data(), n);
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "FAIL decode: prompt %zu\n", k); return 1; }
        if (!cap.got) { std::fprintf(stderr, "FAIL capture: %s never observed (prompt %zu)\n", cap.want.c_str(), k); return 1; }
        if (cap.n_rows != n) {
            std::fprintf(stderr, "FAIL rows: %s has %lld rows but the prompt has %d tokens (prompt %zu)\n", cap.want.c_str(), (long long) cap.n_rows, n, k);
            return 1;
        }
        std::string h;
        h.append("BHID", 4);
        put32(h, 1); put32(h, (uint32_t) n); put32(h, (uint32_t) cap.n_embd); put32(h, (uint32_t) layer);
        put32(h, 0); put32(h, (uint32_t) n); put32(h, 0);
        for (int i = 0; i < n; i++) put32(h, (uint32_t) toks[i]);
        std::string base = out_dir + "/p" + std::to_string(k);
        std::ofstream fo(base + ".bhid", std::ios::binary);
        fo.write(h.data(), (std::streamsize) h.size());
        fo.write((const char *) cap.rows.data(), (std::streamsize) (cap.rows.size() * sizeof(float)));
        fo.close();
        std::ofstream fi(base + ".ids");
        for (int i = 0; i < n; i++) fi << (i ? " " : "") << toks[i];
        fi << "\n";
        std::printf("p%zu tokens %d n_embd %lld\n", k, n, (long long) cap.n_embd);
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
