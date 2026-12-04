#include "experts.hpp"
#include "stage2_dump.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {
void maybe_dump_moe_io(int64_t l, int64_t T, int64_t N, const uint16_t* mixed_bf_dev, const float* bo_dev,
                       const float* shared_dev, const float* sg_dev, cudaStream_t cs) {
    static const char* dump_dir = std::getenv("BASALT_MOE_DUMP_DIR");
    if (!dump_dir || !*dump_dir || T <= 0) return;
    static const int64_t only_layer = []() -> int64_t {
        const char* s = std::getenv("BASALT_MOE_DUMP_LAYER");
        return (s && *s) ? std::atoll(s) : -1;
    }();
    if (only_layer >= 0 && l != only_layer) return;
    static const int64_t max_tok = []() -> int64_t {
        const char* s = std::getenv("BASALT_MOE_DUMP_MAX_TOK");
        return (s && *s) ? std::atoll(s) : 524288;
    }();
    static const bool dump_y = []() -> bool {
        const char* s = std::getenv("BASALT_MOE_DUMP_Y");
        return s && std::strcmp(s, "1") == 0;
    }();
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);

    char x_path[1024];
    std::snprintf(x_path, sizeof(x_path), "%s/layer_%02lld_x_bf16.bin", dump_dir, (long long) l);
    FILE* fx = std::fopen(x_path, "ab+");
    if (!fx) return;
    std::fseek(fx, 0, SEEK_END);
    const int64_t cur_bytes = (int64_t) std::ftell(fx);
    const int64_t row_bytes = (int64_t) N * 2;
    const int64_t have_tok = cur_bytes / row_bytes;
    if (have_tok >= max_tok) {
        std::fclose(fx);
        return;
    }
    const int64_t take = std::min<int64_t>(T, max_tok - have_tok);
    cudaStreamSynchronize(cs);
    std::vector<uint16_t> h_x((size_t) take * N);
    cudaMemcpy(h_x.data(), mixed_bf_dev, (size_t) take * N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    std::fwrite(h_x.data(), sizeof(uint16_t), h_x.size(), fx);
    std::fclose(fx);

    if (dump_y) {
        std::vector<float> h_bo((size_t) take * N), h_sh((size_t) take * N), h_sg((size_t) take);
        cudaMemcpy(h_bo.data(), bo_dev, (size_t) take * N * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sh.data(), shared_dev, (size_t) take * N * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sg.data(), sg_dev, (size_t) take * sizeof(float), cudaMemcpyDeviceToHost);
        for (int64_t t = 0; t < take; ++t) {
            const float g = 1.0f / (1.0f + std::exp(-h_sg[(size_t) t]));
            for (int d = 0; d < N; ++d) {
                h_bo[(size_t) t * N + d] -= g * h_sh[(size_t) t * N + d];
            }
        }
        char y_path[1024];
        std::snprintf(y_path, sizeof(y_path), "%s/layer_%02lld_y_routed_f32.bin", dump_dir, (long long) l);
        if (FILE* fy = std::fopen(y_path, "ab")) {
            std::fwrite(h_bo.data(), sizeof(float), h_bo.size(), fy);
            std::fclose(fy);
        }
    }
}
}  // namespace

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: a CPU expert has no blob";
            return false;
        }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    maybe_dump_moe_io(l, T, N, m.mixed_bf, m.bo, m.shared, m.sg, m.cs);
    stage2_dump::maybe_dump_layer_moe(l, p0, T, N, K, HC, m.mixed_bf, m.ids, m.w, m.inj, m.cs);
    return true;
}

}  // namespace basalt::prefill
