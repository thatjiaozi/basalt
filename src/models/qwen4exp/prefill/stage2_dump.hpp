#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::prefill::stage2_dump {

inline float bf16_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct CtlSpec {
    bool active = false;
    int64_t req_id = -1;
    int64_t start_pos = 0;
    int64_t end_pos = 0;
    int64_t min_layer = 42;
    std::string out_dir;
};

inline CtlSpec read_ctl() {
    CtlSpec s;
    static const char* ctl_path = std::getenv("BASALT_STAGE2_CTL");
    if (!ctl_path || !*ctl_path) return s;
    FILE* f = std::fopen(ctl_path, "r");
    if (!f) return s;
    char dir_buf[1024] = {};
    long long rid = -1, sp = 0, ep = 0, ml = 42;
    if (std::fscanf(f, "%lld %lld %lld %lld %1023s", &rid, &sp, &ep, &ml, dir_buf) == 5 &&
        rid >= 0 && ep > sp && dir_buf[0]) {
        s.active = true;
        s.req_id = rid;
        s.start_pos = sp;
        s.end_pos = ep;
        s.min_layer = ml;
        s.out_dir = dir_buf;
    }
    std::fclose(f);
    return s;
}

inline void maybe_dump_layer_moe(int64_t l, int64_t p0, int64_t T, int64_t N, int64_t K, int64_t HC,
                                 const uint16_t* mixed_bf_dev, const int32_t* ids_dev, const float* w_dev,
                                 const float* inj_dev, cudaStream_t cs) {
    const CtlSpec ctl = read_ctl();
    if (!ctl.active || l < ctl.min_layer || T <= 0) return;
    const int64_t a = std::max(p0, ctl.start_pos);
    const int64_t b = std::min(p0 + T, ctl.end_pos);
    if (b <= a) return;
    const int64_t cnt = b - a;
    const int64_t t0 = a - p0;

    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    cudaStreamSynchronize(cs);

    std::vector<uint16_t> h_x((size_t)(cnt * N));
    std::vector<int32_t> h_ids((size_t)(cnt * K));
    std::vector<float> h_w((size_t)(cnt * K));
    std::vector<float> h_inj((size_t)(cnt * HC));
    cudaMemcpy(h_x.data(), mixed_bf_dev + (size_t)(t0 * N), h_x.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ids.data(), ids_dev + (size_t)(t0 * K), h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_w.data(), w_dev + (size_t)(t0 * K), h_w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj.data(), inj_dev + (size_t)(t0 * HC), h_inj.size() * sizeof(float), cudaMemcpyDeviceToHost);

    char path[1200];
    std::snprintf(path, sizeof(path), "%s/req_%lld_L%02lld.bin", ctl.out_dir.c_str(),
                  (long long)ctl.req_id, (long long)l);
    if (FILE* fo = std::fopen(path, "ab")) {
        for (int64_t i = 0; i < cnt; ++i) {
            std::fwrite(&h_x[(size_t)(i * N)], sizeof(uint16_t), (size_t)N, fo);
            std::fwrite(&h_ids[(size_t)(i * K)], sizeof(int32_t), (size_t)K, fo);
            std::fwrite(&h_w[(size_t)(i * K)], sizeof(float), (size_t)K, fo);
            std::fwrite(&h_inj[(size_t)(i * HC)], sizeof(float), (size_t)HC, fo);
        }
        std::fclose(fo);
    }
}

inline void maybe_dump_r48_and_toks(int64_t p0, int64_t c0, int64_t T, int64_t D,
                                    const int64_t* tokens_host, const uint16_t* Rb_dev, cudaStream_t cs) {
    const CtlSpec ctl = read_ctl();
    if (!ctl.active || T <= 0) return;
    const int64_t a = std::max(p0, ctl.start_pos);
    const int64_t b = std::min(p0 + T, ctl.end_pos);
    if (b <= a) return;
    const int64_t cnt = b - a;
    const int64_t t0 = a - p0;

    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    cudaStreamSynchronize(cs);

    std::vector<uint16_t> h_Rb((size_t)(cnt * D));
    cudaMemcpy(h_Rb.data(), Rb_dev + (size_t)(t0 * D), h_Rb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    std::vector<float> h_R(h_Rb.size());
    for (size_t i = 0; i < h_Rb.size(); ++i) h_R[i] = bf16_to_f32(h_Rb[i]);

    std::vector<int32_t> h_pos_tok((size_t)(cnt * 2));
    for (int64_t i = 0; i < cnt; ++i) {
        h_pos_tok[(size_t)(2 * i)] = (int32_t)(a + i);
        h_pos_tok[(size_t)(2 * i + 1)] = (int32_t)tokens_host[c0 + t0 + i];
    }

    char r_path[1200], t_path[1200];
    std::snprintf(r_path, sizeof(r_path), "%s/req_%lld_R48.bin", ctl.out_dir.c_str(), (long long)ctl.req_id);
    std::snprintf(t_path, sizeof(t_path), "%s/req_%lld_tok.bin", ctl.out_dir.c_str(), (long long)ctl.req_id);
    if (FILE* fr = std::fopen(r_path, "ab")) {
        std::fwrite(h_R.data(), sizeof(float), h_R.size(), fr);
        std::fclose(fr);
    }
    if (FILE* ft = std::fopen(t_path, "ab")) {
        std::fwrite(h_pos_tok.data(), sizeof(int32_t), h_pos_tok.size(), ft);
        std::fclose(ft);
    }
}

}  // namespace basalt::prefill::stage2_dump
