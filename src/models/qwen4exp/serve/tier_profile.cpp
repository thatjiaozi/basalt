// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace basalt::models::qwen4exp::serve {

namespace {
bool parse_json_u64(const std::string& text, const char* key, uint64_t& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = text.find(pat);
    if (k == std::string::npos) return false;
    size_t p = text.find(':', k + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text.c_str() + p, &end, 10);
    if (end == text.c_str() + p) return false;
    out = (uint64_t) v;
    return true;
}

bool parse_json_u64_array(const std::string& text, const char* key, std::vector<uint64_t>& dst) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = text.find(pat);
    if (k == std::string::npos) return false;
    size_t p = text.find('[', k + pat.size());
    if (p == std::string::npos) return false;
    const char* cur = text.c_str() + p + 1;
    for (size_t i = 0; i < dst.size(); ++i) {
        while (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r' || *cur == '\t') ++cur;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(cur, &end, 10);
        if (end == cur) return false;
        dst[i] = (uint64_t) v;
        cur = end;
    }
    return true;
}

bool parse_json_f64_array(const std::string& text, const char* key, std::vector<double>& dst) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = text.find(pat);
    if (k == std::string::npos) return false;
    size_t p = text.find('[', k + pat.size());
    if (p == std::string::npos) return false;
    const char* cur = text.c_str() + p + 1;
    for (size_t i = 0; i < dst.size(); ++i) {
        while (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r' || *cur == '\t') ++cur;
        char* end = nullptr;
        const double v = std::strtod(cur, &end);
        if (end == cur) return false;
        dst[i] = v;
        cur = end;
    }
    return true;
}
}  // namespace

void Engine::load_route_stats() {
    if (o.expert_profile_save.empty() || drive.d.stats_decode.empty()) return;
    const std::string spath = o.expert_profile_save + ".stats.json";
    std::ifstream in(spath);
    if (!in) return;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    uint64_t nl = 0, ne = 0, dtok = 0, ptok = 0, reqs = 0;
    if (!parse_json_u64(text, "n_layers", nl) || !parse_json_u64(text, "n_expert", ne) ||
        (int64_t) nl != g.n_layers || (int64_t) ne != g.n_expert) {
        basalt::log::warn("basalt serve", "route stats %s skipped (geometry mismatch)", spath.c_str());
        return;
    }
    const size_t n = drive.d.stats_decode.size();
    std::vector<uint64_t> p(n), d(n), d1(n), d3(n);
    std::vector<double> inv(n);
    if (!parse_json_u64_array(text, "prefill", p) || !parse_json_u64_array(text, "decode", d) ||
        !parse_json_u64_array(text, "decode_top1", d1) || !parse_json_u64_array(text, "decode_top3", d3) ||
        !parse_json_f64_array(text, "decode_inv_rank", inv)) {
        basalt::log::warn("basalt serve", "route stats %s could not be parsed; starting fresh", spath.c_str());
        return;
    }
    (void) parse_json_u64(text, "decode_tokens", dtok);
    (void) parse_json_u64(text, "prefill_tokens", ptok);
    (void) parse_json_u64(text, "requests", reqs);
    stats_prefill.swap(p);
    drive.d.stats_decode.swap(d);
    drive.d.stats_decode_top1.swap(d1);
    drive.d.stats_decode_top3.swap(d3);
    drive.d.stats_decode_inv_rank.swap(inv);
    drive.d.stats_decode_tokens = dtok;
    stats_prefill_tokens = ptok;
    stats_requests = reqs;
    basalt::log::info("basalt serve", "route stats loaded from %s (req=%llu prefill_tok=%llu decode_tok=%llu)",
                      spath.c_str(), (unsigned long long) reqs, (unsigned long long) ptok, (unsigned long long) dtok);
}

void Engine::save_route_stats(const char* why) {
    if (o.expert_profile_save.empty() || drive.d.stats_decode.empty()) return;
    const std::string spath = o.expert_profile_save + ".stats.json";
    const std::string tmp = spath + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        basalt::log::warn("basalt serve", "route stats could not open %s", tmp.c_str());
        return;
    }
    auto write_u64 = [&](const char* name, const std::vector<uint64_t>& v, bool comma) {
        std::fprintf(f, "  \"%s\": [", name);
        for (size_t i = 0; i < v.size(); ++i)
            std::fprintf(f, i ? ",%llu" : "%llu", (unsigned long long) v[i]);
        std::fprintf(f, "]%s\n", comma ? "," : "");
    };
    auto write_f64 = [&](const char* name, const std::vector<double>& v, bool comma) {
        std::fprintf(f, "  \"%s\": [", name);
        for (size_t i = 0; i < v.size(); ++i)
            std::fprintf(f, i ? ",%.4f" : "%.4f", v[i]);
        std::fprintf(f, "]%s\n", comma ? "," : "");
    };
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"version\": 1,\n");
    std::fprintf(f, "  \"n_layers\": %lld,\n", (long long) g.n_layers);
    std::fprintf(f, "  \"n_expert\": %lld,\n", (long long) g.n_expert);
    std::fprintf(f, "  \"requests\": %llu,\n", (unsigned long long) stats_requests);
    std::fprintf(f, "  \"prefill_tokens\": %llu,\n", (unsigned long long) stats_prefill_tokens);
    std::fprintf(f, "  \"decode_tokens\": %llu,\n", (unsigned long long) drive.d.stats_decode_tokens);
    write_u64("prefill", stats_prefill, true);
    write_u64("decode", drive.d.stats_decode, true);
    write_u64("decode_top1", drive.d.stats_decode_top1, true);
    write_u64("decode_top3", drive.d.stats_decode_top3, true);
    write_f64("decode_inv_rank", drive.d.stats_decode_inv_rank, false);
    std::fprintf(f, "}\n");
    const bool ok = std::fclose(f) == 0 && std::rename(tmp.c_str(), spath.c_str()) == 0;
    if (ok)
        basalt::log::info("basalt serve", "route stats saved to %s (%s, req=%llu prefill_tok=%llu decode_tok=%llu)",
                          spath.c_str(), why, (unsigned long long) stats_requests,
                          (unsigned long long) stats_prefill_tokens, (unsigned long long) drive.d.stats_decode_tokens);
    else
        basalt::log::warn("basalt serve", "route stats write failed for %s", spath.c_str());
}

void Session::between_requests() {
    if (!profile_save_due(!e_.heat.empty(), e_.o.expert_profile_save_min, e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic");
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    if (heat.empty()) return;
    const std::vector<uint8_t> resident =
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    save_route_stats(why);
    profile_saved_at = Clock::now();
}

}  // namespace basalt::models::qwen4exp::serve
