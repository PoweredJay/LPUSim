// main_llama.cpp - toy Llama prefill: build, calibrate, compile, simulate, compare with the golden
// reference bit for bit, and print cycles per stage.
//   llama [--layers N] [--seed S] [--tokens S] [--latency csv] [--lat name=d_func] [--sxm-hops n] [--csv stages.csv] [--activity act.csv]
// --tokens runs a different prompt seed than the one used for calibration.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "ifetch.h"
#include "llama.h"

using namespace lpu;
using namespace lpu::sim;
using namespace lpu::llama;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int layers = 2, seed = 1, tok = -1;
    bool brk = false;   // --break: flip one bit of every word in one weight slice; must end in MISMATCH
    std::string csv = "../planning/instruction-timing-table.csv", out, act_csv;
    int hops = -1;
    std::vector<std::pair<std::string, int>> over;
    for (int i = 1; i < argc; ++i) {
        auto val = [&](const char* f) { return !std::strcmp(argv[i], f) && i + 1 < argc; };
        if (val("--layers")) layers = std::atoi(argv[++i]);
        else if (val("--seed")) seed = std::atoi(argv[++i]);
        else if (val("--tokens")) tok = std::atoi(argv[++i]);
        else if (val("--latency")) csv = argv[++i];
        else if (!std::strcmp(argv[i], "--break")) brk = true;
        else if (val("--activity")) act_csv = argv[++i];
        else if (val("--sxm-hops")) hops = std::atoi(argv[++i]);
        else if (val("--csv")) out = argv[++i];
        else if (val("--lat")) {
            const std::string v = argv[++i];
            const auto eq = v.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "--lat wants name=value\n"); return 2; }
            over.emplace_back(v.substr(0, eq), std::atoi(v.c_str() + eq + 1));
        } else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    try {
        Net net = build(layers, static_cast<unsigned>(seed));
        std::vector<int> tokens = random_tokens(static_cast<unsigned>(seed) + 50);
        Golden gold = golden(net, tokens, true);
        if (tok >= 0) {
            tokens = random_tokens(static_cast<unsigned>(tok));
            gold = golden(net, tokens, false);
        }
        std::printf("golden: logit cosine vs fp32 %.4f, top-1 agreement %.3f\n", gold.fp_cosine, gold.fp_top1);
        const Floorplan fp = hops >= 0 ? Floorplan(hops) : Floorplan();
        LatencyTable lat;
        lat.load_csv(csv, nullptr);
        for (auto& [n, d] : over) {
            Lat* L = lat.find(n);
            if (!L) { std::fprintf(stderr, "--lat: unknown latency %s\n", n.c_str()); return 2; }
            L->d_func = d;
        }
        sched::Scheduler sch(fp, lat);
        Simulator sim(fp, lat);
        LlamaCompiler cc(net, sim, sch, fp);
        cc.compile(tokens);
        comp::IfetchStats ist;
        const Program prog = comp::build_program(cc, sch, sim, fp, comp::IfetchOptions{}, &ist);
        if (brk)
            for (int a = 1; a < 200; ++a) sim.mem(28)[static_cast<std::size_t>(a)][7] ^= 4;
        sim.run(prog);
        const std::int64_t cycles = sim.last_cycle + 1 + lat.stagger;
        int checked = 0;
        const std::string bad = cc.compare(gold, sim, &checked);
        const std::size_t wrong = cc.wrong_logits(gold, sim);
        std::printf("%-12s %8s %8s %8s %8s\n", "stage", "first", "last", "span", "ABC");
        for (const auto& s : cc.stages)
            std::printf("%-12s %8lld %8lld %8lld %8llu\n", s.name.c_str(), static_cast<long long>(s.first),
                        static_cast<long long>(s.last), static_cast<long long>(s.last - s.first), static_cast<unsigned long long>(s.abc));
        std::printf("llama %d layers, %d tokens: %lld cycles, %llu ABC, %llu instructions, %llu violations, %llu underflows, %llu overflows\n",
                    layers, kT, static_cast<long long>(cycles), static_cast<unsigned long long>(sim.abc_issued),
                    static_cast<unsigned long long>(sim.issued), static_cast<unsigned long long>(sim.violations),
                    static_cast<unsigned long long>(sim.underflows), static_cast<unsigned long long>(sim.overflows));
        for (std::size_t i = 0; i < sim.violation_log.size() && i < 5; ++i) std::printf("  violation: %s\n", sim.violation_log[i].c_str());
        std::printf("MEM words: weights %llu, constants %llu, runtime %llu, text %llu (%d Ifetches, %d late)\n",
                    static_cast<unsigned long long>(cc.weight_words), static_cast<unsigned long long>(cc.aux_words),
                    static_cast<unsigned long long>(cc.runtime_words), static_cast<unsigned long long>(cc.text_words), ist.ifetches, ist.late);
        std::printf("intermediates: %d checked, wrong: %s\n", checked, bad.empty() ? "none" : bad.c_str());
        const bool ok = bad.empty() && wrong == 0 && sim.violations == 0 && sim.underflows == 0 && sim.overflows == 0;
        std::printf("logits: %zu of %d differ -> %s\n", wrong, kT * kVocab, ok ? "BIT-EXACT" : "MISMATCH");
        if (!out.empty()) {
            std::ofstream f(out);
            f << "stage,first,last,span,abc\n";
            for (const auto& s : cc.stages) f << '"' << s.name << "\"," << s.first << ',' << s.last << ',' << s.last - s.first << ',' << s.abc << '\n';
        }
        if (!act_csv.empty()) {   // program cycles: the Sync preamble is cut off, like the stage times
            std::ofstream f(act_csv);
            f << "cycle,mxm_abc,vxm\n";
            auto get = [](const std::vector<std::uint8_t>& v, std::int64_t c) {
                return c < static_cast<std::int64_t>(v.size()) ? int(v[static_cast<std::size_t>(c)]) : 0;
            };
            for (std::int64_t c = lat.sync_cycles; c <= sim.last_cycle; ++c)
                f << c - lat.sync_cycles << ',' << get(sim.act.abc, c) << ',' << get(sim.act.vxm, c) << '\n';
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
}
