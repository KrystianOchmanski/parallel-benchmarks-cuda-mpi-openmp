#include <random>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <chrono>
#include <string>
#include <algorithm>
#include <limits>

static void print_usage(const char* exe) {
    std::cerr
        << "Usage:\n"
        << "  " << exe << " [n=100000000] [out=data/random_floats.bin] [mode=uniform] [mode_args...]\n\n"
        << "Modes:\n"
        << "  uniform                      U(0,1) (default)\n"
        << "  heavy   [hot_k=1024] [p=0.95] [seed]\n"
        << "      Bursty/heavy-ish: with prob p picks one of hot_k repeated values, else U(0,1).\n"
        << "  threshold [eps=1e-4] [seed]\n"
        << "      Near decision boundary for the pipeline: values around 0.25 +/- eps (after Map*2 -> 0.5 +/- 2*eps).\n"
        << "  stress [low=0.24] [seed]\n"
        << "      U(low,1) so after Map*2 nearly all pass filter >0.5 (~98.7%% for low=0.24).\n";
}

static uint64_t default_seed() {
    return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
}

static float clamp01(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

int main(int argc, char** argv) {
    // Default: 100 million floats
    uint64_t n = 100000000ULL;
    std::string out_path = "data/random_floats.bin";
    std::string mode = "uniform";

    // Mode parameters (optional)
    uint64_t seed = default_seed();
    // heavy
    uint64_t hot_k = 1024ULL;
    double hot_p = 0.95;
    // threshold
    float eps = 1e-4f;
    // stress
    float stress_low = 0.24f;

    if (argc > 1) {
        try { n = std::stoull(argv[1]); } catch(...) { std::cerr << "Invalid count\n"; return 1; }
    }
    if (argc > 2) out_path = argv[2];

    if (argc > 3) {
        mode = argv[3];
        if (mode == "uniform") {
            if (argc > 4) {
                try { seed = std::stoull(argv[4]); } catch(...) { std::cerr << "Invalid seed\n"; return 1; }
            }
        } else if (mode == "heavy") {
            if (argc > 4) {
                try { hot_k = std::stoull(argv[4]); } catch(...) { std::cerr << "Invalid hot_k\n"; return 1; }
                if (hot_k == 0) { std::cerr << "hot_k must be > 0\n"; return 1; }
            }
            if (argc > 5) {
                try { hot_p = std::stod(argv[5]); } catch(...) { std::cerr << "Invalid p\n"; return 1; }
                if (!(hot_p >= 0.0 && hot_p <= 1.0)) { std::cerr << "p must be in [0,1]\n"; return 1; }
            }
            if (argc > 6) {
                try { seed = std::stoull(argv[6]); } catch(...) { std::cerr << "Invalid seed\n"; return 1; }
            }
        } else if (mode == "threshold") {
            if (argc > 4) {
                try { eps = std::stof(argv[4]); } catch(...) { std::cerr << "Invalid eps\n"; return 1; }
                if (!(eps > 0.0f && eps < 0.25f)) { std::cerr << "eps must be in (0,0.25)\n"; return 1; }
            }
            if (argc > 5) {
                try { seed = std::stoull(argv[5]); } catch(...) { std::cerr << "Invalid seed\n"; return 1; }
            }
        } else if (mode == "stress") {
            if (argc > 4) {
                try { stress_low = std::stof(argv[4]); } catch(...) { std::cerr << "Invalid low\n"; return 1; }
                if (!(stress_low >= 0.0f && stress_low < 1.0f)) { std::cerr << "low must be in [0,1)\n"; return 1; }
            }
            if (argc > 5) {
                try { seed = std::stoull(argv[5]); } catch(...) { std::cerr << "Invalid seed\n"; return 1; }
            }
        } else if (mode == "--help" || mode == "-h" || mode == "help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown mode: " << mode << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::cerr << "Failed to open output file: " << out_path << '\n';
        std::cerr << "Hint: create the output directory first (e.g., mkdir -p data).\n";
        return 1;
    }

    const uint64_t chunk = 1u << 20; // write in chunks (about 1M floats ~ 4MB)
    std::vector<float> buffer;
    buffer.reserve(static_cast<size_t>(std::min<uint64_t>(chunk, n)));

    uint64_t remaining = n;
    
    // Precompute "hot" values for heavy mode
    std::vector<float> hot_values;
    if (mode == "heavy") {
        hot_values.resize(static_cast<size_t>(hot_k));
        for (uint64_t i = 0; i < hot_k; ++i) {
            hot_values[static_cast<size_t>(i)] = dist01(rng);
        }
    }

    std::bernoulli_distribution pick_hot(hot_p);
    std::uniform_int_distribution<uint64_t> hot_idx(0ULL, hot_k > 0 ? (hot_k - 1ULL) : 0ULL);

    // For threshold mode, alternate signs to make the pattern maximally branch-unfriendly
    bool sign = false;

    while (remaining) {
        uint64_t cur = std::min<uint64_t>(remaining, chunk);
        buffer.clear();

        if (mode == "uniform") {
            for (uint64_t i = 0; i < cur; ++i) buffer.push_back(dist01(rng));
        } else if (mode == "heavy") {
            for (uint64_t i = 0; i < cur; ++i) {
                float v = 0.0f;
                if (pick_hot(rng)) {
                    v = hot_values[static_cast<size_t>(hot_idx(rng))];
                } else {
                    v = dist01(rng);
                }
                buffer.push_back(v);
            }
        } else if (mode == "threshold") {
            // Keep values near x=0.25 so after Map (x <- 2x) they sit near 0.5
            for (uint64_t i = 0; i < cur; ++i) {
                sign = !sign;
                float base = 0.25f;
                float v = base + (sign ? eps : -eps);
                // tiny noise to avoid perfect repeats
                v += (dist01(rng) - 0.5f) * (eps * 0.1f);
                buffer.push_back(clamp01(v));
            }
        } else if (mode == "stress") {
            std::uniform_real_distribution<float> dist_stress(stress_low, 1.0f);
            for (uint64_t i = 0; i < cur; ++i) buffer.push_back(dist_stress(rng));
        } else {
            std::cerr << "Internal error: unsupported mode\n";
            return 1;
        }

        ofs.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(cur * sizeof(float)));
        if (!ofs) { std::cerr << "Write error\n"; return 1; }
        remaining -= cur;
    }

    ofs.close();
    std::cout << "Wrote " << n << " floats to " << out_path << " (mode=" << mode;
    if (mode == "uniform") {
        std::cout << ", seed=" << seed;
    } else if (mode == "heavy") {
        std::cout << ", hot_k=" << hot_k << ", p=" << hot_p << ", seed=" << seed;
    } else if (mode == "threshold") {
        std::cout << ", eps=" << eps << ", seed=" << seed;
    } else if (mode == "stress") {
        std::cout << ", low=" << stress_low << ", seed=" << seed;
    }
    std::cout << ")\n";
    return 0;
}
