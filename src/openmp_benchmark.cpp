#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <omp.h>
#include <iterator>
#include <functional>
#include <cstddef>
#include <iomanip>
#include <ctime>
#include <cstdlib>
#include <cmath>

static std::string basename_of(const std::string& p) {
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

using steady_clock_t = std::chrono::steady_clock;

enum class MapVariant {
    Baseline,
    Medium,
    High
};

static MapVariant parse_map_variant_from_env() {
    const char* env = std::getenv("MAP_VARIANT");
    if (!env) return MapVariant::Baseline;
    const std::string v(env);
    if (v == "baseline") return MapVariant::Baseline;
    if (v == "medium") return MapVariant::Medium;
    if (v == "high") return MapVariant::High;
    std::cerr << "Warning: unknown MAP_VARIANT='" << v << "', falling back to baseline\n";
    return MapVariant::Baseline;
}

static const char* map_variant_to_cstr(MapVariant mv) {
    switch (mv) {
        case MapVariant::Baseline: return "baseline";
        case MapVariant::Medium: return "medium";
        case MapVariant::High: return "high";
    }
    return "baseline";
}

static int map_variant_iters(MapVariant mv) {
    switch (mv) {
        case MapVariant::Baseline: return 0;
        case MapVariant::Medium: return 8;
        case MapVariant::High: return 32;
    }
    return 0;
}

static inline float map_transform(float x, int iters) {
    float y = x * 2.0f;
    for (int i = 0; i < iters; ++i) {
        y = y * 1.0000001f + 0.0001f;
        y = y - 0.00005f;
        y = y + x * 0.00001f;
    }
    return y;
}

int main(int argc, char** argv) {
    std::string in_path = "data/random_floats.bin";
    uint64_t max_elements = 0; // 0 means read all
    if (argc > 1) in_path = argv[1];
    if (argc > 2) {
        try { max_elements = std::stoull(argv[2]); } catch(...) { std::cerr << "Invalid max_elements\n"; return 1; }
    }

    const MapVariant map_variant = parse_map_variant_from_env();
    const int map_iters = map_variant_iters(map_variant);
    const char* map_variant_name = map_variant_to_cstr(map_variant);

    auto t0 = steady_clock_t::now();
    std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::cerr << "Failed to open input file: " << in_path << '\n'; return 1; }
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    uint64_t total_elements = static_cast<uint64_t>(size / sizeof(float));
    if (max_elements > 0 && max_elements < total_elements) total_elements = max_elements;

    std::vector<float> data;
    try {
        data.resize(static_cast<size_t>(total_elements));
    } catch (const std::bad_alloc&) {
        std::cerr << "Not enough memory to allocate vector for " << total_elements << " elements\n";
        return 1;
    }

    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(total_elements * sizeof(float)));
    if (!ifs) { std::cerr << "Read error (file may be smaller than expected)\n"; }
    ifs.close();
    auto t_load = steady_clock_t::now();

    std::cout << "Loaded " << data.size() << " floats from " << in_path << "\n";
    std::cout << "Map variant: " << map_variant_name << "\n";

    const size_t n = data.size();

    std::vector<float> data_map(n);
    auto map_start = steady_clock_t::now();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) data_map[i] = map_transform(data[i], map_iters);
    auto map_end = steady_clock_t::now();

    int used_threads = 0;
#pragma omp parallel
    {
#pragma omp single
        used_threads = omp_get_num_threads();
    }

    auto filter_start = steady_clock_t::now();
    std::vector<size_t> counts(static_cast<size_t>(used_threads), 0);

    auto filter_count_start = steady_clock_t::now();
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        size_t cnt = 0;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            if (data_map[i] > 0.5f) ++cnt;
        }
        counts[static_cast<size_t>(tid)] = cnt;
    }
    auto filter_count_end = steady_clock_t::now();

    auto filter_prefix_start = steady_clock_t::now();
    std::vector<size_t> offsets(static_cast<size_t>(used_threads) + 1, 0);
    for (int t = 0; t < used_threads; ++t) {
        offsets[static_cast<size_t>(t) + 1] = offsets[static_cast<size_t>(t)] + counts[static_cast<size_t>(t)];
    }
    size_t kept = offsets[static_cast<size_t>(used_threads)];
    std::vector<float> data_filter(kept);
    auto filter_prefix_end = steady_clock_t::now();

    auto filter_compact_start = steady_clock_t::now();
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        size_t pos = offsets[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float v = data_map[i];
            if (v > 0.5f) data_filter[pos++] = v;
        }
    }
    auto filter_compact_end = steady_clock_t::now();
    auto filter_end = filter_compact_end;

    auto reduce_start = steady_clock_t::now();
    double sum = 0.0;
#pragma omp parallel for reduction(+:sum) schedule(static)
    for (size_t i = 0; i < kept; ++i) sum += data_filter[i];
    auto reduce_end = steady_clock_t::now();
    bool sum_finite = std::isfinite(sum);

    auto sort_start = steady_clock_t::now();
    const size_t SORT_THRESHOLD = 1 << 14;

    std::function<void(std::vector<float>::iterator, std::vector<float>::iterator)> parallel_sort;
    parallel_sort = [&](std::vector<float>::iterator first, std::vector<float>::iterator last) {
        size_t len = static_cast<size_t>(std::distance(first, last));
        if (len <= SORT_THRESHOLD) {
            std::sort(first, last);
            return;
        }
        auto mid = first + len / 2;
#pragma omp task shared(first, last, mid) if(len > SORT_THRESHOLD)
        parallel_sort(first, mid);
#pragma omp task shared(first, last, mid) if(len > SORT_THRESHOLD)
        parallel_sort(mid, last);
#pragma omp taskwait
        std::inplace_merge(first, mid, last);
    };

#pragma omp parallel
    {
#pragma omp single nowait
        parallel_sort(data_filter.begin(), data_filter.end());
    }
    auto sort_end = steady_clock_t::now();

    bool sort_valid = std::is_sorted(data_filter.begin(), data_filter.end());

    auto t_end = steady_clock_t::now();

    auto ms = [](auto dt){ return std::chrono::duration_cast<std::chrono::milliseconds>(dt).count(); };

    std::cout << "Timings (ms):\n";
    std::cout << "  load:   " << ms(t_load - t0) << "\n";
    std::cout << "  map:    " << ms(map_end - map_start) << "\n";
    std::cout << "  filter: " << ms(filter_end - filter_start) << " (kept " << data_filter.size() << ")\n";
    std::cout << "    filter_count_ms: " << ms(filter_count_end - filter_count_start) << "\n";
    std::cout << "    filter_prefix_ms: " << ms(filter_prefix_end - filter_prefix_start) << "\n";
    std::cout << "    filter_compaction_ms: " << ms(filter_compact_end - filter_compact_start) << "\n";
    std::cout << "  reduce: " << ms(reduce_end - reduce_start) << " (sum=" << sum << ")\n";
    std::cout << "  sort:   " << ms(sort_end - sort_start) << "\n";
    std::cout << "  total:  " << ms(t_end - t_load) << "\n";
    if (!sum_finite) std::cout << "  warning: reduce sum is not finite\n";

    try {
        const char* csv_env = std::getenv("RESULTS_CSV");
        const std::string csv = csv_env ? csv_env : "results_pipeline.csv";
        const std::string dataset = basename_of(in_path);
        bool need_header = false;
        std::ifstream ifs_check(csv);
        if (!ifs_check.good()) need_header = true;
        ifs_check.close();

        std::ofstream ofs(csv, std::ios::app);
        if (ofs) {
            if (need_header) {
                ofs << "timestamp,label,input_file,n_elements,n_threads,load_ms,map_ms,filter_ms,filter_kept,reduce_ms,sum,sort_ms,total_ms,sort_valid,sort_elements,dataset,map_variant\n";
            }
            auto now = std::chrono::system_clock::now();
            std::time_t tt = std::chrono::system_clock::to_time_t(now);
            ofs << std::put_time(std::localtime(&tt), "%Y-%m-%d %H:%M:%S") << ",";
            ofs << "openmp" << ",";
            ofs << in_path << ",";
            ofs << data.size() << ",";
            ofs << used_threads << ",";
            ofs << ms(t_load - t0) << ",";
            ofs << ms(map_end - map_start) << ",";
            ofs << ms(filter_end - filter_start) << "," << data_filter.size() << ",";
            ofs << ms(reduce_end - reduce_start) << ",";
            ofs.setf(std::ios::fixed); ofs << std::setprecision(6) << sum; ofs.unsetf(std::ios::fixed);
            ofs << "," << ms(sort_end - sort_start) << "," << ms(t_end - t_load) << "," << (sort_valid ? 1 : 0) << "," << data_filter.size() << "," << dataset << "," << map_variant_name << "\n";
            ofs.close();
        } else {
            std::cerr << "Warning: cannot open results_pipeline.csv for appending\n";
        }
    } catch(...) {
        std::cerr << "Warning: exception while writing CSV\n";
    }

    try {
        const char* breakdown_env = std::getenv("BREAKDOWN_CSV");
        if (breakdown_env && std::string(breakdown_env).size() > 0) {
            const std::string breakdown_csv = breakdown_env;
            const std::string dataset = basename_of(in_path);
            bool need_header = false;
            std::ifstream ifs_check(breakdown_csv);
            if (!ifs_check.good()) need_header = true;
            ifs_check.close();

            std::ofstream ofs(breakdown_csv, std::ios::app);
            if (ofs) {
                if (need_header) {
                    ofs << "label,dataset,n_elements,map_variant,cuda_mode,io_ms,h2d_ms,d2h_ms,kernel_map_ms,kernel_filter_ms,kernel_reduce_ms,kernel_sort_ms,cpu_merge_ms,total_ms\n";
                }
                ofs << "openmp" << ",";
                ofs << dataset << ",";
                ofs << data.size() << ",";
                ofs << map_variant_name << ",";
                ofs << "na" << ",";
                ofs << ms(t_load - t0) << ",";
                ofs << ms(filter_prefix_end - filter_prefix_start) << ",";
                ofs << ms(filter_compact_end - filter_compact_start) << ",";
                ofs << ms(map_end - map_start) << ",";
                ofs << ms(filter_count_end - filter_count_start) << ",";
                ofs << ms(reduce_end - reduce_start) << ",";
                ofs << ms(sort_end - sort_start) << ",";
                ofs << 0 << ",";
                ofs << ms(t_end - t_load) << "\n";
                ofs.close();
            }
        }
    } catch(...) {
        std::cerr << "Warning: exception while writing breakdown CSV\n";
    }

    return 0;
}
