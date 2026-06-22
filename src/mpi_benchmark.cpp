#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <iomanip>
#include <ctime>
#include <limits>
#include <cstdlib>
#include <cmath>

static std::string basename_of(const std::string& p) {
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

using steady_clock_t = std::chrono::steady_clock;
#define SAMPLES_PER_RANK 10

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
    MPI_Init(&argc, &argv);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);

    std::string in_path = "data/random_floats.bin";
    uint64_t max_elements = 0;
    if (argc > 1) in_path = argv[1];
    if (argc > 2) {
        try { max_elements = std::stoull(argv[2]); } catch(...) { if (rank == 0) std::cerr << "Invalid max_elements\n"; MPI_Finalize(); return 1; }
    }

    const MapVariant map_variant = parse_map_variant_from_env();
    const int map_iters = map_variant_iters(map_variant);
    const char* map_variant_name = map_variant_to_cstr(map_variant);

    auto t0 = steady_clock_t::now();

    MPI_File fh;
    MPI_Offset file_size = 0;
    if (MPI_File_open(MPI_COMM_WORLD, in_path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
        if (rank == 0) std::cerr << "Failed to open file: " << in_path << '\n';
        MPI_Finalize();
        return 1;
    }
    MPI_File_get_size(fh, &file_size);
    uint64_t total_elements = static_cast<uint64_t>(file_size / sizeof(float));
    if (max_elements > 0 && max_elements < total_elements) total_elements = max_elements;

    uint64_t base = total_elements / static_cast<uint64_t>(world);
    uint64_t rem = total_elements % static_cast<uint64_t>(world);
    uint64_t local_count = base + (static_cast<uint64_t>(rank) < rem ? 1 : 0);
    uint64_t start = static_cast<uint64_t>(rank) * base + (static_cast<uint64_t>(rank) < rem ? static_cast<uint64_t>(rank) : rem);

    std::vector<float> local_data;
    try { local_data.resize(static_cast<size_t>(local_count)); }
    catch(...) { std::cerr << "Rank " << rank << ": cannot allocate local buffer of " << local_count << " floats\n"; MPI_File_close(&fh); MPI_Finalize(); return 1; }

    MPI_Offset offset_bytes = static_cast<MPI_Offset>(start) * static_cast<MPI_Offset>(sizeof(float));
    MPI_Status status;
    MPI_File_read_at_all(fh, offset_bytes, local_data.data(), static_cast<int>(local_count), MPI_FLOAT, &status);
    MPI_File_close(&fh);
    auto t_load = steady_clock_t::now();

    if (rank == 0) {
        std::cout << "Loaded total " << total_elements << " floats from " << in_path << " (distributed across " << world << " ranks)\n";
        std::cout << "Map variant: " << map_variant_name << "\n";
    }

    std::vector<float> local_map(local_count);
    auto map_start = steady_clock_t::now();
    for (size_t i = 0; i < local_count; ++i) local_map[i] = map_transform(local_data[i], map_iters);
    auto map_end = steady_clock_t::now();

    auto filter_start = steady_clock_t::now();
    std::vector<float> local_filter;
    local_filter.reserve(local_count / 4 + 4);
    for (size_t i = 0; i < local_count; ++i) if (local_map[i] > 0.5f) local_filter.push_back(local_map[i]);
    uint64_t local_kept = static_cast<uint64_t>(local_filter.size());
    uint64_t global_kept = 0;
    MPI_Reduce(&local_kept, &global_kept, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    auto filter_end = steady_clock_t::now();

    auto reduce_start = steady_clock_t::now();
    double local_sum = std::accumulate(local_filter.begin(), local_filter.end(), 0.0);
    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    auto reduce_end = steady_clock_t::now();

    auto sort_start = steady_clock_t::now();

    std::vector<float> local_sort = local_filter;

    auto local_sort_start = steady_clock_t::now();
    std::sort(local_sort.begin(), local_sort.end());
    auto local_sort_end = steady_clock_t::now();

    long long sampling_ms_local = 0;
    long long pivot_bcast_ms_local = 0;
    long long partition_ms_local = 0;
    long long alltoall_ms_local = 0;
    long long alltoallv_ms_local = 0;
    long long final_sort_ms_local = 0;

    if (world > 1) {
        int num_pivots = world - 1;
        int samples_per_rank = SAMPLES_PER_RANK;
        int total_samples = world * samples_per_rank;

        auto sampling_start = steady_clock_t::now();
        std::vector<float> local_samples(samples_per_rank, std::numeric_limits<float>::lowest());
        if (!local_sort.empty()) {
            for (int i = 0; i < samples_per_rank; ++i) {
                size_t idx = (static_cast<size_t>(i + 1) * local_sort.size()) / static_cast<size_t>(samples_per_rank + 1);
                if (idx >= local_sort.size()) idx = local_sort.size() - 1;
                local_samples[i] = local_sort[idx];
            }
        }

        std::vector<float> all_samples;
        if (rank == 0) all_samples.resize(total_samples);
        MPI_Gather(local_samples.data(), samples_per_rank, MPI_FLOAT,
                   rank == 0 ? all_samples.data() : nullptr, samples_per_rank, MPI_FLOAT,
                   0, MPI_COMM_WORLD);
        auto sampling_end = steady_clock_t::now();
        sampling_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(sampling_end - sampling_start).count());

        std::vector<float> pivots(num_pivots);
        auto pivot_bcast_start = steady_clock_t::now();
        if (rank == 0) {
            std::sort(all_samples.begin(), all_samples.end());
            for (int i = 0; i < num_pivots; ++i) {
                int pick = (i + 1) * world - 1;
                if (pick < 0) pick = 0;
                if (pick >= static_cast<int>(all_samples.size())) pick = static_cast<int>(all_samples.size()) - 1;
                pivots[i] = all_samples[pick];
            }
        }
        MPI_Bcast(pivots.data(), num_pivots, MPI_FLOAT, 0, MPI_COMM_WORLD);
        auto pivot_bcast_end = steady_clock_t::now();
        pivot_bcast_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(pivot_bcast_end - pivot_bcast_start).count());

        auto partition_start = steady_clock_t::now();
        std::vector<int> send_counts(world);
        std::vector<int> send_displs(world);

        auto current_it = local_sort.begin();
        send_displs[0] = 0;
        for (int i = 0; i < num_pivots; ++i) {
            auto next_it = std::upper_bound(current_it, local_sort.end(), pivots[i]);
            send_counts[i] = static_cast<int>(std::distance(current_it, next_it));
            if (i < world - 1) {
                send_displs[i + 1] = send_displs[i] + send_counts[i];
            }
            current_it = next_it;
        }
        send_counts[world - 1] = static_cast<int>(std::distance(current_it, local_sort.end()));
        auto partition_end = steady_clock_t::now();
        partition_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(partition_end - partition_start).count());

        std::vector<int> recv_counts(world);
        auto alltoall_start = steady_clock_t::now();
        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        auto alltoall_end = steady_clock_t::now();
        alltoall_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(alltoall_end - alltoall_start).count());

        std::vector<int> recv_displs(world);
        int total_recv = 0;
        recv_displs[0] = 0;
        total_recv += recv_counts[0];
        for (int i = 1; i < world; ++i) {
            recv_displs[i] = recv_displs[i - 1] + recv_counts[i - 1];
            total_recv += recv_counts[i];
        }

        std::vector<float> recv_data;
        try { recv_data.resize(static_cast<size_t>(total_recv)); }
        catch(...) { std::cerr << "Rank " << rank << ": cannot allocate recv buffer of " << total_recv << " floats\n"; MPI_Finalize(); return 1; }

        auto alltoallv_start = steady_clock_t::now();
        MPI_Alltoallv(local_sort.data(), send_counts.data(), send_displs.data(), MPI_FLOAT,
                      recv_data.data(), recv_counts.data(), recv_displs.data(), MPI_FLOAT,
                      MPI_COMM_WORLD);
        auto alltoallv_end = steady_clock_t::now();
        alltoallv_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(alltoallv_end - alltoallv_start).count());

        auto final_sort_start = steady_clock_t::now();
        std::sort(recv_data.begin(), recv_data.end());
        auto final_sort_end = steady_clock_t::now();
        final_sort_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(final_sort_end - final_sort_start).count());

        local_sort = std::move(recv_data);
    }

    // Final gather: materialize the full globally-sorted array on rank 0 so that
    // the MPI deliverable matches seq/omp (one contiguous sorted array).
    // Counted inside the sort phase (before sort_end) -> included in sort_ms and total.
    {
        int local_n = static_cast<int>(local_sort.size());
        std::vector<int> gather_counts;
        if (rank == 0) gather_counts.resize(static_cast<size_t>(world));
        MPI_Gather(&local_n, 1, MPI_INT,
                   rank == 0 ? gather_counts.data() : nullptr, 1, MPI_INT,
                   0, MPI_COMM_WORLD);

        std::vector<int> gather_displs;
        std::vector<float> global_sorted;
        if (rank == 0) {
            gather_displs.resize(static_cast<size_t>(world));
            long long total_gathered = 0;
            gather_displs[0] = 0;
            for (int i = 0; i < world; ++i) {
                if (i > 0) gather_displs[i] = gather_displs[i - 1] + gather_counts[i - 1];
                total_gathered += gather_counts[i];
            }
            try { global_sorted.resize(static_cast<size_t>(total_gathered)); }
            catch(const std::bad_alloc&) {
                std::cerr << "Rank 0: cannot allocate global_sorted buffer of " << total_gathered << " floats\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        MPI_Gatherv(local_sort.data(), local_n, MPI_FLOAT,
                    rank == 0 ? global_sorted.data() : nullptr,
                    rank == 0 ? gather_counts.data() : nullptr,
                    rank == 0 ? gather_displs.data() : nullptr,
                    MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    auto sort_end = steady_clock_t::now();
    long long sort_ms_local = static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(sort_end - sort_start).count());

    int local_sorted = std::is_sorted(local_sort.begin(), local_sort.end()) ? 1 : 0;
    int boundary_ok = 1;
    if (world > 1) {
        float my_first = local_sort.empty() ? std::numeric_limits<float>::lowest() : local_sort.front();
        float my_last = local_sort.empty() ? std::numeric_limits<float>::lowest() : local_sort.back();
        float prev_last = std::numeric_limits<float>::lowest();
        if (rank > 0) {
            MPI_Recv(&prev_last, 1, MPI_FLOAT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (!local_sort.empty() && prev_last > my_first) boundary_ok = 0;
        }
        if (rank < world - 1) {
            MPI_Send(&my_last, 1, MPI_FLOAT, rank + 1, 0, MPI_COMM_WORLD);
        }
    }
    int local_valid = (local_sorted && boundary_ok) ? 1 : 0;
    int global_sort_valid = 0;
    MPI_Reduce(&local_valid, &global_sort_valid, 1, MPI_INT, MPI_LAND, 0, MPI_COMM_WORLD);

    auto t_end = steady_clock_t::now();

    auto ms_fn = [](auto dt)->long long { return static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(dt).count()); };
    long long load_ms_local = ms_fn(t_load - t0);
    long long map_ms_local = ms_fn(map_end - map_start);
    long long filter_ms_local = ms_fn(filter_end - filter_start);
    long long reduce_ms_local = ms_fn(reduce_end - reduce_start);
    long long total_ms_local = ms_fn(t_end - t_load);
    long long local_sort_ms_local = ms_fn(local_sort_end - local_sort_start);

    long long load_ms_max = 0, map_ms_max = 0, filter_ms_max = 0, reduce_ms_max = 0, sort_ms_max = 0, total_ms_max = 0;
    long long local_sort_ms_max = 0, sampling_ms_max = 0, pivot_bcast_ms_max = 0, partition_ms_max = 0, alltoall_ms_max = 0, alltoallv_ms_max = 0, final_sort_ms_max = 0;

    MPI_Reduce(&load_ms_local, &load_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&map_ms_local, &map_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&filter_ms_local, &filter_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&reduce_ms_local, &reduce_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sort_ms_local, &sort_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_ms_local, &total_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(&local_sort_ms_local, &local_sort_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sampling_ms_local, &sampling_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&pivot_bcast_ms_local, &pivot_bcast_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&partition_ms_local, &partition_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&alltoall_ms_local, &alltoall_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&alltoallv_ms_local, &alltoallv_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_sort_ms_local, &final_sort_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Timings (ms) [max across ranks]:\n";
        std::cout << "  load:   " << load_ms_max << "\n";
        std::cout << "  map:    " << map_ms_max << "\n";
        std::cout << "  filter: " << filter_ms_max << " (kept " << global_kept << ")\n";
        std::cout << "  reduce: " << reduce_ms_max << " (sum=" << std::fixed << std::setprecision(6) << global_sum << std::defaultfloat << ")\n";
        std::cout << "  sort:   " << sort_ms_max << "\n";
        std::cout << "    local_sort_ms: " << local_sort_ms_max << "\n";
        std::cout << "    sampling_gather_ms: " << sampling_ms_max << "\n";
        std::cout << "    pivot_bcast_ms: " << pivot_bcast_ms_max << "\n";
        std::cout << "    partition_ms: " << partition_ms_max << "\n";
        std::cout << "    alltoall_ms: " << alltoall_ms_max << "\n";
        std::cout << "    alltoallv_ms: " << alltoallv_ms_max << "\n";
        std::cout << "    final_sort_ms: " << final_sort_ms_max << "\n";
        std::cout << "  total:  " << total_ms_max << "\n";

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
                ofs << "mpi_sample_sort" << ",";
                ofs << in_path << ",";
                ofs << total_elements << ",";
                ofs << world << ",";
                ofs << load_ms_max << ",";
                ofs << map_ms_max << ",";
                ofs << filter_ms_max << "," << global_kept << ",";
                ofs << reduce_ms_max << ",";
                ofs.setf(std::ios::fixed); ofs << std::setprecision(6) << global_sum; ofs.unsetf(std::ios::fixed);
                ofs << "," << sort_ms_max << "," << total_ms_max << "," << global_sort_valid << "," << global_kept << "," << dataset << "," << map_variant_name << "\n";
                ofs.close();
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
                    long long comm_and_merge_ms = sampling_ms_max + pivot_bcast_ms_max + partition_ms_max + alltoall_ms_max + alltoallv_ms_max;
                    long long sort_local_plus_final_ms = local_sort_ms_max + final_sort_ms_max;

                    ofs << "mpi_sample_sort" << ",";
                    ofs << dataset << ",";
                    ofs << total_elements << ",";
                    ofs << map_variant_name << ",";
                    ofs << "na" << ",";
                    ofs << load_ms_max << ",";
                    ofs << alltoall_ms_max << ",";
                    ofs << alltoallv_ms_max << ",";
                    ofs << map_ms_max << ",";
                    ofs << filter_ms_max << ",";
                    ofs << reduce_ms_max << ",";
                    ofs << sort_local_plus_final_ms << ",";
                    ofs << comm_and_merge_ms << ",";
                    ofs << total_ms_max << "\n";
                    ofs.close();
                }
            }
        } catch(...) {
            std::cerr << "Warning: exception while writing breakdown CSV\n";
        }
    }

    MPI_Finalize();
    return 0;
}
