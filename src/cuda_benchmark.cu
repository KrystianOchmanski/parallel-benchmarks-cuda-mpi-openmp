#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <cuda_runtime.h>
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
#include <cstdlib>
#include <queue>
#include <cstdio>
#include <thread>
#include <mutex>
#include <limits>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>

static std::string basename_of(const std::string& p) {
    size_t pos = p.find_last_of("/\\\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

using steady_clock_t = std::chrono::steady_clock;

inline void checkCuda(cudaError_t err, const char* msg="") {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << msg << " : " << cudaGetErrorString(err) << "\n";
        exit(1);
    }
}

struct MapTransformFunctor {
    int iters;

    __host__ __device__ explicit MapTransformFunctor(int i = 0) : iters(i) {}

    __device__ float operator()(float x) const {
        float y = x * 2.0f;
        for (int i = 0; i < iters; ++i) {
            y = y * 1.0000001f + 0.0001f;
            y = y - 0.00005f;
            y = y + x * 0.00001f;
        }
        return y;
    }
};

struct IsGreaterThanPointFive {
    __device__ bool operator()(float x) const { return x > 0.5f; }
};

struct GpuPhaseTimes {
    float io_ms = 0.0f;
    float h2d_ms = 0.0f;
    float map_ms = 0.0f;
    float filter_ms = 0.0f;
    float reduce_ms = 0.0f;
    float sort_ms = 0.0f;
    float d2h_ms = 0.0f;
};

struct GpuInCoreResult {
    GpuPhaseTimes t;
    size_t kept = 0;
    double sum = 0.0;
    std::vector<float> sorted_filtered;
};

static float elapsed_ms(cudaEvent_t e_start, cudaEvent_t e_stop) {
    float ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&ms, e_start, e_stop));
    return ms;
}

static bool parse_truthy_env(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return false;
    const std::string s(v);
    return s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "YES";
}

static std::string parse_map_variant_from_env() {
    const char* v = std::getenv("MAP_VARIANT");
    if (!v || !*v) return "baseline";
    const std::string s(v);
    if (s == "baseline" || s == "medium" || s == "high") return s;
    std::cerr << "Warning: unknown MAP_VARIANT='" << s << "', falling back to baseline\n";
    return "baseline";
}

static int map_variant_iters(const std::string& map_variant_name) {
    if (map_variant_name == "baseline") return 0;
    if (map_variant_name == "medium") return 8;
    if (map_variant_name == "high") return 32;
    return 0;
}

static void run_incore_on_gpu(
    int gpu_id,
    const float* host_ptr,
    size_t n,
    int map_iters,
    GpuInCoreResult* out
) {
    cudaSetDevice(gpu_id);

    cudaStream_t stream{};
    checkCuda(cudaStreamCreate(&stream));
    cudaEvent_t e_start{}, e_stop{};
    checkCuda(cudaEventCreate(&e_start));
    checkCuda(cudaEventCreate(&e_stop));

    thrust::device_vector<float> d_data(n);
    thrust::device_vector<float> d_filt(n);

    // H2D
    checkCuda(cudaEventRecord(e_start, stream));
    checkCuda(cudaMemcpyAsync(thrust::raw_pointer_cast(d_data.data()), host_ptr, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    checkCuda(cudaEventRecord(e_stop, stream));
    checkCuda(cudaEventSynchronize(e_stop));
    out->t.h2d_ms = elapsed_ms(e_start, e_stop);

    auto policy = thrust::cuda::par.on(stream);

    // Map
    checkCuda(cudaEventRecord(e_start, stream));
    thrust::transform(policy, d_data.begin(), d_data.end(), d_data.begin(), MapTransformFunctor(map_iters));
    checkCuda(cudaEventRecord(e_stop, stream));
    checkCuda(cudaEventSynchronize(e_stop));
    out->t.map_ms = elapsed_ms(e_start, e_stop);

    // Filter (materialize)
    checkCuda(cudaEventRecord(e_start, stream));
    auto end_it = thrust::copy_if(policy, d_data.begin(), d_data.end(), d_filt.begin(), IsGreaterThanPointFive());
    checkCuda(cudaEventRecord(e_stop, stream));
    checkCuda(cudaEventSynchronize(e_stop));
    out->t.filter_ms = elapsed_ms(e_start, e_stop);

    out->kept = static_cast<size_t>(end_it - d_filt.begin());

    // Reduce (on filtered)
    checkCuda(cudaEventRecord(e_start, stream));
    float reduce_sum_f = 0.0f;
    if (out->kept > 0) {
        reduce_sum_f = thrust::reduce(policy, d_filt.begin(), d_filt.begin() + static_cast<ptrdiff_t>(out->kept), 0.0f, thrust::plus<float>());
    }
    checkCuda(cudaEventRecord(e_stop, stream));
    checkCuda(cudaEventSynchronize(e_stop));
    out->t.reduce_ms = elapsed_ms(e_start, e_stop);
    out->sum = static_cast<double>(reduce_sum_f);

    // Sort (on filtered)
    checkCuda(cudaEventRecord(e_start, stream));
    if (out->kept > 0) {
        thrust::sort(policy, d_filt.begin(), d_filt.begin() + static_cast<ptrdiff_t>(out->kept));
    }
    checkCuda(cudaEventRecord(e_stop, stream));
    checkCuda(cudaEventSynchronize(e_stop));
    out->t.sort_ms = elapsed_ms(e_start, e_stop);

    // D2H of filtered+sorted (needed for multi-GPU merge / validation)
    out->sorted_filtered.resize(out->kept);
    if (out->kept > 0) {
        checkCuda(cudaEventRecord(e_start, stream));
        checkCuda(cudaMemcpyAsync(out->sorted_filtered.data(), thrust::raw_pointer_cast(d_filt.data()), out->kept * sizeof(float), cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.d2h_ms = elapsed_ms(e_start, e_stop);
    }

    checkCuda(cudaEventDestroy(e_start));
    checkCuda(cudaEventDestroy(e_stop));
    checkCuda(cudaStreamDestroy(stream));
}

struct GpuStreamingResult {
    GpuPhaseTimes t;
    size_t kept = 0;
    double sum = 0.0;
    std::vector<std::string> temp_files;
};

static void run_streaming_range_on_gpu(
    int gpu_id,
    const std::string& in_path,
    uint64_t start_elem,
    uint64_t count_elems,
    uint64_t chunk_elements,
    int map_iters,
    GpuStreamingResult* out
) {
    cudaSetDevice(gpu_id);

    cudaStream_t stream{};
    checkCuda(cudaStreamCreate(&stream));
    cudaEvent_t e_start{}, e_stop{};
    checkCuda(cudaEventCreate(&e_start));
    checkCuda(cudaEventCreate(&e_stop));

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "GPU" << gpu_id << ": Failed to open input file: " << in_path << "\n";
        exit(1);
    }
    ifs.seekg(static_cast<std::streamoff>(start_elem * sizeof(float)), std::ios::beg);

    const uint64_t chunk = chunk_elements;
    float* host_buf = nullptr;
    checkCuda(cudaHostAlloc(&host_buf, static_cast<size_t>(chunk) * sizeof(float), cudaHostAllocDefault));

    float* dev_in = nullptr;
    float* dev_out = nullptr;
    checkCuda(cudaMalloc(&dev_in, static_cast<size_t>(chunk) * sizeof(float)));
    checkCuda(cudaMalloc(&dev_out, static_cast<size_t>(chunk) * sizeof(float)));
    thrust::device_ptr<float> d_in(dev_in);
    thrust::device_ptr<float> d_out(dev_out);
    auto policy = thrust::cuda::par.on(stream);

    uint64_t remaining = count_elems;
    int chunk_idx = 0;

    while (remaining) {
        uint64_t cur = std::min(remaining, chunk);

        // Host IO
        auto t_io_start = steady_clock_t::now();
        ifs.read(reinterpret_cast<char*>(host_buf), static_cast<std::streamsize>(cur * sizeof(float)));
        auto t_io_end = steady_clock_t::now();
        out->t.io_ms += static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(t_io_end - t_io_start).count());

        // H2D
        checkCuda(cudaEventRecord(e_start, stream));
        checkCuda(cudaMemcpyAsync(dev_in, host_buf, static_cast<size_t>(cur) * sizeof(float), cudaMemcpyHostToDevice, stream));
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.h2d_ms += elapsed_ms(e_start, e_stop);

        // Map
        checkCuda(cudaEventRecord(e_start, stream));
        thrust::transform(policy, d_in, d_in + cur, d_in, MapTransformFunctor(map_iters));
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.map_ms += elapsed_ms(e_start, e_stop);

        // Filter (materialize to dev_out)
        checkCuda(cudaEventRecord(e_start, stream));
        auto out_end = thrust::copy_if(policy, d_in, d_in + cur, d_out, IsGreaterThanPointFive());
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.filter_ms += elapsed_ms(e_start, e_stop);

        size_t kept = static_cast<size_t>(out_end - d_out);
        out->kept += kept;

        // Reduce (on filtered)
        checkCuda(cudaEventRecord(e_start, stream));
        float local_sum = 0.0f;
        if (kept > 0) {
            local_sum = thrust::reduce(policy, d_out, d_out + static_cast<ptrdiff_t>(kept), 0.0f, thrust::plus<float>());
        }
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.reduce_ms += elapsed_ms(e_start, e_stop);
        out->sum += static_cast<double>(local_sum);

        // Sort (on filtered)
        checkCuda(cudaEventRecord(e_start, stream));
        if (kept > 0) {
            thrust::sort(policy, d_out, d_out + static_cast<ptrdiff_t>(kept));
        }
        checkCuda(cudaEventRecord(e_stop, stream));
        checkCuda(cudaEventSynchronize(e_stop));
        out->t.sort_ms += elapsed_ms(e_start, e_stop);

        // D2H (filtered+sorted chunk) and write
        if (kept > 0) {
            checkCuda(cudaEventRecord(e_start, stream));
            checkCuda(cudaMemcpyAsync(host_buf, dev_out, kept * sizeof(float), cudaMemcpyDeviceToHost, stream));
            checkCuda(cudaEventRecord(e_stop, stream));
            checkCuda(cudaEventSynchronize(e_stop));
            out->t.d2h_ms += elapsed_ms(e_start, e_stop);

            std::string tmp_name = "temp_chunk_gpu" + std::to_string(gpu_id) + "_" + std::to_string(chunk_idx++) + ".bin";
            std::ofstream ofs_tmp(tmp_name, std::ios::binary);
            ofs_tmp.write(reinterpret_cast<char*>(host_buf), static_cast<std::streamsize>(kept * sizeof(float)));
            ofs_tmp.close();
            out->temp_files.push_back(tmp_name);
        } else {
            // still increment chunk index for uniqueness / traceability
            (void)chunk_idx;
        }

        remaining -= cur;
    }

    ifs.close();
    checkCuda(cudaFree(dev_in));
    checkCuda(cudaFree(dev_out));
    checkCuda(cudaFreeHost(host_buf));
    checkCuda(cudaEventDestroy(e_start));
    checkCuda(cudaEventDestroy(e_stop));
    checkCuda(cudaStreamDestroy(stream));
}

int main(int argc, char** argv) {
    std::string in_path = "data/random_floats.bin";
    uint64_t max_elements = 0; // 0 means read all
    uint64_t chunk_elements = 0; // 0 means auto default
    if (argc > 1) in_path = argv[1];
    if (argc > 2) {
        try { max_elements = std::stoull(argv[2]); } catch(...) { std::cerr << "Invalid max_elements\n"; return 1; }
    }
    if (argc > 3) {
        try { chunk_elements = std::stoull(argv[3]); } catch(...) { std::cerr << "Invalid chunk_elements\n"; return 1; }
    }

    int dev = 0;
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found.\n";
        return 1;
    }
    // Use up to 2 GPUs if available (as described in the paper)
    int gpus_to_use = deviceCount >= 2 ? 2 : 1;
    cudaGetDevice(&dev);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);

    auto t0 = steady_clock_t::now();
    
    // Otwarcie pliku
    std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::cerr << "Failed to open input file: " << in_path << '\n'; return 1; }
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    uint64_t total_elements = static_cast<uint64_t>(size / sizeof(float));
    if (max_elements > 0 && max_elements < total_elements) total_elements = max_elements;

    if (chunk_elements == 0) {
        uint64_t default_chunk = 32ULL * 1024ULL * 1024ULL; // ~128MB
        chunk_elements = std::min(default_chunk, total_elements);
    }

    // Close the handle early: streaming mode opens its own file streams (possibly in parallel)
    ifs.close();

    // Sprawdzenie pamięci (per GPU for a partitioned dataset)
    bool single_shot = true;
    const bool force_streaming = parse_truthy_env("CUDA_FORCE_STREAMING");
    {
        uint64_t per_gpu_elements = (total_elements + static_cast<uint64_t>(gpus_to_use) - 1ULL) / static_cast<uint64_t>(gpus_to_use);
        uint64_t needed_bytes = per_gpu_elements * sizeof(float);
        // d_data + d_filt + temp
        uint64_t estimated_usage = needed_bytes * 3;
        uint64_t safety_margin = 512ULL * 1024ULL * 1024ULL + estimated_usage / 4;

        for (int g = 0; g < gpus_to_use; ++g) {
            cudaSetDevice(g);
            size_t free_mem = 0, total_mem = 0;
            cudaError_t cerr = cudaMemGetInfo(&free_mem, &total_mem);
            if (cerr != cudaSuccess) {
                single_shot = false;
                break;
            }
            std::cout << "Memory check GPU" << g << ": Free=" << (free_mem / 1024 / 1024) << "MB, "
                      << "Per-GPU data=" << (needed_bytes / 1024 / 1024) << "MB, "
                      << "Estimated usage=" << (estimated_usage / 1024 / 1024) << "MB, "
                      << "Safety margin=" << (safety_margin / 1024 / 1024) << "MB\n";
            if (static_cast<uint64_t>(free_mem) <= estimated_usage + safety_margin) {
                single_shot = false;
            }
        }

        if (single_shot) {
            std::cout << "Decision: Single-shot mode (partition fits on GPUs)\n";
        } else {
            std::cout << "Decision: Streaming mode (insufficient GPU memory for single-shot)\n";
        }
    }

    if (force_streaming) {
        single_shot = false;
        std::cout << "CUDA mode override: forcing streaming via CUDA_FORCE_STREAMING\n";
    }

    const std::string cuda_mode = single_shot ? "single_shot" : "streaming";
    std::cout << "CUDA mode: " << cuda_mode << "\n";
    const std::string map_variant_name = parse_map_variant_from_env();
    const int map_iters = map_variant_iters(map_variant_name);
    std::cout << "Map variant: " << map_variant_name << " (iters=" << map_iters << ")\n";

    // Zmienne do raportowania
    float load_ms = 0, map_ms = 0, filter_ms = 0, reduce_ms = 0, sort_ms = 0;
    float io_ms_breakdown = 0.0f;
    float h2d_ms_breakdown = 0.0f;
    float d2h_ms_breakdown = 0.0f;
    float kernel_map_ms_breakdown = 0.0f;
    float kernel_filter_ms_breakdown = 0.0f;
    float kernel_reduce_ms_breakdown = 0.0f;
    float kernel_sort_ms_breakdown = 0.0f;
    float cpu_merge_ms_breakdown = 0.0f;
    size_t kept_elements = 0;
    double reduce_result = 0.0;
    bool sort_valid = false;

    std::vector<std::string> temp_files;

    if (single_shot) {
        // Host allocation & Load
        std::vector<float> host_data(total_elements);
        auto t_io_start = steady_clock_t::now();
        {
            std::ifstream ifs_data(in_path, std::ios::binary);
            if (!ifs_data) { std::cerr << "Failed to open input file: " << in_path << '\n'; return 1; }
            ifs_data.read(reinterpret_cast<char*>(host_data.data()), static_cast<std::streamsize>(total_elements * sizeof(float)));
            ifs_data.close();
        }
        auto t_io_end = steady_clock_t::now();
        float file_read_ms = static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(t_io_end - t_io_start).count());

        // Split across GPUs
        uint64_t mid = total_elements / 2ULL;
        size_t n0 = (gpus_to_use == 2) ? static_cast<size_t>(mid) : static_cast<size_t>(total_elements);
        size_t n1 = (gpus_to_use == 2) ? static_cast<size_t>(total_elements - mid) : 0;

        GpuInCoreResult r0, r1;
        std::thread th0([&]() { run_incore_on_gpu(0, host_data.data(), n0, map_iters, &r0); });
        std::thread th1;
        if (gpus_to_use == 2) {
            th1 = std::thread([&]() { run_incore_on_gpu(1, host_data.data() + mid, n1, map_iters, &r1); });
        }
        th0.join();
        if (gpus_to_use == 2) th1.join();

        kept_elements = r0.kept + (gpus_to_use == 2 ? r1.kept : 0);
        reduce_result = r0.sum + (gpus_to_use == 2 ? r1.sum : 0.0);

        // Phase times as wallclock approximations (max across GPUs)
        float h2d_ms = r0.t.h2d_ms;
        float map_phase_ms = r0.t.map_ms;
        float filter_phase_ms = r0.t.filter_ms;
        float reduce_phase_ms = r0.t.reduce_ms;
        float sort_kernel_ms = r0.t.sort_ms;
        float d2h_phase_ms = r0.t.d2h_ms;
        if (gpus_to_use == 2) {
            h2d_ms = std::max(h2d_ms, r1.t.h2d_ms);
            map_phase_ms = std::max(map_phase_ms, r1.t.map_ms);
            filter_phase_ms = std::max(filter_phase_ms, r1.t.filter_ms);
            reduce_phase_ms = std::max(reduce_phase_ms, r1.t.reduce_ms);
            sort_kernel_ms = std::max(sort_kernel_ms, r1.t.sort_ms);
            d2h_phase_ms = std::max(d2h_phase_ms, r1.t.d2h_ms);
        }

        // Merge sorted vectors from GPUs (CPU) - part of sort stage for multi-GPU correctness
        auto t_merge_start = steady_clock_t::now();
        if (gpus_to_use == 2) {
            std::vector<float> merged;
            merged.reserve(kept_elements);
            std::merge(r0.sorted_filtered.begin(), r0.sorted_filtered.end(), r1.sorted_filtered.begin(), r1.sorted_filtered.end(), std::back_inserter(merged));
            sort_valid = std::is_sorted(merged.begin(), merged.end());
        } else {
            sort_valid = std::is_sorted(r0.sorted_filtered.begin(), r0.sorted_filtered.end());
        }
        auto t_merge_end = steady_clock_t::now();
        float merge_ms = static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(t_merge_end - t_merge_start).count());

        load_ms = file_read_ms + h2d_ms;
        map_ms = map_phase_ms;
        filter_ms = filter_phase_ms;
        reduce_ms = reduce_phase_ms;
        sort_ms = sort_kernel_ms + d2h_phase_ms + merge_ms;

        io_ms_breakdown = file_read_ms;
        h2d_ms_breakdown = h2d_ms;
        d2h_ms_breakdown = d2h_phase_ms;
        kernel_map_ms_breakdown = map_phase_ms;
        kernel_filter_ms_breakdown = filter_phase_ms;
        kernel_reduce_ms_breakdown = reduce_phase_ms;
        kernel_sort_ms_breakdown = sort_kernel_ms;
        cpu_merge_ms_breakdown = merge_ms;

    } else {
        std::cout << "Streaming mode: Dataset (" << total_elements << ") > GPU RAM. Using External Merge Sort across " << gpus_to_use << " GPU(s).\n";

        // Split range into two halves and process concurrently
        uint64_t mid = total_elements / 2ULL;
        uint64_t start0 = 0;
        uint64_t cnt0 = (gpus_to_use == 2) ? mid : total_elements;
        uint64_t start1 = mid;
        uint64_t cnt1 = (gpus_to_use == 2) ? (total_elements - mid) : 0;

        GpuStreamingResult s0, s1;
        std::thread th0([&]() { run_streaming_range_on_gpu(0, in_path, start0, cnt0, chunk_elements, map_iters, &s0); });
        std::thread th1;
        if (gpus_to_use == 2) {
            th1 = std::thread([&]() { run_streaming_range_on_gpu(1, in_path, start1, cnt1, chunk_elements, map_iters, &s1); });
        }
        th0.join();
        if (gpus_to_use == 2) th1.join();

        kept_elements = s0.kept + (gpus_to_use == 2 ? s1.kept : 0);
        reduce_result = s0.sum + (gpus_to_use == 2 ? s1.sum : 0.0);

        // Aggregate per-phase times (max across GPUs as wallclock approximation)
        float io0 = s0.t.io_ms;
        float io1 = (gpus_to_use == 2) ? s1.t.io_ms : 0.0f;
        float h2d0 = s0.t.h2d_ms;
        float h2d1 = (gpus_to_use == 2) ? s1.t.h2d_ms : 0.0f;
        float d2h0 = s0.t.d2h_ms;
        float d2h1 = (gpus_to_use == 2) ? s1.t.d2h_ms : 0.0f;
        float sort0 = s0.t.sort_ms;
        float sort1 = (gpus_to_use == 2) ? s1.t.sort_ms : 0.0f;
        float load0 = io0 + h2d0;
        float load1 = io1 + h2d1;
        load_ms = std::max(load0, load1);
        map_ms = std::max(s0.t.map_ms, (gpus_to_use == 2 ? s1.t.map_ms : 0.0f));
        filter_ms = std::max(s0.t.filter_ms, (gpus_to_use == 2 ? s1.t.filter_ms : 0.0f));
        reduce_ms = std::max(s0.t.reduce_ms, (gpus_to_use == 2 ? s1.t.reduce_ms : 0.0f));
        sort_ms = std::max(sort0 + d2h0, sort1 + d2h1);

        temp_files.insert(temp_files.end(), s0.temp_files.begin(), s0.temp_files.end());
        if (gpus_to_use == 2) temp_files.insert(temp_files.end(), s1.temp_files.begin(), s1.temp_files.end());

        // Merge (CPU)
        std::cout << "Merging " << temp_files.size() << " filtered+sorted chunks...\n";
        auto t_merge_start = steady_clock_t::now();

        struct HeapNode {
            float val;
            int file_idx;
            bool operator>(const HeapNode& other) const { return val > other.val; }
        };
        std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> min_heap;
        std::vector<std::ifstream> readers(temp_files.size());

        for (size_t i = 0; i < temp_files.size(); ++i) {
            readers[i].open(temp_files[i], std::ios::binary);
            float val;
            if (readers[i].read(reinterpret_cast<char*>(&val), sizeof(float))) {
                min_heap.push({val, (int)i});
            }
        }

        float prev_val = -std::numeric_limits<float>::infinity();
        bool merge_sorted = true;
        while (!min_heap.empty()) {
            HeapNode node = min_heap.top();
            min_heap.pop();
            if (node.val < prev_val) merge_sorted = false;
            prev_val = node.val;
            float next_val;
            if (readers[node.file_idx].read(reinterpret_cast<char*>(&next_val), sizeof(float))) {
                min_heap.push({next_val, node.file_idx});
            }
        }
        sort_valid = merge_sorted;

        for (size_t i = 0; i < temp_files.size(); ++i) {
            readers[i].close();
            std::remove(temp_files[i].c_str());
        }

        auto t_merge_end = steady_clock_t::now();
        float merge_ms = static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(t_merge_end - t_merge_start).count());
        sort_ms += merge_ms;

        io_ms_breakdown = std::max(io0, io1);
        h2d_ms_breakdown = std::max(h2d0, h2d1);
        d2h_ms_breakdown = std::max(d2h0, d2h1);
        kernel_map_ms_breakdown = map_ms;
        kernel_filter_ms_breakdown = filter_ms;
        kernel_reduce_ms_breakdown = reduce_ms;
        kernel_sort_ms_breakdown = std::max(sort0, sort1);
        cpu_merge_ms_breakdown = merge_ms;
    }

    auto t_end = steady_clock_t::now();
    long long total_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t0).count();
    // Exclude disk-read I/O from total to match the other backends (H2D and
    // streaming temp-file I/O remain part of the GPU pipeline cost).
    long long total_compute_ms = total_time_ms - static_cast<long long>(io_ms_breakdown);
    if (total_compute_ms < 0) total_compute_ms = 0;

    std::cout << "Timings (ms)\n";
    std::cout << "  load:   " << load_ms << "\n";
    std::cout << "  map:    " << map_ms << "\n";
    std::cout << "  filter: " << filter_ms << " (kept " << kept_elements << ")\n";
    std::cout << "  reduce: " << reduce_ms << " (sum=" << std::fixed << std::setprecision(6) << reduce_result << std::defaultfloat << ")\n";
    std::cout << "  sort:   " << sort_ms << "\n";
    std::cout << "  total:  " << total_compute_ms << "\n";

    // CSV logging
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
            ofs << "cuda" << ",";
            ofs << in_path << ",";
            ofs << total_elements << ",";
            ofs << gpus_to_use << ",";
            ofs << load_ms << ",";
            ofs << map_ms << ",";
            ofs << filter_ms << "," << kept_elements << ",";
            ofs << reduce_ms << ",";
            ofs.setf(std::ios::fixed); ofs<< std::setprecision(6) << reduce_result; ofs.unsetf(std::ios::fixed);
            ofs << "," << sort_ms << "," << total_compute_ms << "," << (sort_valid ? 1 : 0) << "," << kept_elements << "," << dataset << "," << map_variant_name << "\n";
            ofs.close();
        }
    } catch(...) {
        std::cerr << "Warning: exception while writing CSV\n";
    }

    // Breakdown CSV logging
    try {
        const char* breakdown_env = std::getenv("BREAKDOWN_CSV");
        if (breakdown_env && *breakdown_env) {
            const std::string breakdown_csv = breakdown_env;
            bool need_header = false;
            std::ifstream ifs_check(breakdown_csv);
            if (!ifs_check.good()) need_header = true;
            ifs_check.close();

            std::ofstream ofs(breakdown_csv, std::ios::app);
            if (ofs) {
                if (need_header) {
                    ofs << "label,dataset,n_elements,map_variant,cuda_mode,io_ms,h2d_ms,d2h_ms,kernel_map_ms,kernel_filter_ms,kernel_reduce_ms,kernel_sort_ms,cpu_merge_ms,total_ms\n";
                }
                const std::string dataset = basename_of(in_path);
                ofs << "cuda" << ","
                    << dataset << ","
                    << total_elements << ","
                    << map_variant_name << ","
                    << cuda_mode << ","
                    << io_ms_breakdown << ","
                    << h2d_ms_breakdown << ","
                    << d2h_ms_breakdown << ","
                    << kernel_map_ms_breakdown << ","
                    << kernel_filter_ms_breakdown << ","
                    << kernel_reduce_ms_breakdown << ","
                    << kernel_sort_ms_breakdown << ","
                    << cpu_merge_ms_breakdown << ","
                    << total_compute_ms << "\n";
                ofs.close();
            }
        }
    } catch(...) {
        std::cerr << "Warning: exception while writing breakdown CSV\n";
    }

    return 0;
}