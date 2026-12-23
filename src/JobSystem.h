// Sam — JobSystem.h (Phase 3, Lesson 6 extraction)
// Mirrors Wicked Engine's wiJobSystem API (wi::jobsystem): Dispatch(ctx,
// jobCount, groupSize, task, sharedmemory_size), Wait(ctx) with the
// calling thread stealing work, JobArgs{jobIndex, groupID, groupIndex,
// isFirstJobInGroup, isLastJobInGroup, sharedmemory}, context{atomic
// counter, Priority}. Jobs inside a group run serially on one thread;
// groups run in parallel — that is the unit the culling stream
// compaction (Lesson 7) is built on.
//
// Named simplifications vs Wicked: one global mutex-protected queue
// instead of per-thread queues with work stealing; std::function
// (may heap-allocate) instead of wi::function<void(JobArgs), 96>
// (JOB_SYSTEM_FIXED_SIZE_FUNCTION, never allocates); Priority is carried
// in the context but not scheduled on; shared memory is a heap vector
// per group instead of 64-byte-aligned stack memory; the counter counts
// groups, not jobs (fewer atomic hits, same Wait semantics).
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace sam::jobsystem {

struct JobArgs {
    uint32_t jobIndex = 0;    // job index relative to dispatch
    uint32_t groupID = 0;     // group index relative to dispatch
    uint32_t groupIndex = 0;  // job index relative to group
    bool isFirstJobInGroup = false;
    bool isLastJobInGroup = false;
    void* sharedmemory = nullptr; // per-group scratch (Dispatch arg)
};

using job_function_type = std::function<void(JobArgs)>;

enum class Priority { High, Low, Streaming };

// Defines a state of execution, can be waited on (Wicked's context).
struct context {
    std::atomic<uint32_t> counter{0};
    Priority priority = Priority::High;
};

namespace detail {
struct Group {
    context* ctx = nullptr;
    std::shared_ptr<job_function_type> fn;
    uint32_t base = 0, count = 0, groupID = 0;
    std::vector<uint8_t> shared; // sharedmemory_size bytes, per group
};
inline std::vector<std::thread> workers;
inline std::deque<Group> queue;
inline std::mutex mutex_;
inline std::condition_variable cv;
inline bool shutdown_ = false;
inline bool initialized_ = false;

inline void ExecuteGroup(Group g) {
    for (uint32_t i = 0; i < g.count; ++i) {
        JobArgs args;
        args.jobIndex = g.base + i;
        args.groupID = g.groupID;
        args.groupIndex = i;
        args.isFirstJobInGroup = (i == 0);
        args.isLastJobInGroup = (i + 1 == g.count);
        args.sharedmemory = g.shared.empty() ? nullptr : g.shared.data();
        (*g.fn)(args);
    }
    g.ctx->counter.fetch_sub(1, std::memory_order_relaxed);
}
inline void WorkerLoop() {
    for (;;) {
        Group g;
        {
            std::unique_lock<std::mutex> lk(mutex_);
            cv.wait(lk, [] { return shutdown_ || !queue.empty(); });
            if (shutdown_ && queue.empty()) return;
            g = std::move(queue.front());
            queue.pop_front();
        }
        ExecuteGroup(std::move(g));
        cv.notify_all();
    }
}
} // namespace detail

inline uint32_t GetThreadCount() {
    uint32_t n = std::thread::hardware_concurrency();
    return n > 0 ? n : 1;
}
inline void Initialize(uint32_t maxThreadCount = ~0u) {
    std::lock_guard<std::mutex> lk(detail::mutex_);
    if (detail::initialized_) return;
    detail::initialized_ = true;
    detail::shutdown_ = false;
    uint32_t n = maxThreadCount == ~0u ? GetThreadCount() : maxThreadCount;
    for (uint32_t i = 0; i < n; ++i) detail::workers.emplace_back(detail::WorkerLoop);
}
inline void ShutDown() {
    {
        std::lock_guard<std::mutex> lk(detail::mutex_);
        if (!detail::initialized_) return;
        detail::shutdown_ = true;
        detail::initialized_ = false;
    }
    detail::cv.notify_all();
    for (auto& t : detail::workers) t.join();
    detail::workers.clear();
}
inline uint32_t DispatchGroupCount(uint32_t jobCount, uint32_t groupSize) {
    return (jobCount + groupSize - 1) / groupSize;
}

// Divide a task into jobs and execute in parallel. Jobs inside a group
// execute serially on one thread (Wicked's Dispatch contract).
inline void Dispatch(context& ctx, uint32_t jobCount, uint32_t groupSize,
                     const job_function_type& task, size_t sharedmemory_size = 0) {
    if (jobCount == 0 || groupSize == 0) return;
    Initialize();
    auto fn = std::make_shared<job_function_type>(task);
    uint32_t groupCount = DispatchGroupCount(jobCount, groupSize);
    ctx.counter.fetch_add(groupCount, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(detail::mutex_);
        for (uint32_t gi = 0; gi < groupCount; ++gi) {
            detail::Group g;
            g.ctx = &ctx;
            g.fn = fn;
            g.base = gi * groupSize;
            g.count = std::min(groupSize, jobCount - g.base);
            g.groupID = gi;
            g.shared.assign(sharedmemory_size, 0);
            detail::queue.push_back(std::move(g));
        }
    }
    detail::cv.notify_all();
}
inline void Execute(context& ctx, const job_function_type& task) {
    Dispatch(ctx, 1, 1, task);
}
inline bool IsBusy(const context& ctx) {
    return ctx.counter.load(std::memory_order_relaxed) != 0;
}
inline uint32_t GetRemainingJobCount(const context& ctx) {
    return ctx.counter.load(std::memory_order_relaxed);
}

// Wait until all jobs in the context are done. The calling thread
// becomes a worker and steals groups off the queue (like Wicked's Wait).
inline void Wait(const context& ctx) {
    for (;;) {
        detail::Group g;
        bool have = false;
        {
            std::lock_guard<std::mutex> lk(detail::mutex_);
            if (!detail::queue.empty()) {
                g = std::move(detail::queue.front());
                detail::queue.pop_front();
                have = true;
            }
        }
        if (have) {
            detail::ExecuteGroup(std::move(g));
            continue;
        }
        std::unique_lock<std::mutex> lk(detail::mutex_);
        detail::cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
            return ctx.counter.load(std::memory_order_relaxed) == 0 ||
                   !detail::queue.empty();
        });
        if (ctx.counter.load(std::memory_order_relaxed) == 0) return;
    }
}

} // namespace sam::jobsystem
