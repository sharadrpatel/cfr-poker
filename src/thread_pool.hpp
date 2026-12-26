#pragma once
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cfr {

// Keeps its threads alive between calls. CFR makes thousands of short parallel
// passes, and starting new threads for each would cost more than the work itself.
class ThreadPool {
public:
    explicit ThreadPool(int threads) : size_(threads < 1 ? 1 : threads) {
        for (int i = 1; i < size_; ++i) workers_.emplace_back([this, i] { loop(i); });
    }
    ~ThreadPool() {
        {
            std::lock_guard lock(m_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& w : workers_) w.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return size_; }

    // Runs job(thread_index) once on every thread, including the caller, then waits.
    void run(const std::function<void(int)>& job) {
        if (size_ == 1) return job(0);
        {
            std::lock_guard lock(m_);
            job_ = &job;
            pending_ = size_ - 1;
            ++generation_;
        }
        start_.notify_all();
        job(0);
        std::unique_lock lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    void loop(int index) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int)>* job;
            {
                std::unique_lock lock(m_);
                start_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                job = job_;
            }
            (*job)(index);
            std::lock_guard lock(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }

    int size_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable start_, done_;
    const std::function<void(int)>* job_ = nullptr;
    int pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

} // namespace cfr
