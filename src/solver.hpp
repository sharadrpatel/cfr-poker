#pragma once
#include "thread_pool.hpp"
#include "tree.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace cfr {

enum class Variant {
    Vanilla,  // Zinkevich et al. 2007
    Plus,     // CFR+: negative regrets are clipped to zero, later iterations count more
    Discount, // DCFR (Brown & Sandholm 2019) with alpha=1.5, beta=0, gamma=2
    Sampled,  // External-sampling Monte Carlo CFR: visits a random slice of the tree
};

// A strategy profile: one probability per action slot, indexed by Infoset::offset.
using Profile = std::vector<double>;

class Solver {
public:
    Solver(const Tree& tree, Variant variant, int threads = 1, uint64_t seed = 1);

    void iterate(int iterations);
    Profile average_strategy() const;

    int iterations_done() const { return t_; }
    uint64_t nodes_visited() const { return nodes_visited_; }

private:
    // One per chunk of deals. Chunks are fixed by the game, not by the thread count, and
    // are merged in order, so any number of threads gives bit-identical results.
    struct alignas(64) Scratch {
        std::vector<double> regret;
        std::vector<double> strategy_sum;
        uint64_t visited = 0;
    };

    double walk(uint32_t node, int player, double reach_me, double reach_others, Scratch& out) const;
    double walk_sampled(uint32_t node, int player);
    void update_player(int player);
    void refresh_current_strategy(int player);

    const Tree& tree_;
    Variant variant_;
    int t_ = 0;
    uint64_t nodes_visited_ = 0;
    std::vector<double> regret_, strategy_sum_, current_;
    std::vector<Scratch> chunks_;
    ThreadPool pool_;
    std::mt19937_64 rng_;
};

// Expected chips per hand for player 0 when both players follow `profile`.
double expected_value(const Tree& tree, const Profile& profile);

// What `player` earns per hand by playing perfectly against the other half of `profile`.
double best_response_value(const Tree& tree, const Profile& profile, int player);

// Average amount a perfect opponent wins per hand. Zero means Nash equilibrium.
double exploitability(const Tree& tree, const Profile& profile);

} // namespace cfr
