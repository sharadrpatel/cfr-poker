#include "solver.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cfr {
namespace {

// Regret matching: play each action in proportion to how much we regret not having
// played it. With no positive regret, play uniformly.
void regret_matching(const double* regret, int n, double* out) {
    double total = 0;
    for (int a = 0; a < n; ++a) total += std::max(regret[a], 0.0);
    for (int a = 0; a < n; ++a) out[a] = total > 0 ? std::max(regret[a], 0.0) / total : 1.0 / n;
}

constexpr uint32_t kMaxChunks = 16;

} // namespace

Solver::Solver(const Tree& tree, Variant variant, int threads, uint64_t seed)
    : tree_(tree), variant_(variant), regret_(tree.num_action_slots), strategy_sum_(tree.num_action_slots),
      current_(tree.num_action_slots), pool_(variant == Variant::Sampled ? 1 : threads), rng_(seed) {
    if (variant != Variant::Sampled) chunks_.resize(std::min<uint32_t>(tree.nodes[0].wide_children, kMaxChunks));
    for (auto& s : chunks_) {
        s.regret.resize(tree.num_action_slots);
        s.strategy_sum.resize(tree.num_action_slots);
    }
    refresh_current_strategy(0);
    refresh_current_strategy(1);
}

void Solver::refresh_current_strategy(int player) {
    for (const Infoset& info : tree_.infosets)
        if (info.player == player) regret_matching(&regret_[info.offset], info.num_actions, &current_[info.offset]);
}

void Solver::iterate(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        ++t_;
        for (int player = 0; player < 2; ++player) {
            if (variant_ == Variant::Sampled)
                walk_sampled(0, player);
            else
                update_player(player);
        }
    }
}

// One half-iteration. All threads read the same frozen strategy and write to
// separate arrays, so the traversal needs no locks and no atomics on regrets.
void Solver::update_player(int player) {
    const Node& root = tree_.nodes[0];
    const uint32_t deals = root.wide_children, num_chunks = static_cast<uint32_t>(chunks_.size());
    std::atomic<uint32_t> next_chunk{0};

    pool_.run([&](int) {
        for (uint32_t c; (c = next_chunk.fetch_add(1, std::memory_order_relaxed)) < num_chunks;) {
            Scratch& out = chunks_[c];
            std::fill(out.regret.begin(), out.regret.end(), 0.0);
            std::fill(out.strategy_sum.begin(), out.strategy_sum.end(), 0.0);
            out.visited = 0;
            for (uint32_t d = deals * c / num_chunks; d < deals * (c + 1) / num_chunks; ++d) {
                const uint32_t edge = root.first_child + d;
                walk(tree_.children[edge], player, 1.0, tree_.chance_probs[edge], out);
            }
        }
    });
    for (const Scratch& s : chunks_) nodes_visited_ += s.visited;

    // How much history to keep, and how much this iteration's strategy counts.
    const double t = t_;
    double keep_positive = 1, keep_negative = 1, keep_strategy = 1, strategy_weight = 1;
    if (variant_ == Variant::Plus) {
        strategy_weight = t;
    } else if (variant_ == Variant::Discount) {
        const double p = std::pow(t - 1, 1.5);
        keep_positive = p / (p + 1);
        keep_negative = 0.5;
        keep_strategy = std::pow((t - 1) / t, 2.0);
    }

    for (const Infoset& info : tree_.infosets) {
        if (info.player != player) continue;
        for (uint32_t i = info.offset; i < info.offset + info.num_actions; ++i) {
            double r = regret_[i] * (regret_[i] > 0 ? keep_positive : keep_negative);
            double s = strategy_sum_[i] * keep_strategy;
            for (const Scratch& part : chunks_) {
                r += part.regret[i];
                s += strategy_weight * part.strategy_sum[i];
            }
            regret_[i] = variant_ == Variant::Plus ? std::max(r, 0.0) : r;
            strategy_sum_[i] = s;
        }
    }
    refresh_current_strategy(player);
}

// Returns the value of `node` to `player`.
//   reach_me:     probability that `player`'s own choices lead here
//   reach_others: probability that chance and the opponent lead here
double Solver::walk(uint32_t id, int player, double reach_me, double reach_others, Scratch& out) const {
    const Node& n = tree_.nodes[id];
    ++out.visited;
    if (n.type == NodeType::Terminal) return player == 0 ? n.payoff : -n.payoff;
    // Nothing below here can change a regret or an average, so skip the subtree.
    if (reach_me == 0 && reach_others == 0) return 0;

    const uint32_t* kids = &tree_.children[n.first_child];
    if (n.type == NodeType::Chance) {
        const double* p = &tree_.chance_probs[n.first_child];
        double value = 0;
        for (uint32_t c = 0; c < n.wide_children; ++c)
            value += p[c] * walk(kids[c], player, reach_me, reach_others * p[c], out);
        return value;
    }

    const uint32_t offset = tree_.infosets[n.infoset].offset;
    const double* sigma = &current_[offset];
    double value = 0;
    if (n.player != player) {
        for (int a = 0; a < n.num_children; ++a)
            value += sigma[a] * walk(kids[a], player, reach_me, reach_others * sigma[a], out);
        return value;
    }

    double action_value[8];
    for (int a = 0; a < n.num_children; ++a) {
        action_value[a] = walk(kids[a], player, reach_me * sigma[a], reach_others, out);
        value += sigma[a] * action_value[a];
    }
    for (int a = 0; a < n.num_children; ++a) {
        out.regret[offset + a] += reach_others * (action_value[a] - value);
        out.strategy_sum[offset + a] += reach_me * sigma[a];
    }
    return value;
}

// External sampling: try every action for `player`, but sample one outcome for chance
// and for the opponent. Each pass is noisy and very cheap.
double Solver::walk_sampled(uint32_t id, int player) {
    const Node& n = tree_.nodes[id];
    ++nodes_visited_;
    if (n.type == NodeType::Terminal) return player == 0 ? n.payoff : -n.payoff;

    const uint32_t* kids = &tree_.children[n.first_child];
    auto sample = [&](const double* p, uint32_t count) {
        double u = std::uniform_real_distribution<double>(0, 1)(rng_);
        for (uint32_t i = 0; i + 1 < count; ++i)
            if ((u -= p[i]) < 0) return i;
        return count - 1;
    };
    if (n.type == NodeType::Chance)
        return walk_sampled(kids[sample(&tree_.chance_probs[n.first_child], n.wide_children)], player);

    const uint32_t offset = tree_.infosets[n.infoset].offset;
    double sigma[8];
    regret_matching(&regret_[offset], n.num_children, sigma);
    if (n.player != player) {
        for (int a = 0; a < n.num_children; ++a) strategy_sum_[offset + a] += sigma[a];
        return walk_sampled(kids[sample(sigma, n.num_children)], player);
    }
    double action_value[8], value = 0;
    for (int a = 0; a < n.num_children; ++a) {
        action_value[a] = walk_sampled(kids[a], player);
        value += sigma[a] * action_value[a];
    }
    for (int a = 0; a < n.num_children; ++a) regret_[offset + a] += action_value[a] - value;
    return value;
}

// The *average* strategy converges to equilibrium. The current one may cycle forever.
Profile Solver::average_strategy() const {
    Profile avg(tree_.num_action_slots);
    for (const Infoset& info : tree_.infosets) {
        double total = 0;
        for (int a = 0; a < info.num_actions; ++a) total += strategy_sum_[info.offset + a];
        for (int a = 0; a < info.num_actions; ++a)
            avg[info.offset + a] = total > 0 ? strategy_sum_[info.offset + a] / total : 1.0 / info.num_actions;
    }
    return avg;
}

// ---------------------------------------------------------------- evaluation

double expected_value(const Tree& tree, const Profile& profile) {
    struct Walker {
        const Tree& t;
        const Profile& p;
        double value(uint32_t id) const {
            const Node& n = t.nodes[id];
            if (n.type == NodeType::Terminal) return n.payoff;
            double v = 0;
            for (uint32_t c = 0; c < t.child_count(n); ++c) {
                const uint32_t edge = n.first_child + c;
                const double prob =
                    n.type == NodeType::Chance ? t.chance_probs[edge] : p[t.infosets[n.infoset].offset + c];
                if (prob > 0) v += prob * value(t.children[edge]);
            }
            return v;
        }
    };
    return Walker{tree, profile}.value(0);
}

namespace {

// The best responder must pick ONE action per infoset, because it cannot see the
// opponent's card. So each action is scored across every node in the infoset,
// weighted by how likely chance and the opponent are to have led there.
struct BestResponse {
    const Tree& t;
    const Profile& p;
    int player;
    std::vector<double> reach; // chance * opponent probability of each node
    std::vector<int> choice;   // chosen action per infoset, -1 until computed

    BestResponse(const Tree& tree, const Profile& profile, int pl)
        : t(tree), p(profile), player(pl), reach(tree.nodes.size()), choice(tree.infosets.size(), -1) {
        fill_reach(0, 1.0);
    }

    void fill_reach(uint32_t id, double r) {
        reach[id] = r;
        const Node& n = t.nodes[id];
        for (uint32_t c = 0; c < (n.type == NodeType::Terminal ? 0 : t.child_count(n)); ++c) {
            const uint32_t edge = n.first_child + c;
            double q = 1;
            if (n.type == NodeType::Chance) q = t.chance_probs[edge];
            else if (n.player != player) q = p[t.infosets[n.infoset].offset + c];
            fill_reach(t.children[edge], r * q);
        }
    }

    int best_action(uint32_t infoset) {
        if (choice[infoset] >= 0) return choice[infoset];
        const Infoset& info = t.infosets[infoset];
        int best = 0;
        double best_value = -1e300;
        for (int a = 0; a < info.num_actions; ++a) {
            double v = 0;
            for (uint32_t id : info.nodes)
                if (reach[id] > 0) v += reach[id] * value(t.children[t.nodes[id].first_child + a]);
            if (v > best_value) best_value = v, best = a;
        }
        return choice[infoset] = best;
    }

    double value(uint32_t id) {
        const Node& n = t.nodes[id];
        if (n.type == NodeType::Terminal) return player == 0 ? n.payoff : -n.payoff;
        if (n.type == NodeType::Decision && n.player == player)
            return value(t.children[n.first_child + best_action(n.infoset)]);
        double v = 0;
        for (uint32_t c = 0; c < t.child_count(n); ++c) {
            const uint32_t edge = n.first_child + c;
            const double q =
                n.type == NodeType::Chance ? t.chance_probs[edge] : p[t.infosets[n.infoset].offset + c];
            if (q > 0) v += q * value(t.children[edge]);
        }
        return v;
    }
};

} // namespace

double best_response_value(const Tree& tree, const Profile& profile, int player) {
    return BestResponse(tree, profile, player).value(0);
}

double exploitability(const Tree& tree, const Profile& profile) {
    return (best_response_value(tree, profile, 0) + best_response_value(tree, profile, 1)) / 2;
}

} // namespace cfr
