#include "solver.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

using namespace cfr;
using Clock = std::chrono::steady_clock;

namespace {

const char* kUsage = R"(usage: cfr <command> [options]

commands
  solve      train and print the strategy
  converge   print a CSV of exploitability against work done, for every variant
  bench      time CFR+ with 1, 2, 4, ... threads
  play       play Kuhn or Leduc against the solved strategy

options
  --game kuhn|leduc    (default leduc)
  --ranks N            Leduc only: 2 to 13 ranks (default 3)
  --raises N           Leduc only: bets and raises allowed per round (default 2)
  --variant vanilla|plus|discount|sampled   (default plus)
  --iters N            (default 1000)
  --threads N          (default 1; for bench, the largest count to try)
  --seed N             (default 1)
)";

struct Options {
    std::string command, game = "leduc", variant = "plus";
    int ranks = 3, raises = 2, iters = 1000, threads = 1;
    uint64_t seed = 1;
};

Variant parse_variant(const std::string& s) {
    static const std::map<std::string, Variant> m = {{"vanilla", Variant::Vanilla},
                                                     {"plus", Variant::Plus},
                                                     {"discount", Variant::Discount},
                                                     {"sampled", Variant::Sampled}};
    auto it = m.find(s);
    if (it == m.end()) throw std::invalid_argument("unknown variant: " + s);
    return it->second;
}

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("no command given");
    Options o;
    o.command = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument(key + " needs a value");
        const std::string val = argv[i + 1];
        if (key == "--game") o.game = val;
        else if (key == "--variant") o.variant = val;
        else if (key == "--ranks") o.ranks = std::stoi(val);
        else if (key == "--raises") o.raises = std::stoi(val);
        else if (key == "--iters") o.iters = std::stoi(val);
        else if (key == "--threads") o.threads = std::stoi(val);
        else if (key == "--seed") o.seed = std::stoull(val);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.iters < 1) throw std::invalid_argument("--iters must be at least 1");
    return o;
}

Tree build(const Options& o) {
    if (o.game == "kuhn") return build_kuhn();
    if (o.game == "leduc") return build_leduc(o.ranks, o.raises);
    throw std::invalid_argument("unknown game: " + o.game);
}

const char* action_word(char a, bool facing_bet) {
    switch (a) {
    case 'f': return "fold";
    case 'c': return facing_bet ? "call" : "check";
    case 'b': return "bet";
    default: return facing_bet ? "raise" : "bet";
    }
}

void solve(const Options& o) {
    const Tree tree = build(o);
    Solver solver(tree, parse_variant(o.variant), o.threads, o.seed);
    const auto start = Clock::now();
    solver.iterate(o.iters);
    const double secs = std::chrono::duration<double>(Clock::now() - start).count();
    const Profile avg = solver.average_strategy();

    printf("%s: %zu nodes, %zu infosets\n", tree.name.c_str(), tree.nodes.size(), tree.infosets.size());
    printf("%d iterations of %s in %.3f s\n", o.iters, o.variant.c_str(), secs);
    printf("value to player 0: %+.6f chips/hand\n", expected_value(tree, avg));
    printf("exploitability:     %.6f chips/hand\n\n", exploitability(tree, avg));

    printf("card|board|history, then the probability of each action\n");
    const size_t shown = std::min<size_t>(tree.infosets.size(), 40);
    for (size_t i = 0; i < shown; ++i) {
        const Infoset& info = tree.infosets[i];
        const bool facing_bet = info.actions[0] == 'f';
        printf("  P%d %-12s", info.player, info.name.c_str());
        for (int a = 0; a < info.num_actions; ++a)
            printf("  %s %.3f", action_word(info.actions[a], facing_bet), avg[info.offset + a]);
        printf("\n");
    }
    if (shown < tree.infosets.size()) printf("  ... and %zu more\n", tree.infosets.size() - shown);
}

void converge(const Options& o) {
    const Tree tree = build(o);
    printf("variant,iteration,nodes_visited,exploitability\n");
    for (const char* name : {"vanilla", "plus", "discount", "sampled"}) {
        Solver solver(tree, parse_variant(name), o.threads, o.seed);
        // Sampled iterations are far cheaper, so it gets the same node budget instead.
        const bool sampled = !strcmp(name, "sampled");
        const uint64_t budget = uint64_t(o.iters) * 2 * tree.nodes.size();
        for (int target = 1;; target = target * 5 / 4 + 1) {
            if (!sampled) target = std::min(target, o.iters);
            solver.iterate(target - solver.iterations_done());
            printf("%s,%d,%llu,%.9f\n", name, target, static_cast<unsigned long long>(solver.nodes_visited()),
                   exploitability(tree, solver.average_strategy()));
            if (sampled ? solver.nodes_visited() >= budget : target == o.iters) break;
        }
    }
}

void bench(const Options& o) {
    const Tree tree = build(o);
    printf("%s: %zu nodes, %zu infosets, %d iterations of CFR+\n", tree.name.c_str(), tree.nodes.size(),
           tree.infosets.size(), o.iters);
    printf("%8s %10s %12s %14s %9s\n", "threads", "seconds", "ms/iter", "Mnodes/s", "speedup");
    double base = 0;
    for (int threads = 1; threads <= o.threads; threads *= 2) {
        double best = 1e300;
        uint64_t nodes = 0;
        for (int rep = 0; rep < 3; ++rep) { // best of three, to reduce noise from other programs
            Solver solver(tree, Variant::Plus, threads);
            const auto start = Clock::now();
            solver.iterate(o.iters);
            best = std::min(best, std::chrono::duration<double>(Clock::now() - start).count());
            nodes = solver.nodes_visited();
        }
        if (threads == 1) base = best;
        printf("%8d %10.3f %12.3f %14.1f %8.2fx\n", threads, best, best * 1000 / o.iters, nodes / best / 1e6,
               base / best);
    }
}

void play(const Options& o) {
    const Tree tree = build(o);
    printf("Solving %s...\n", tree.name.c_str());
    Solver solver(tree, Variant::Plus, o.threads);
    solver.iterate(o.iters);
    const Profile strategy = solver.average_strategy();
    std::mt19937_64 rng(std::random_device{}());
    auto sample = [&](const double* p, uint32_t n) {
        return std::discrete_distribution<uint32_t>(p, p + n)(rng);
    };

    printf("The bot can be beaten by at most %.4f chips/hand. Type an action's first letter, or q to quit.\n",
           exploitability(tree, strategy));
    double bankroll = 0;
    for (int hand = 1;; ++hand) {
        const int you = hand % 2; // take turns acting first
        std::string bot_card = "?";
        printf("\nHand %d. You act %s.\n", hand, you == 0 ? "first" : "second");
        uint32_t id = 0;
        while (tree.nodes[id].type != NodeType::Terminal) {
            const Node& n = tree.nodes[id];
            if (n.type == NodeType::Chance) {
                id = tree.children[n.first_child + sample(&tree.chance_probs[n.first_child], n.wide_children)];
                continue;
            }
            const Infoset& info = tree.infosets[n.infoset];
            const bool facing_bet = info.actions[0] == 'f';
            int a = -1;
            if (n.player == you) {
                printf("  you see %s  [", info.name.c_str());
                for (int i = 0; i < info.num_actions; ++i)
                    printf("%s%s", i ? "/" : "", action_word(info.actions[i], facing_bet));
                printf("] > ");
                fflush(stdout);
                std::string in;
                if (!std::getline(std::cin, in) || in == "q") {
                    printf("\nYou finished at %+.0f chips.\n", bankroll);
                    return;
                }
                for (int i = 0; i < info.num_actions; ++i)
                    if (!in.empty() && in[0] == action_word(info.actions[i], facing_bet)[0]) a = i;
                if (a < 0) continue;
            } else {
                bot_card = info.name.substr(0, 1);
                a = static_cast<int>(sample(&strategy[info.offset], info.num_actions));
                printf("  bot: %s\n", action_word(info.actions[a], facing_bet));
            }
            id = tree.children[n.first_child + a];
        }
        const double won = you == 0 ? tree.nodes[id].payoff : -tree.nodes[id].payoff;
        bankroll += won;
        printf("  bot held %s. You %s %.0f. Total %+.0f.\n", bot_card.c_str(),
               won > 0 ? "win" : won < 0 ? "lose" : "split,", std::abs(won), bankroll);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        if (o.command == "solve") solve(o);
        else if (o.command == "converge") converge(o);
        else if (o.command == "bench") bench(o);
        else if (o.command == "play") play(o);
        else throw std::invalid_argument("unknown command: " + o.command);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n\n%s", e.what(), kUsage);
        return 1;
    }
}
