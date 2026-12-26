// A game, flattened into arrays.
//
// Every game (Kuhn, Leduc, ...) is expanded once into this explicit tree. The
// solver and the best-response code only ever see the tree, so they contain no
// poker rules at all.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace cfr {

enum class NodeType : uint8_t { Terminal, Chance, Decision };

struct Node {
    NodeType type = NodeType::Terminal;
    uint8_t player = 0;       // Decision: who acts (0 or 1)
    uint8_t num_children = 0; // Decision: number of actions (chance nodes use the wide count below)
    uint32_t wide_children = 0;
    uint32_t first_child = 0; // index into Tree::children
    uint32_t infoset = 0;     // Decision: which information set this node belongs to
    double payoff = 0.0;      // Terminal: chips won by player 0
};

struct Infoset {
    uint8_t player = 0;
    uint8_t num_actions = 0;
    uint32_t offset = 0;         // where this infoset's actions start in the regret/strategy arrays
    std::string name;            // what the acting player can see, e.g. "K|Q|cr/"
    std::vector<char> actions;   // one letter per action, for printing
    std::vector<uint32_t> nodes; // every tree node the player cannot tell apart
};

struct Tree {
    std::string name;
    std::vector<Node> nodes;          // nodes[0] is the root, a chance node dealing private cards
    std::vector<uint32_t> children;   // child node ids
    std::vector<double> chance_probs; // parallel to `children`; only meaningful under chance nodes
    std::vector<Infoset> infosets;
    uint32_t num_action_slots = 0;    // sum of num_actions over all infosets

    uint32_t child_count(const Node& n) const {
        return n.type == NodeType::Chance ? n.wide_children : n.num_children;
    }
};

// Three cards, one bet. Small enough to solve on paper: the value is -1/18.
Tree build_kuhn();

// Two betting rounds with one shared card. ranks=3, max_raises=2 is standard Leduc.
// Larger values give a bigger game with the same rules, which is useful for benchmarks.
Tree build_leduc(int ranks = 3, int max_raises = 2);

} // namespace cfr
