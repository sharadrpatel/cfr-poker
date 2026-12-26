#include "tree.hpp"

#include <stdexcept>
#include <unordered_map>

namespace cfr {
namespace {

const char* kRankNames = "23456789TJQKA";

// Shared bookkeeping: allocates nodes and maps "what the player sees" to an infoset id.
class Builder {
public:
    explicit Builder(std::string name) { tree.name = std::move(name); }

    uint32_t add_node() {
        tree.nodes.emplace_back();
        return static_cast<uint32_t>(tree.nodes.size() - 1);
    }

    uint32_t terminal(double payoff_p0) {
        uint32_t id = add_node();
        tree.nodes[id].payoff = payoff_p0;
        return id;
    }

    void set_children(uint32_t id, const std::vector<uint32_t>& kids, const std::vector<double>& probs) {
        tree.nodes[id].first_child = static_cast<uint32_t>(tree.children.size());
        for (size_t i = 0; i < kids.size(); ++i) {
            tree.children.push_back(kids[i]);
            tree.chance_probs.push_back(probs.empty() ? 0.0 : probs[i]);
        }
    }

    void make_chance(uint32_t id, const std::vector<uint32_t>& kids, const std::vector<double>& probs) {
        tree.nodes[id].type = NodeType::Chance;
        tree.nodes[id].wide_children = static_cast<uint32_t>(kids.size());
        set_children(id, kids, probs);
    }

    void make_decision(uint32_t id, int player, const std::string& key, const std::vector<char>& actions,
                       const std::vector<uint32_t>& kids) {
        // The player's index is part of the key because both players can see the same
        // cards and betting only at different points in the game.
        std::string full_key = std::to_string(player) + ":" + key;
        auto [it, inserted] = ids_.try_emplace(full_key, static_cast<uint32_t>(tree.infosets.size()));
        if (inserted) {
            Infoset info;
            info.player = static_cast<uint8_t>(player);
            info.num_actions = static_cast<uint8_t>(actions.size());
            info.offset = tree.num_action_slots;
            info.name = key;
            info.actions = actions;
            tree.num_action_slots += info.num_actions;
            tree.infosets.push_back(std::move(info));
        }
        tree.infosets[it->second].nodes.push_back(id);
        Node& n = tree.nodes[id];
        n.type = NodeType::Decision;
        n.player = static_cast<uint8_t>(player);
        n.num_children = static_cast<uint8_t>(actions.size());
        n.infoset = it->second;
        set_children(id, kids, {});
    }

    Tree tree;

private:
    std::unordered_map<std::string, uint32_t> ids_;
};

// ---------------------------------------------------------------- Kuhn

uint32_t kuhn_node(Builder& b, int c0, int c1, const std::string& hist) {
    const double showdown = c0 > c1 ? 1.0 : -1.0;
    if (hist == "cc") return b.terminal(showdown);
    if (hist == "bc" || hist == "cbc") return b.terminal(2 * showdown);
    if (hist == "bf") return b.terminal(1);
    if (hist == "cbf") return b.terminal(-1);

    const int player = static_cast<int>(hist.size()) % 2;
    const bool facing_bet = !hist.empty() && hist.back() == 'b';
    const std::vector<char> actions = facing_bet ? std::vector<char>{'f', 'c'} : std::vector<char>{'c', 'b'};
    const uint32_t id = b.add_node();
    std::vector<uint32_t> kids;
    for (char a : actions) kids.push_back(kuhn_node(b, c0, c1, hist + a));
    b.make_decision(id, player, std::string(1, "JQK"[player == 0 ? c0 : c1]) + "|" + hist, actions, kids);
    return id;
}

// ---------------------------------------------------------------- Leduc

struct LeducState {
    int cards[2];
    int board = -1;
    int round = 0;
    int player = 0;
    int raises = 0;        // bets + raises made this round
    int checks = 0;        // actions since the last raise that did not end the round
    int put_in[2] = {1, 1}; // antes
    std::string hist;
};

struct LeducBuilder {
    Builder b;
    int ranks;
    int max_raises;

    int remaining(const LeducState& s, int rank) const {
        return 2 - (s.cards[0] == rank) - (s.cards[1] == rank); // two suits per rank
    }

    double showdown(const LeducState& s) const {
        const int pot_share = s.put_in[0]; // equal once betting has closed
        const bool pair0 = s.cards[0] == s.board, pair1 = s.cards[1] == s.board;
        if (pair0 != pair1) return pair0 ? pot_share : -pot_share;
        if (s.cards[0] == s.cards[1]) return 0;
        return s.cards[0] > s.cards[1] ? pot_share : -pot_share;
    }

    uint32_t round_over(LeducState s) {
        if (s.round == 1) return b.terminal(showdown(s));
        const uint32_t id = b.add_node();
        std::vector<uint32_t> kids;
        std::vector<double> probs;
        const int cards_left = 2 * ranks - 2;
        s.round = 1;
        s.player = 0;
        s.raises = s.checks = 0;
        s.hist += '/';
        for (int r = 0; r < ranks; ++r) {
            const int n = remaining(s, r);
            if (n == 0) continue;
            LeducState next = s;
            next.board = r;
            kids.push_back(play(next));
            probs.push_back(static_cast<double>(n) / cards_left);
        }
        b.make_chance(id, kids, probs);
        return id;
    }

    uint32_t play(const LeducState& s) {
        const int me = s.player, opp = 1 - me;
        const int to_call = s.put_in[opp] - s.put_in[me];
        const int bet_size = s.round == 0 ? 2 : 4;
        const uint32_t id = b.add_node();
        std::vector<char> actions;
        std::vector<uint32_t> kids;

        if (to_call > 0) {
            actions.push_back('f');
            kids.push_back(b.terminal(me == 0 ? -s.put_in[0] : s.put_in[1]));
        }
        { // check or call
            LeducState next = s;
            next.put_in[me] += to_call;
            next.hist += 'c';
            next.player = opp;
            actions.push_back('c');
            const bool closes = to_call > 0 || s.checks == 1;
            next.checks = s.checks + 1;
            kids.push_back(closes ? round_over(next) : play(next));
        }
        if (s.raises < max_raises) {
            LeducState next = s;
            next.put_in[me] += to_call + bet_size;
            next.hist += 'r';
            next.player = opp;
            next.raises++;
            next.checks = 0;
            actions.push_back('r');
            kids.push_back(play(next));
        }

        std::string key(1, rank_name(s.cards[me]));
        key += '|';
        if (s.board >= 0) key += rank_name(s.board);
        key += '|' + s.hist;
        b.make_decision(id, me, key, actions, kids);
        return id;
    }

    char rank_name(int r) const { return kRankNames[r + (ranks <= 3 ? 9 : 13 - ranks)]; }
};

} // namespace

Tree build_kuhn() {
    Builder b("kuhn");
    const uint32_t root = b.add_node();
    std::vector<uint32_t> kids;
    std::vector<double> probs;
    for (int c0 = 0; c0 < 3; ++c0)
        for (int c1 = 0; c1 < 3; ++c1)
            if (c0 != c1) {
                kids.push_back(kuhn_node(b, c0, c1, ""));
                probs.push_back(1.0 / 6);
            }
    b.make_chance(root, kids, probs);
    return std::move(b.tree);
}

Tree build_leduc(int ranks, int max_raises) {
    if (ranks < 2 || ranks > 13) throw std::invalid_argument("ranks must be between 2 and 13");
    if (max_raises < 1 || max_raises > 6) throw std::invalid_argument("max_raises must be between 1 and 6");
    LeducBuilder lb{Builder("leduc-" + std::to_string(ranks) + "r" + std::to_string(max_raises)), ranks, max_raises};
    const uint32_t root = lb.b.add_node();
    std::vector<uint32_t> kids;
    std::vector<double> probs;
    // Suits never matter in Leduc, so deals are grouped by rank and weighted by how
    // many real card combinations each group stands for.
    const double total = (2.0 * ranks) * (2.0 * ranks - 1);
    for (int c0 = 0; c0 < ranks; ++c0)
        for (int c1 = 0; c1 < ranks; ++c1) {
            LeducState s;
            s.cards[0] = c0;
            s.cards[1] = c1;
            kids.push_back(lb.play(s));
            probs.push_back((c0 == c1 ? 2.0 : 4.0) / total);
        }
    lb.b.make_chance(root, kids, probs);
    return std::move(lb.b.tree);
}

} // namespace cfr
