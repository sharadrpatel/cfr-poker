#include "../src/solver.hpp"

#include <cmath>
#include <cstdio>

using namespace cfr;

static int failures = 0;

static void check(bool ok, const char* what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}
static void near(double got, double want, double tol, const char* what) {
    char line[200];
    snprintf(line, sizeof line, "%s (got %.6f, want %.6f)", what, got, want);
    check(std::abs(got - want) <= tol, line);
}

static double prob(const Tree& t, const Profile& p, int player, const std::string& name, char action) {
    for (const Infoset& i : t.infosets)
        if (i.player == player && i.name == name)
            for (int a = 0; a < i.num_actions; ++a)
                if (i.actions[a] == action) return p[i.offset + a];
    return NAN;
}

static void game_trees() {
    const Tree kuhn = build_kuhn(), leduc = build_leduc();
    check(kuhn.infosets.size() == 12, "Kuhn has 12 infosets");
    check(leduc.infosets.size() == 288, "Leduc has 288 infosets once suits are merged");
    for (const Tree& t : {kuhn, leduc, build_leduc(6, 3)}) {
        bool sums = true;
        for (const Node& n : t.nodes) {
            if (n.type != NodeType::Chance) continue;
            double total = 0;
            for (uint32_t c = 0; c < n.wide_children; ++c) total += t.chance_probs[n.first_child + c];
            sums &= std::abs(total - 1) < 1e-12;
        }
        check(sums, "chance probabilities sum to 1");
    }
}

static void kuhn_matches_theory() {
    const Tree t = build_kuhn();
    Solver s(t, Variant::Plus);
    s.iterate(20000);
    const Profile p = s.average_strategy();
    near(expected_value(t, p), -1.0 / 18, 1e-4, "Kuhn value is -1/18");
    check(exploitability(t, p) < 1e-3, "Kuhn exploitability is near zero");
    // Known equilibrium family: bet the jack with probability alpha, the king with 3*alpha.
    const double alpha = prob(t, p, 0, "J|", 'b');
    check(alpha >= -1e-9 && alpha <= 1.0 / 3 + 1e-2, "jack bluff rate is at most 1/3");
    near(prob(t, p, 0, "K|", 'b'), 3 * alpha, 0.03, "king bets three times as often as the jack");
    near(prob(t, p, 1, "J|c", 'b'), 1.0 / 3, 0.02, "second player bluffs the jack 1/3 of the time");
    near(prob(t, p, 1, "Q|b", 'c'), 1.0 / 3, 0.02, "second player calls with the queen 1/3 of the time");
}

static void leduc_matches_published_value() {
    const Tree t = build_leduc();
    Solver s(t, Variant::Plus);
    s.iterate(3000);
    const Profile p = s.average_strategy();
    near(expected_value(t, p), -0.0856, 5e-4, "Leduc value is about -0.0856");
    check(exploitability(t, p) < 2e-3, "Leduc exploitability is near zero");
}

static void every_variant_converges() {
    const Tree t = build_leduc();
    const Profile uniform = Solver(t, Variant::Vanilla).average_strategy();
    const double start = exploitability(t, uniform);
    for (auto [v, iters, name] : {std::tuple{Variant::Vanilla, 1000, "vanilla CFR cuts exploitability 40x"},
                                  {Variant::Discount, 500, "DCFR cuts exploitability 40x"},
                                  {Variant::Sampled, 400000, "sampled CFR cuts exploitability 40x"}}) {
        Solver s(t, v);
        s.iterate(iters);
        check(exploitability(t, s.average_strategy()) < start / 40, name);
    }
}

static void best_response_is_an_upper_bound() {
    const Tree t = build_leduc();
    const Profile p = Solver(t, Variant::Vanilla).average_strategy();
    const double v = expected_value(t, p);
    check(best_response_value(t, p, 0) >= v && best_response_value(t, p, 1) >= -v,
          "a best response never does worse than the strategy it replaces");
}

static void threads_do_not_change_the_answer() {
    const Tree t = build_leduc(5, 2);
    Solver one(t, Variant::Plus, 1), four(t, Variant::Plus, 4);
    one.iterate(200);
    four.iterate(200);
    const Profile a = one.average_strategy(), b = four.average_strategy();
    check(a == b, "1 thread and 4 threads give bit-identical strategies");
}

int main() {
    game_trees();
    kuhn_matches_theory();
    leduc_matches_published_value();
    every_variant_converges();
    best_response_is_an_upper_bound();
    threads_do_not_change_the_answer();
    printf(failures ? "\n%d failed\n" : "\nall passed\n", failures);
    return failures != 0;
}
