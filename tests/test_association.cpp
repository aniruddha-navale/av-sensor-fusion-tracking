#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>

#include "fusion/association.hpp"

using namespace fusion;

static double total_cost(const Eigen::MatrixXd& c, const std::vector<int>& a) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] >= 0) s += c(i, a[i]);
  return s;
}

TEST(Hungarian, SquareKnownOptimum) {
  Eigen::MatrixXd c(3, 3);
  c << 4, 1, 3,
       2, 0, 5,
       3, 2, 2;
  const auto a = hungarian(c);
  EXPECT_DOUBLE_EQ(total_cost(c, a), 5.0);  // (0,1) (1,0) (2,2)
}

TEST(Hungarian, MatchesBruteForceOnRandomRectangular) {
  for (int trial = 0; trial < 50; ++trial) {
    const int rows = 2 + trial % 4, cols = 2 + (trial * 7) % 5;
    Eigen::MatrixXd c = (Eigen::MatrixXd::Random(rows, cols).array() + 1.0) * 10.0;
    const auto a = hungarian(c);

    // Brute force over permutations of the larger side.
    double best = 1e18;
    const int n = std::min(rows, cols), m = std::max(rows, cols);
    std::vector<int> perm(m);
    std::iota(perm.begin(), perm.end(), 0);
    do {
      double s = 0;
      for (int i = 0; i < n; ++i) s += rows <= cols ? c(i, perm[i]) : c(perm[i], i);
      best = std::min(best, s);
    } while (std::next_permutation(perm.begin(), perm.end()));

    EXPECT_NEAR(total_cost(c, a), best, 1e-9);
    EXPECT_EQ(static_cast<int>(a.size()), rows);
    const int assigned = static_cast<int>(std::count_if(a.begin(), a.end(), [](int j) { return j >= 0; }));
    EXPECT_EQ(assigned, n);
  }
}
