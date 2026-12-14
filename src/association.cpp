#include "fusion/association.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace fusion {

std::vector<int> hungarian(const Eigen::MatrixXd& cost_in) {
  const int rows = static_cast<int>(cost_in.rows());
  const int cols = static_cast<int>(cost_in.cols());
  if (rows == 0) return {};
  if (cols == 0) return std::vector<int>(rows, -1);

  // The algorithm below needs n <= m, so work on the transpose when there are more rows.
  const bool transposed = rows > cols;
  const Eigen::MatrixXd a = transposed ? Eigen::MatrixXd(cost_in.transpose()) : cost_in;
  const int n = static_cast<int>(a.rows());
  const int m = static_cast<int>(a.cols());

  const double INF = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, INF);
    std::vector<char> used(m + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= m; ++j) {
    if (p[j] != 0) row_to_col[p[j] - 1] = j - 1;
  }
  if (!transposed) return row_to_col;

  std::vector<int> result(rows, -1);
  for (int i = 0; i < n; ++i) {
    if (row_to_col[i] >= 0) result[row_to_col[i]] = i;
  }
  return result;
}

double chi2_gate_99(int dim) {
  switch (dim) {
    case 1: return 6.635;
    case 2: return 9.210;
    case 3: return 11.345;
    case 4: return 13.277;
    default: throw std::invalid_argument("gate defined for dim 1..4");
  }
}

}  // namespace fusion
