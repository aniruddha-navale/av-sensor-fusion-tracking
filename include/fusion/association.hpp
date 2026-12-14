#pragma once

#include <Eigen/Dense>
#include <vector>

namespace fusion {

/// Optimal linear assignment (Hungarian / Kuhn-Munkres, O(n^3)) for a rectangular cost matrix.
/// Returns, for each row, the assigned column index or -1 if the row is unassigned.
std::vector<int> hungarian(const Eigen::MatrixXd& cost);

/// Chi-square gate (99%) for a measurement of the given dimension.
double chi2_gate_99(int dim);

}  // namespace fusion
