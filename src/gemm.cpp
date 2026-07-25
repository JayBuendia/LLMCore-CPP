#include "llmcore/labs.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace llmcore {

Matrix::Matrix(const std::size_t row_count, const std::size_t column_count)
    : rows(row_count), columns(column_count),
      values(row_count * column_count, 0.0) {
  if (row_count == 0 || column_count == 0) {
    throw std::invalid_argument("matrix dimensions must be positive");
  }
}

double &Matrix::operator()(const std::size_t row, const std::size_t column) {
  return values.at(row * columns + column);
}

const double &Matrix::operator()(const std::size_t row,
                                 const std::size_t column) const {
  return values.at(row * columns + column);
}

Matrix deterministic_matrix(const std::size_t rows, const std::size_t columns,
                            const std::uint64_t seed) {
  Matrix matrix(rows, columns);
  std::mt19937_64 generator(seed);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for (double &value : matrix.values) {
    value = distribution(generator);
  }
  return matrix;
}

Matrix matmul_naive(const Matrix &lhs, const Matrix &rhs) {
  if (lhs.columns != rhs.rows) {
    throw std::invalid_argument("incompatible GEMM dimensions");
  }

  Matrix output(lhs.rows, rhs.columns);
  for (std::size_t row = 0; row < lhs.rows; ++row) {
    for (std::size_t inner = 0; inner < lhs.columns; ++inner) {
      const double lhs_value = lhs(row, inner);
      for (std::size_t column = 0; column < rhs.columns; ++column) {
        output(row, column) += lhs_value * rhs(inner, column);
      }
    }
  }
  return output;
}

Matrix matmul_tiled(const Matrix &lhs, const Matrix &rhs,
                    const std::size_t tile_size) {
  if (lhs.columns != rhs.rows) {
    throw std::invalid_argument("incompatible GEMM dimensions");
  }
  if (tile_size == 0) {
    throw std::invalid_argument("tile size must be positive");
  }

  Matrix output(lhs.rows, rhs.columns);
  for (std::size_t row_tile = 0; row_tile < lhs.rows; row_tile += tile_size) {
    for (std::size_t inner_tile = 0; inner_tile < lhs.columns;
         inner_tile += tile_size) {
      for (std::size_t column_tile = 0; column_tile < rhs.columns;
           column_tile += tile_size) {
        const std::size_t row_end = std::min(row_tile + tile_size, lhs.rows);
        const std::size_t inner_end =
            std::min(inner_tile + tile_size, lhs.columns);
        const std::size_t column_end =
            std::min(column_tile + tile_size, rhs.columns);

        for (std::size_t row = row_tile; row < row_end; ++row) {
          for (std::size_t inner = inner_tile; inner < inner_end; ++inner) {
            const double lhs_value = lhs(row, inner);
            for (std::size_t column = column_tile; column < column_end;
                 ++column) {
              output(row, column) += lhs_value * rhs(inner, column);
            }
          }
        }
      }
    }
  }
  return output;
}

double max_abs_difference(const Matrix &lhs, const Matrix &rhs) {
  if (lhs.rows != rhs.rows || lhs.columns != rhs.columns) {
    throw std::invalid_argument("matrix shapes must match");
  }

  double maximum = 0.0;
  for (std::size_t index = 0; index < lhs.values.size(); ++index) {
    maximum =
        std::max(maximum, std::abs(lhs.values[index] - rhs.values[index]));
  }
  return maximum;
}

double checksum(const Matrix &matrix) {
  double sum = 0.0;
  for (const double value : matrix.values) {
    sum += value;
  }
  return sum;
}

} // namespace llmcore
