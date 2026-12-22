#pragma once
#include <cstddef>
#include <utility>
#include <vector>

// Хранит ненулевые значения, индексы их столбцов и смещения начала каждой строки.
class CSRMatrix {
public:
    using Row = std::vector<std::pair<int, double>>;

    CSRMatrix() = default;
    CSRMatrix(int cols, const std::vector<Row>& data);

    int rows() const { return static_cast<int>(ptr_.size() - 1); }
    int cols() const { return cols_; }
    std::size_t nnz() const { return values_.size(); }
    Row getRow(int i) const;

    CSRMatrix add(const CSRMatrix& b) const;
    CSRMatrix multiply(const CSRMatrix& b) const;

private:
    int cols_ = 0;
    std::vector<std::size_t> ptr_{0};
    std::vector<int> col_;
    std::vector<double> values_;
};
