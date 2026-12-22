#pragma once
#include <cstddef>
#include <utility>
#include <vector>

//Каждый ненулевой элемент представляется тройкой чисел (строка, столбец, значение)
class COOMatrix {
public:
    using Row = std::vector<std::pair<int, double>>;

    COOMatrix() = default;
    COOMatrix(int cols, const std::vector<Row>& data);

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    std::size_t nnz() const { return values_.size(); }
    Row getRow(int i) const;

    COOMatrix add(const COOMatrix& b) const;
    COOMatrix multiply(const COOMatrix& b) const;

private:
    int rows_ = 0, cols_ = 0;
    std::vector<int> row_, col_;
    std::vector<double> values_;

    std::size_t rowStart(int i) const;
};
