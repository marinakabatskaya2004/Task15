#include "COOMatrix.h"
#include <algorithm>
#include <map>

using namespace std;

COOMatrix::COOMatrix(int cols, const vector<Row>& data)
    : rows_(static_cast<int>(data.size())), cols_(cols) {
    vector<size_t> offset(data.size() + 1, 0);
    for (int i = 0; i < rows_; ++i)
        offset[i + 1] = offset[i] + data[i].size();
    row_.resize(offset.back());
    col_.resize(offset.back());
    values_.resize(offset.back());
    const int m = rows_;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        size_t p = offset[i];
        for (const auto& entry : data[i]) {
            row_[p] = i;
            col_[p] = entry.first;
            values_[p] = entry.second;
            ++p;
        }
    }
}

COOMatrix::Row COOMatrix::getRow(int i) const {
    Row row;
    const size_t end = rowStart(i + 1);
    for (size_t p = rowStart(i); p < end; ++p)
        row.emplace_back(col_[p], values_[p]);

    return row;
}

size_t COOMatrix::rowStart(int i) const {
    return static_cast<size_t>(lower_bound(row_.begin(), row_.end(), i) - row_.begin());
}

COOMatrix COOMatrix::add(const COOMatrix& b) const {
    vector<Row> result(rows_);
    const int m = rows_;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        Row& row = result[i];
        size_t p = rowStart(i), q = b.rowStart(i);
        const size_t endA = rowStart(i + 1), endB = b.rowStart(i + 1);
        row.reserve((endA - p) + (endB - q));
        while (p < endA || q < endB) {
            if (q == endB || (p < endA && col_[p] < b.col_[q])) {
                row.emplace_back(col_[p], values_[p]);
                ++p;
            } else if (p == endA || b.col_[q] < col_[p]) {
                row.emplace_back(b.col_[q], b.values_[q]);
                ++q;
            } else {
                double sum = values_[p] + b.values_[q];
                if (sum != 0.0)
                    row.emplace_back(col_[p], sum);
                ++p;
                ++q;
            }
        }
    }
    return COOMatrix(cols_, result);
}

COOMatrix COOMatrix::multiply(const COOMatrix& b) const {
    vector<Row> result(rows_);
    const int m = rows_;

    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < m; ++i) {
        map<int, double> sums; 
        const size_t end = rowStart(i + 1);
        for (size_t p = rowStart(i); p < end; ++p) {
            const int k = col_[p];

            for (size_t q = b.rowStart(k); q < b.nnz() && b.row_[q] == k; ++q)
                sums[b.col_[q]] += values_[p] * b.values_[q];
        }
        result[i].reserve(sums.size());
        for (const auto& entry : sums)
            if (entry.second != 0.0)
                result[i].push_back(entry);
    }
    return COOMatrix(b.cols_, result);
}
