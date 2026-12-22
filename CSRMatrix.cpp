#include "CSRMatrix.h"
#include <map>

using namespace std;

CSRMatrix::CSRMatrix(int cols, const vector<Row>& data)
    : cols_(cols), ptr_(data.size() + 1, 0) {
    const int m = rows();
    for (int i = 0; i < m; ++i)
        ptr_[i + 1] = ptr_[i] + data[i].size();
    col_.resize(ptr_.back());
    values_.resize(ptr_.back());

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        size_t p = ptr_[i];
        for (const auto& entry : data[i]) {
            col_[p] = entry.first;
            values_[p] = entry.second;
            ++p;
        }
    }
}

CSRMatrix::Row CSRMatrix::getRow(int i) const {
    Row row;
    for (size_t p = ptr_[i]; p < ptr_[i + 1]; ++p)
        row.emplace_back(col_[p], values_[p]);

    return row;
}

CSRMatrix CSRMatrix::add(const CSRMatrix& b) const {
    const int m = rows();
    vector<Row> result(m);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        Row& row = result[i];
        size_t p = ptr_[i], q = b.ptr_[i];
        const size_t endA = ptr_[i + 1], endB = b.ptr_[i + 1];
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
    return CSRMatrix(cols_, result);
}

CSRMatrix CSRMatrix::multiply(const CSRMatrix& b) const {
    const int m = rows();
    vector<Row> result(m);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < m; ++i) {
        map<int, double> sums;
        for (size_t p = ptr_[i]; p < ptr_[i + 1]; ++p) {
            int k = col_[p];

            for (size_t q = b.ptr_[k]; q < b.ptr_[k + 1]; ++q)
                sums[b.col_[q]] += values_[p] * b.values_[q];
        }
        result[i].reserve(sums.size());
        for (const auto& entry : sums)
            if (entry.second != 0.0)
                result[i].push_back(entry);
    }
    return CSRMatrix(b.cols_, result);
}
