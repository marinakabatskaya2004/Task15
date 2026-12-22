#include "COOMatrix.h"
#include "CSRMatrix.h"
#include <omp.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <utility>
#include <vector>

int main() {
    using Row = std::vector<std::pair<int, double>>;
    const int sizes[] = {1000, 5000};
    const int threads[] = {1, 2, 4};
    const int perRow = 8;
    const int repeats = 7;

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    std::mt19937 rng(15);
    std::uniform_int_distribution<int> value(1, 9);
    for (int n : sizes) {

        std::vector<Row> dataA(n), dataB(n);
        for (auto* data : {&dataA, &dataB}) {
            for (Row& row : *data) {

                std::set<int> columns;
                for (int j = n - perRow; j < n; ++j) {
                    int k = std::uniform_int_distribution<int>(0, j)(rng);
                    if (!columns.insert(k).second)
                        columns.insert(j);
                }
                for (int j : columns)
                    row.emplace_back(j, value(rng));
            }
        }

        const COOMatrix cooA(n, dataA), cooB(n, dataB);
        const CSRMatrix csrA(n, dataA), csrB(n, dataB);

        std::cout << std::endl << "N = " << n << ", elements in raw = " << perRow << std::endl;
        std::cout << "Threads Operations    COO, ms     CSR, ms" << std::endl;

        for (int count : threads) {
            omp_set_num_threads(count);
            int actual = 1;
            #pragma omp parallel
            {
                #pragma omp single
                {
                    actual = omp_get_num_threads();
                }
            }

            for (int op = 0; op < 2; ++op) {
                std::vector<double> times[2];

                for (int rep = -1; rep < repeats; ++rep) {
                    COOMatrix coo;
                    CSRMatrix csr;
                    for (int pass = 0; pass < 2; ++pass) {
                        int f = rep % 2 == 0 ? pass : 1 - pass;
                        double start = omp_get_wtime();
                        if (f == 0)
                            coo = op == 0 ? cooA.add(cooB) : cooA.multiply(cooB);
                        else
                            csr = op == 0 ? csrA.add(csrB) : csrA.multiply(csrB);
                        double ms = (omp_get_wtime() - start) * 1000;
                        if (rep >= 0)
                            times[f].push_back(ms);
                    }
                }

                double median[2];
                for (int f = 0; f < 2; ++f) {
                    auto& t = times[f];
                    std::sort(t.begin(), t.end());
                    median[f] = (t[(repeats - 1) / 2] + t[repeats / 2]) / 2;
                }
                std::cout << std::setw(6) << actual << std::setw(10) << (op == 0 ? "A+B" : "A*B") << std::fixed << std::setprecision(4) << std::setw(13) << median[0] << std::setw(13) << median[1] << std::endl;
            }
        }
    }
}
