#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

extern "C" void dwell_counts(const double* s2, const double* s1,
    const double* logquni, const int64_t* pool_map, const int64_t* proposals,
    const double* logu, int64_t initial, int64_t nsteps, int64_t per_anchor,
    int64_t nanchors, double beta, double field, int64_t* counts) {
    std::fill(counts, counts+nanchors, 0);
    int64_t cur = initial;
    int64_t original = pool_map[cur];
    double cur_w = beta*s2[original] + field*s1[original] - logquni[original];
    for (int64_t t=0; t<nsteps; ++t) {
        int64_t p = proposals[t];
        original = pool_map[p];
        double p_w = beta*s2[original] + field*s1[original] - logquni[original];
        double delta = p_w - cur_w;
        if (delta >= 0 || logu[t] < delta) { cur=p; cur_w=p_w; }
        ++counts[cur/per_anchor];
    }
}

extern "C" double selected_ess(const double* s2, const double* s1,
    const double* logq, const int64_t* selected, const double* logalpha,
    int64_t n, int64_t nanchors, double beta, double field) {
    std::vector<double> lw(n);
    double top = -INFINITY;
    for (int64_t i=0; i<n; ++i) {
        int64_t original=selected[i];
        const double* row=logq+original*nanchors;
        double mx=-INFINITY;
        for (int64_t k=0; k<nanchors; ++k) mx=std::max(mx,row[k]+logalpha[k]);
        double sum=0;
        for (int64_t k=0; k<nanchors; ++k) sum+=std::exp(row[k]+logalpha[k]-mx);
        lw[i]=beta*s2[original]+field*s1[original]-(mx+std::log(sum));
        top=std::max(top,lw[i]);
    }
    double sw=0, sw2=0;
    for (int64_t i=0; i<n; ++i) {
        double w=std::exp(lw[i]-top); sw+=w; sw2+=w*w;
    }
    return sw*sw/(sw2*n);
}
