#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

extern "C" void selected_statistics(const double* activity, const double* logp0,
    const double* logq, const int64_t* selected, const double* logalpha,
    int64_t n, int64_t nanchors, double s, double time, double* result) {
    std::vector<double> lw(n);
    double top = -INFINITY;
    for (int64_t i=0; i<n; ++i) {
        int64_t original=selected[i];
        const double* row=logq+original*nanchors;
        double mx=-INFINITY;
        for (int64_t k=0; k<nanchors; ++k) mx=std::max(mx,row[k]+logalpha[k]);
        double sum=0;
        for (int64_t k=0; k<nanchors; ++k) sum+=std::exp(row[k]+logalpha[k]-mx);
        lw[i]=logp0[original]-s*activity[original]-(mx+std::log(sum));
        top=std::max(top,lw[i]);
    }
    double sw=0, sw2=0;
    for (int64_t i=0; i<n; ++i) {
        double w=std::exp(lw[i]-top); sw+=w; sw2+=w*w;
    }
    result[0]=(top+std::log(sw)-std::log(n))/time;
    result[1]=sw*sw/(sw2*n);
}
