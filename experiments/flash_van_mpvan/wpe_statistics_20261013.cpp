#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
extern "C" void statistics(const double* energy, const double* logq,
    const int64_t* selected, const double* logalpha, int64_t n, int64_t k,
    double beta, int64_t nspin, double* result) {
    std::vector<double> lw(n);
    double top=-INFINITY;
    for(int64_t i=0;i<n;++i){
        int64_t original=selected[i];
        const double* row=logq+original*k;
        double mx=-INFINITY;
        for(int64_t j=0;j<k;++j) mx=std::max(mx,row[j]+logalpha[j]);
        double sum=0.;
        for(int64_t j=0;j<k;++j) sum+=std::exp(row[j]+logalpha[j]-mx);
        lw[i]=-beta*energy[original]-mx-std::log(sum);
        top=std::max(top,lw[i]);
    }
    double sw=0.,sw2=0.;
    for(int64_t i=0;i<n;++i){double w=std::exp(lw[i]-top);sw+=w;sw2+=w*w;}
    result[0]=-(top+std::log(sw)-std::log(n))/(beta*nspin);
    result[1]=sw*sw/(sw2*n);
}
